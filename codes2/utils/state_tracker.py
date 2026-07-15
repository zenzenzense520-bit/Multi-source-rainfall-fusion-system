# state_tracker.py — 增量状态管理 + 追加写入共享模块
# 修改: 添加文件锁、原子写入、以及并发安全改进

import os
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

logger = __import__('logging').getLogger(__name__)

STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "processed1")
STATE_FILE = os.path.join(STATE_DIR, ".incremental_state.json")

# Try to use filelock for simple cross-process locking. If unavailable, fall back with warning.
try:
    from filelock import FileLock
    _HAS_FILELOCK = True
except Exception:
    FileLock = None  # type: ignore
    _HAS_FILELOCK = False


def _ensure_state_dir() -> None:
    os.makedirs(STATE_DIR, exist_ok=True)


def _load_state() -> dict[str, Any]:
    _ensure_state_dir()
    lock_path = STATE_FILE + ".lock"
    if _HAS_FILELOCK:
        lock = FileLock(lock_path)
        with lock:
            if os.path.exists(STATE_FILE):
                try:
                    with open(STATE_FILE, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    logger.exception("Failed to load state file, returning empty state")
                    return {}
            return {}
    else:
        # Best-effort without file lock
        if not os.path.exists(STATE_FILE):
            return {}
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            logger.exception("Failed to load state file (no filelock available), returning empty state")
            return {}


def _save_state(state: dict[str, Any]) -> None:
    _ensure_state_dir()
    lock_path = STATE_FILE + ".lock"
    # Write to a temporary file in the same directory and atomically replace
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=".state_tmp_", dir=STATE_DIR, text=True)
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        if _HAS_FILELOCK:
            lock = FileLock(lock_path)
            with lock:
                os.replace(tmp_path, STATE_FILE)
        else:
            # Best-effort atomic replace
            os.replace(tmp_path, STATE_FILE)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def get_existing_times(nc_path: str, time_var: str = "time") -> set[pd.Timestamp]:
    # 读取输出 NC 已有时间戳，用于增量跳过
    if not os.path.exists(nc_path):
        return set()
    try:
        with xr.open_dataset(nc_path) as ds:
            if time_var in ds.dims or time_var in ds.coords:
                return set(pd.DatetimeIndex(ds[time_var].values))
            return set()
    except Exception:
        logger.exception("Failed to read existing times from %s", nc_path)
        return set()


def filter_new_tasks(
    tasks: list[tuple[Any, ...]],
    nc_path: str,
    time_idx: int = 0,
) -> list[tuple[Any, ...]]:
    # 增量：只保留输出 NC 中尚未包含的时次
    existing = get_existing_times(nc_path)
    if not existing:
        return tasks
    return [t for t in tasks if t[time_idx] not in existing]


def mark_source_state(
    source_name: str,
    timestamps: list[pd.Timestamp | datetime],
) -> None:
    state = _load_state()
    if source_name not in state:
        state[source_name] = {"processed_times": []}
    existing = set(pd.DatetimeIndex(state[source_name].get("processed_times", [])))
    for t in timestamps:
        ts = pd.Timestamp(t)
        if ts not in existing:
            state[source_name]["processed_times"].append(ts.isoformat())
    _save_state(state)


def get_last_processed_time(source_name: str) -> pd.Timestamp | None:
    state = _load_state()
    if source_name not in state or not state[source_name].get("processed_times"):
        return None
    times = pd.DatetimeIndex(state[source_name]["processed_times"])
    return times.max()


def _nc_write_safe(ds: xr.Dataset, filepath: str | Path) -> None:
    """netCDF4 写入的并发安全实现：写到目标目录的临时文件，再原子替换到目标路径。

    这样可以避免在多线程/多进程环境下使用单一临时路径导致覆盖冲突。
    """
    filepath = str(filepath)
    target_dir = os.path.dirname(filepath) or os.getcwd()
    os.makedirs(target_dir, exist_ok=True)

    # Create a unique temporary file in the same directory
    fd, tmp_path = tempfile.mkstemp(suffix=".nc", prefix=".nc_tmp_", dir=target_dir)
    try:
        os.close(fd)
        # xarray expects a path; write to the tmp file then atomically replace
        ds.to_netcdf(tmp_path, engine="netcdf4")
        os.replace(tmp_path, filepath)
    except Exception:
        logger.exception("Failed to write netCDF safely to %s", filepath)
        # Clean up tmp if exists
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def append_ds_to_nc(
    ds: xr.Dataset,
    filepath: str | Path,
    dim: str = "time",
) -> None:
    # 追加写入 NC：读旧 → concat → 去重 → 覆盖（而非 netCDF4 原生 append）
    filepath = str(filepath)
    lock_path = filepath + ".lock"
    # Use file lock per output file to avoid concurrent read/modify/write races
    if _HAS_FILELOCK:
        lock = FileLock(lock_path)
        with lock:
            _append_impl(ds, filepath, dim)
    else:
        # Best-effort without filelock
        _append_impl(ds, filepath, dim)


def _append_impl(ds: xr.Dataset, filepath: str, dim: str = "time") -> None:
    if os.path.exists(str(filepath)):
        # read old with context manager
        with xr.open_dataset(str(filepath)) as ds_old:
            combined = xr.concat([ds_old, ds], dim=dim)
            _, idx = np.unique(combined[dim].values, return_index=True)
            combined = combined.isel({dim: sorted(idx)}).sortby(dim)
        # write combined atomically
        _nc_write_safe(combined, filepath)
    else:
        os.makedirs(os.path.dirname(str(filepath)), exist_ok=True)
        _nc_write_safe(ds, filepath)


def append_da_to_nc(
    da: xr.DataArray,
    filepath: str | Path,
    dim: str = "time",
) -> None:
    append_ds_to_nc(da.to_dataset(), filepath, dim=dim)


def cleanup_old_state(max_age_days: int = 30) -> None:
    state = _load_state()
    now = pd.Timestamp.now()
    for source in list(state.keys()):
        times = pd.DatetimeIndex(state[source].get("processed_times", []))
        recent = times[times > (now - pd.Timedelta(days=max_age_days))]
        if len(recent) == 0:
            del state[source]
        else:
            state[source]["processed_times"] = [t.isoformat() for t in sorted(recent)]
    _save_state(state)
