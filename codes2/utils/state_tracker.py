# state_tracker.py — 增量状态管理 + 追加写入共享模块
# 修改: tempfile.mkstemp 原子写 + filelock 防并发

import os
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from filelock import FileLock

STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "processed1")
STATE_FILE = os.path.join(STATE_DIR, ".incremental_state.json")
STATE_LOCK = STATE_FILE + ".lock"


def _ensure_state_dir() -> None:
    os.makedirs(STATE_DIR, exist_ok=True)


def _load_state() -> dict[str, Any]:
    _ensure_state_dir()
    if not os.path.exists(STATE_FILE):
        return {}
    with FileLock(STATE_LOCK):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}


def _save_state(state: dict[str, Any]) -> None:
    _ensure_state_dir()
    with FileLock(STATE_LOCK):
        fd, tmp = tempfile.mkstemp(dir=STATE_DIR, suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp, STATE_FILE)
        except BaseException:
            os.unlink(tmp)
            raise


def get_existing_times(nc_path: str, time_var: str = "time") -> set[pd.Timestamp]:
    # 读取输出 NC 已有时间戳，用于增量跳过
    if not os.path.exists(nc_path):
        return set()
    try:
        try:
            ds_context = xr.open_dataset(nc_path, engine="h5netcdf")
        except Exception:
            ds_context = xr.open_dataset(nc_path)
        with ds_context as ds:
            if time_var in ds.dims or time_var in ds.coords:
                return set(pd.DatetimeIndex(ds[time_var].values))
            return set()
    except Exception:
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
    """原子写入 NC：同文件系统临时文件 + os.replace"""
    fp = str(filepath)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(fp), suffix=".nc")
    try:
        with os.fdopen(fd, "wb") as f:
            ds.to_netcdf(f, engine="h5netcdf")
        os.replace(tmp, fp)
    except BaseException:
        os.unlink(tmp)
        raise


def _nc_lock_path(filepath: str | Path) -> str:
    return str(filepath) + ".lock"


def append_ds_to_nc(
    ds: xr.Dataset,
    filepath: str | Path,
    dim: str = "time",
) -> None:
    """追加写入 NC：读旧 → concat → 去重 → 覆盖（FileLock 保护）"""
    fp = str(filepath)
    with FileLock(_nc_lock_path(fp)):
        if os.path.exists(fp):
            try:
                ds_old = xr.open_dataset(fp, engine="h5netcdf").load()
            except Exception:
                ds_old = xr.open_dataset(fp).load()
            combined = xr.concat([ds_old, ds], dim=dim)
            times = pd.DatetimeIndex(combined[dim].values)
            keep = ~times.duplicated(keep="last")
            combined = combined.isel({dim: np.where(keep)[0]}).sortby(dim)
            ds_old.close()
            _nc_write_safe(combined, fp)
        else:
            _nc_write_safe(ds, fp)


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
