# state_tracker.py — 增量状态管理 + 追加写入共享模块
# 修改: 添加完整类型标注 (set[pd.Timestamp], list[tuple[Any, ...]], str | Path 等)

import os
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "processed1")
STATE_FILE = os.path.join(STATE_DIR, ".incremental_state.json")


def _ensure_state_dir() -> None:
    os.makedirs(STATE_DIR, exist_ok=True)


def _load_state() -> dict[str, Any]:
    _ensure_state_dir()
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_state(state: dict[str, Any]) -> None:
    _ensure_state_dir()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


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
    """netCDF4 在 Windows 上不支持中文路径，通过临时文件绕开"""
    tmp = os.path.join(os.environ.get("TEMP", "/tmp"), f"_nc_tmp_{os.getpid()}.nc")
    ds.to_netcdf(tmp, engine="netcdf4")
    import shutil
    shutil.copy2(tmp, str(filepath))
    os.remove(tmp)


def append_ds_to_nc(
    ds: xr.Dataset,
    filepath: str | Path,
    dim: str = "time",
) -> None:
    # 追加写入 NC：读旧 → concat → 去重 → 覆盖（而非 netCDF4 原生 append）
    if os.path.exists(str(filepath)):
        ds_old = xr.open_dataset(str(filepath))
        combined = xr.concat([ds_old, ds], dim=dim)
        _, idx = np.unique(combined[dim].values, return_index=True)
        combined = combined.isel({dim: sorted(idx)}).sortby(dim)
        ds_old.close()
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
