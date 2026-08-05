# quality_gate.py — 增量写入前的数据质量门控
# 调用 append_ds_to_nc_with_gate 替代 append_ds_to_nc 即可启用

import logging
import xarray as xr
import numpy as np
from typing import Any
from utils import quality_config as qcfg

logger = logging.getLogger(__name__)


class QualityViolation(Exception):
    """严格模式下数据未通过质量门控"""
    pass


def _check_value_range(
    ds: xr.Dataset,
    vmin: float = qcfg.PRECIP_MIN,
    vmax: float = qcfg.PRECIP_MAX,
) -> list[str]:
    issues: list[str] = []
    for var in ds.data_vars:
        vals = ds[var].values
        if np.issubdtype(vals.dtype, np.floating):
            if np.nanmin(vals) < vmin:
                issues.append(f"[RANGE] {var} < {vmin}: min={np.nanmin(vals):.2f}")
            if np.nanmax(vals) > vmax:
                issues.append(f"[RANGE] {var} > {vmax}: max={np.nanmax(vals):.2f}")
    return issues


def _check_nan_ratio(ds: xr.Dataset) -> list[str]:
    issues: list[str] = []
    threshold = qcfg.NAN_RATIO_MAX
    for var in ds.data_vars:
        dims = ds[var].dims
        if "time" in dims:
            for t_idx in range(ds.sizes["time"]):
                da_t = ds[var].isel(time=t_idx)
                n_nan = int(np.isnan(da_t.values).sum())
                total = int(da_t.values.size)
                ratio = n_nan / total if total > 0 else 1.0
                if ratio > threshold:
                    t_str = str(ds.time.values[t_idx])[:19]
                    issues.append(
                        f"[NAN] {var} @ {t_str}: NaN={n_nan}/{total} ({ratio:.1%})"
                    )
        else:
            n_nan = int(np.isnan(ds[var].values).sum())
            total = int(ds[var].values.size)
            ratio = n_nan / total if total > 0 else 1.0
            if ratio > threshold:
                issues.append(
                    f"[NAN] {var}: NaN={n_nan}/{total} ({ratio:.1%})"
                )
    return issues


def _check_coords_match(
    ds: xr.Dataset, ref_path: str | None = None
) -> list[str]:
    issues: list[str] = []
    for coord_name in ("lon", "lat"):
        if coord_name not in ds.coords:
            issues.append(f"[COORD] 缺少坐标: {coord_name}")
    return issues


def _check_time_duplicates(ds: xr.Dataset) -> list[str]:
    issues: list[str] = []
    if "time" not in ds.dims:
        return issues
    times = ds.time.values
    if len(times) != len(set(times)):
        dups = len(times) - len(set(times))
        ratio = dups / len(times)
        if ratio > qcfg.DUPLICATE_TIME_RATIO_MAX:
            issues.append(
                f"[TIME] 新增数据内重复时次: {dups}/{len(times)} ({ratio:.1%})"
            )
    return issues


def validate_dataset(
    ds: xr.Dataset,
    ref_path: str | None = None,
) -> list[str]:
    """对 ds 执行全部校验，返回问题列表"""
    issues: list[str] = []
    issues.extend(_check_value_range(ds))
    issues.extend(_check_nan_ratio(ds))
    issues.extend(_check_coords_match(ds, ref_path))
    issues.extend(_check_time_duplicates(ds))
    return issues


def gate_check(
    ds: xr.Dataset,
    ref_path: str | None = None,
    mode: str | None = None,
) -> None:
    """
    质量门控入口。
    mode=None 使用 quality_config.GATE_MODE
    mode="warn"  仅记录，不抛异常
    mode="reject" 有 violation 时抛 QualityViolation
    """
    _mode = mode or qcfg.GATE_MODE
    issues = validate_dataset(ds, ref_path)
    if not issues:
        return
    for issue in issues:
        logger.warning("质量门控: %s", issue)
    if _mode == "reject":
        raise QualityViolation(
            f"质量门控拒绝（{len(issues)} 项违规）:\n" + "\n".join(issues)
        )


def _set_attrs(ds: xr.Dataset, stage: str = "preprocessor") -> None:
    """为输出 NC 添加标准元数据"""
    from datetime import datetime
    from codes2.config import VERSION, PROJECT_NAME
    ds.attrs.update({
        "title": "Beijing 1km Hourly Precipitation Estimation",
        "project": PROJECT_NAME,
        "version": VERSION,
        "Conventions": "CF-1.8",
        "date_created": datetime.now().isoformat(timespec="seconds"),
        "processing_stage": stage,
        "crs": "EPSG:4490 (CGCS2000)",
    })
    for v in ds.data_vars:
        ds[v].attrs.setdefault("units", "mm/h")
        ds[v].attrs.setdefault("long_name", "precipitation")
        if "grid_mapping" not in ds[v].attrs:
            ds[v].attrs["grid_mapping"] = "crs"


def append_ds_to_nc_with_gate(
    ds: xr.Dataset,
    filepath: str,
    dim: str = "time",
    mode: str | None = None,
) -> None:
    """带质量门控的追加写入"""
    _set_attrs(ds)
    gate_check(ds, filepath, mode=mode)
    from utils.state_tracker import append_ds_to_nc as _append
    _append(ds, filepath, dim=dim)
