"""publish_check.py — 发布前自检脚本

参考 haidian 的 self_check_submission.py，对 nc 产品做交付前综合检查：
- 文件可读性与 manifest 一致性
- 值域 / NaN / 时间连续性 / 空间一致性
- 生成信息与版本

用法（通过 scripts/ 下的 .sh 调用）：
    uv run python -m utils.publish_check processed1/final_product/precip_bma_final.nc

输出：
    processed1/publish_checks/<name>.check.json （结构化报告）

退出码：0 = PASS，1 = 有 WARN，2 = 有 FAIL。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

# 支持两种调用方式：python -m utils.publish_check 与 python -m codes2.utils.publish_check
if os.path.dirname(os.path.dirname(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    import config  # type: ignore[no-redef]
except ImportError:
    from codes2 import config as config  # type: ignore[no-redef]

from utils import quality_config as qcfg
from utils.logger import get_logger
from utils.manifest import (
    _nc_read_path,
    load_manifest,
    manifest_path_for,
    verify_manifest,
)

logger = get_logger(__name__)

CHECK_DIR = os.path.join(config.PROC, "publish_checks")


# ================= 检查基元 =================

class Report:
    """收集检查结果并按严重级别汇总。"""

    def __init__(self, product_path: str) -> None:
        self.product_path = product_path
        self.checks: list[dict[str, Any]] = []

    def add(self, check_id: str, result: str, severity: str, message: str) -> None:
        self.checks.append({
            "check_id": check_id,
            "result": result,
            "severity": severity,
            "target": Path(self.product_path).name,
            "message": message,
        })

    def outcome(self) -> str:
        if any(c["result"] == "fail" for c in self.checks):
            return "fail"
        if any(c["result"] == "warn" for c in self.checks):
            return "warn"
        return "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "product": self.product_path,
            "checked_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "result": self.outcome(),
            "checks": self.checks,
        }


def _write_report(report: Report) -> str:
    os.makedirs(CHECK_DIR, exist_ok=True)
    name = Path(report.product_path).stem
    target = os.path.join(CHECK_DIR, f"{name}.check.json")
    fd, tmp = tempfile.mkstemp(dir=CHECK_DIR, suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, target)
    except BaseException:
        os.unlink(tmp)
        raise
    return target


# ================= 检查项 =================

def check_file(report: Report) -> xr.Dataset | None:
    if not os.path.exists(report.product_path):
        report.add("FILE_EXISTS", "fail", "major", "产品文件不存在")
        return None
    try:
        ds = xr.open_dataset(_nc_read_path(report.product_path), engine="h5netcdf")
        report.add("FILE_OPEN", "pass", "info", "文件可正常打开")
        return ds
    except Exception as e:
        try:
            ds = xr.open_dataset(_nc_read_path(report.product_path))
            report.add("FILE_OPEN", "pass", "info", "文件可正常打开（默认引擎）")
            return ds
        except Exception as e2:
            report.add("FILE_OPEN", "fail", "major", f"无法打开: {e}")
            return None


def check_manifest(report: Report) -> None:
    mpath = manifest_path_for(report.product_path)
    if not os.path.exists(mpath):
        report.add(
            "MANIFEST_EXISTS", "warn", "minor",
            "缺少 manifest.json（建议在发布前生成）",
        )
        return
    issues = verify_manifest(mpath)
    if issues:
        report.add("MANIFEST_INTEGRITY", "fail", "major", "; ".join(issues))
    else:
        report.add("MANIFEST_INTEGRITY", "pass", "info", "manifest 与磁盘文件一致")


def check_value_range(report: Report, ds: xr.Dataset) -> None:
    issues: list[str] = []
    for var in ds.data_vars:
        vals = ds[var].values
        if not np.issubdtype(vals.dtype, np.floating):
            continue
        if np.nanmin(vals) < qcfg.PRECIP_MIN:
            issues.append(f"{var} min={np.nanmin(vals):.2f}")
        if np.nanmax(vals) > qcfg.PRECIP_MAX:
            issues.append(f"{var} max={np.nanmax(vals):.2f}")
    if issues:
        report.add("VALUE_RANGE", "fail", "major", "超出阈值: " + "; ".join(issues))
    else:
        report.add("VALUE_RANGE", "pass", "info", "值域在阈值内")


def check_nan_ratio(report: Report, ds: xr.Dataset) -> None:
    worst = 0.0
    for var in ds.data_vars:
        vals = ds[var].values
        if vals.size == 0 or not np.issubdtype(vals.dtype, np.floating):
            continue
        ratio = float(np.isnan(vals).mean())
        worst = max(worst, ratio)
    if worst > qcfg.NAN_RATIO_MAX:
        report.add("NAN_RATIO", "fail", "major", f"NaN 比例 {worst:.3f} 超阈值")
    elif worst > qcfg.NAN_RATIO_MAX * 0.5:
        report.add("NAN_RATIO", "warn", "minor", f"NaN 比例偏高 {worst:.3f}")
    else:
        report.add("NAN_RATIO", "pass", "info", f"NaN 比例 {worst:.3f}")


def check_time(report: Report, ds: xr.Dataset) -> None:
    if "time" not in ds.coords:
        report.add("TIME_COORDS", "fail", "major", "缺少 time 坐标")
        return
    t = np.asarray(ds["time"].values)
    if len(t) == 0:
        report.add("TIME_COORDS", "fail", "major", "time 为空")
        return
    dt = np.diff(t.astype("datetime64[h]").astype(np.int64))
    if np.any(dt <= 0):
        report.add("TIME_MONOTONIC", "fail", "major", "时间未严格递增/存在重复")
    else:
        report.add("TIME_MONOTONIC", "pass", "info", f"{len(t)} 个时次，单调递增")


def check_grid(report: Report, ds: xr.Dataset) -> None:
    expected = tuple(config.GRID_SHAPE)
    spatial = [d for d in ds.dims if d in ("x", "y", "lon", "lat")]
    if len(spatial) < 2:
        report.add("GRID_SHAPE", "warn", "minor", "未识别到 2D 空间维")
        return
    actual = (ds.sizes[spatial[0]], ds.sizes[spatial[1]])
    if actual == expected or actual == expected[::-1]:
        report.add("GRID_SHAPE", "pass", "info", f"网格 {actual}")
    else:
        report.add("GRID_SHAPE", "warn", "minor", f"网格 {actual} 与配置 {expected} 不一致")


# ================= 入口 =================

def run_check(product_path: str) -> tuple[int, str]:
    report = Report(product_path)
    ds = check_file(report)
    check_manifest(report)
    if ds is not None:
        try:
            check_value_range(report, ds)
            check_nan_ratio(report, ds)
            check_time(report, ds)
            check_grid(report, ds)
        finally:
            ds.close()

    out = _write_report(report)
    result = report.outcome()
    code = {"pass": 0, "warn": 1, "fail": 2}[result]
    return code, out


def main() -> None:
    parser = argparse.ArgumentParser(description="nc 产品发布前自检")
    parser.add_argument("product", help="产品 nc 文件路径")
    args = parser.parse_args()

    if not os.path.exists(args.product):
        logger.error("[FAIL] 产品文件不存在: %s", args.product)
        sys.exit(2)

    code, report_path = run_check(args.product)
    result = {0: "PASS", 1: "WARN", 2: "FAIL"}[code]
    logger.info("[状态] 自检结果: %s → %s", result, report_path)
    sys.exit(code)


if __name__ == "__main__":
    main()
