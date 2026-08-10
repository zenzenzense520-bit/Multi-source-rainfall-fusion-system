"""manifest.py — 产品级 manifest 证据链

参考 haidian 提交包的 manifest.json 思路，为每个完成的 nc 产品生成一份
manifest.json，记录：
- 产品自身元数据（文件哈希、时间范围、网格形状、CRS、变量）
- 来源文件清单（路径 + 哈希 + 角色）
- 生成信息（脚本名、git commit、config 版本、生成时间）
- 质量门控结果与核心指标摘要
- 假设与置信度

写入路径：processed1/manifests/<product_name>.manifest.json
采用原子写 + FileLock，保证并发安全。全部文本使用 ASCII 标记，避免
Windows GBK 控制台编码问题（见进化.md #002）。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from filelock import FileLock

# 支持两种调用方式：python -m utils.manifest 与 python -m codes2.utils.manifest
if os.path.dirname(os.path.dirname(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

try:
    import config  # type: ignore[no-redef]
    from codes2.utils import metrics as metrics_mod
except ImportError:
    from codes2 import config as config  # type: ignore[no-redef]
    from utils import metrics as metrics_mod  # type: ignore[no-redef]

MANIFEST_DIR = os.path.join(config.PROC, "manifests")
SCHEMA_VERSION = "1.0"


# ================= 基础工具 =================

def _atomic_write(path: str, data: dict[str, Any]) -> None:
    """同文件系统临时文件 + os.replace 原子写。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """大文件流式 sha256，避免一次读入内存。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _git_commit() -> str:
    """当前仓库 HEAD 短哈希；非 git 环境返回 unknown。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip() or "unknown"
    except Exception:
        pass
    return "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _first_not_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _short_path(path: str) -> str:
    """将 Windows 路径转换为 8.3 短路径（纯 ASCII）。

    netCDF4 底层 C 库在 Windows 上无法读取含中文的路径（进化.md #002
    同源问题）。短路径如 D:\\DA~1\\... 无中文，可被 netCDF4 正常打开。
    非 Windows 或转换失败时原样返回。
    """
    if os.name != "nt":
        return path
    import ctypes

    try:
        buf = ctypes.create_unicode_buffer(512)
        GetShortPathNameW = ctypes.windll.kernel32.GetShortPathNameW
        GetShortPathNameW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
        GetShortPathNameW.restype = ctypes.c_uint
        length = GetShortPathNameW(path, buf, 512)
        if length > 0 and length < 512:
            short = buf.value
            # 若路径本身已是 ASCII，短路径转换可能返回空，回退原路径
            return short or path
    except Exception:
        pass
    return path


def _is_ascii(path: str) -> bool:
    try:
        path.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _nc_read_path(path: str) -> str:
    """返回可被 netCDF4 打开的文件路径。

    优先原路径；仅当路径含非 ASCII 字符时尝试短路径转换。
    """
    if _is_ascii(path):
        return path
    return _short_path(path)


# ================= manifest 构建 =================

def build_manifest(
    product_path: str | Path,
    source_files: list[str | Path] | None = None,
    source_roles: dict[str, str] | None = None,
    stage: str = "product",
    quality_checks: list[dict[str, Any]] | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成产品 manifest 字典。

    Args:
        product_path: 产品 nc 文件路径
        source_files: 生成该产品依赖的原始输入文件
        source_roles: {文件路径: 角色}，例如 {"radar.nc": "radar"}
        stage: 处理阶段标识（step1_preprocessor / step4_bma / ...）
        quality_checks: quality_gate 输出的检查项列表
        extra_metrics: 从 metrics.jsonl 之外补充的指标
    """
    path = str(Path(product_path).resolve())
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "product": {
            "path": path,
            "name": Path(path).stem,
            "sha256": _sha256(path),
            "size_bytes": os.path.getsize(path),
        },
        "sources": [],
        "generation": {
            "stage": stage,
            "script": _first_not_none(
                os.environ.get("DACHUANG_SCRIPT"), "unknown"
            ),
            "git_commit": _git_commit(),
            "config_version": config.VERSION,
            "generated_at": _now(),
        },
        "quality_checks": quality_checks or [],
        "metrics": {},
        "assumptions": [
            "面积与时间范围为产品内记录值，非审批性结论。"
        ],
        "confidence": "medium",
    }

    # 产品级元数据从 nc 读取
    # netCDF4 底层 C 库无法读取中文路径（进化.md #002 同源问题），
    # 先用 h5netcdf（纯 Python）引擎打开，失败时回退默认引擎 + 短路径。
    try:
        with xr.open_dataset(path, engine="h5netcdf") as ds:
            _fill_product_meta(manifest, ds)
    except Exception as e:
        try:
            with xr.open_dataset(_nc_read_path(path)) as ds:
                _fill_product_meta(manifest, ds)
        except Exception:
            manifest["product"]["read_error"] = str(e)

    # 来源文件
    for sf in source_files or []:
        s = str(Path(sf).resolve()) if os.path.exists(sf) else str(sf)
        rec: dict[str, Any] = {
            "file": s,
            "role": (source_roles or {}).get(s, "input"),
        }
        if os.path.exists(s):
            rec["sha256"] = _sha256(s)
            rec["size_bytes"] = os.path.getsize(s)
        else:
            rec["sha256"] = None
        manifest["sources"].append(rec)

    # 从 metrics.jsonl 提取该阶段最新指标
    manifest["metrics"] = _collect_metrics(stage, extra_metrics)
    return manifest


def _fill_product_meta(
    manifest: dict[str, Any],
    ds: xr.Dataset,
) -> None:
    """将 xarray 数据集的空间/时间/CRS 元数据填入 manifest.product。"""
    manifest["product"]["variables"] = sorted(str(v) for v in ds.data_vars)
    manifest["product"]["grid_shape"] = _safe_grid_shape(ds)
    if "time" in ds.coords:
        times = np.asarray(ds["time"].values)
        if len(times) > 0:
            manifest["product"]["time_range"] = [
                str(np.datetime64(times.min())),
                str(np.datetime64(times.max())),
            ]
            manifest["product"]["n_times"] = int(len(times))
    crs = getattr(ds, "crs", None)
    manifest["product"]["crs"] = _first_not_none(
        str(crs) if crs is not None else None,
        config.TARGET_CRS,
    )


def _safe_grid_shape(ds: xr.Dataset) -> list[int]:
    """返回 2D 空间维形状；无法识别时返回空列表。"""
    spatial = [d for d in ds.dims if d in ("x", "y", "lon", "lat")]
    if len(spatial) >= 2:
        return [int(ds.sizes[spatial[0]]), int(ds.sizes[spatial[1]])]
    return []


def _collect_metrics(
    stage: str,
    extra: dict[str, Any] | None,
) -> dict[str, Any]:
    """汇总 metrics.jsonl 中该 stage 的指标（保留最新一条）。"""
    result: dict[str, Any] = dict(extra or {})
    try:
        records = metrics_mod.load_metrics(stage=stage)
        if records:
            latest = records[-1]
            for k, v in latest.items():
                if k in ("timestamp", "source", "stage"):
                    continue
                if k not in result:
                    result[k] = v
    except Exception:
        pass
    return result


def write_manifest(
    product_path: str | Path,
    manifest: dict[str, Any],
) -> str:
    """写入 manifest 到 processed1/manifests/ 目录，返回文件路径。"""
    name = Path(product_path).stem
    target = os.path.join(MANIFEST_DIR, f"{name}.manifest.json")
    lock = FileLock(target + ".lock")
    with lock:
        _atomic_write(target, manifest)
    return target


def load_manifest(manifest_path: str | Path) -> dict[str, Any] | None:
    """读取 manifest；损坏或不存在返回 None。"""
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def verify_manifest(manifest_path: str | Path) -> list[str]:
    """校验 manifest 与磁盘文件一致性，返回问题列表（空则通过）。

    检查项：
    - product 文件存在且 sha256 匹配
    - 每个 source 文件存在且 sha256 匹配
    - schema_version 匹配
    """
    issues: list[str] = []
    m = load_manifest(manifest_path)
    if m is None:
        return ["manifest 无法解析或不存在"]

    if m.get("schema_version") != SCHEMA_VERSION:
        issues.append("schema_version 不匹配")

    prod = m.get("product") or {}
    p_path = prod.get("path")
    if not p_path or not os.path.exists(p_path):
        issues.append(f"产品文件缺失: {p_path}")
    else:
        if _sha256(p_path) != prod.get("sha256"):
            issues.append("产品文件哈希不匹配（可能已被修改）")

    for src in m.get("sources", []):
        s = src.get("file")
        if not s or not os.path.exists(s):
            issues.append(f"来源文件缺失: {s}")
        else:
            if _sha256(s) != src.get("sha256"):
                issues.append(f"来源文件哈希不匹配: {s}")

    return issues


# ================= 辅助 =================

def manifest_path_for(product_path: str | Path) -> str:
    """返回给定产品对应的 manifest 路径（不校验存在性）。"""
    return os.path.join(MANIFEST_DIR, f"{Path(product_path).stem}.manifest.json")


# ================= CLI =================

def _cli_main() -> None:
    """命令行入口：uv run python -m utils.manifest <product> [source...]

    stage 和角色通过环境变量 DACHUANG_STAGE 传入，便于 scripts 脚本组装。
    """
    import argparse
    import sys as _sys

    parser = argparse.ArgumentParser(description="生成产品 manifest 证据链")
    parser.add_argument("product", help="产品 nc 文件路径")
    parser.add_argument("sources", nargs="*", help="依赖的输入文件（可选）")
    args = parser.parse_args()

    if not os.path.exists(args.product):
        parser.error(f"产品文件不存在: {args.product}")

    stage = os.environ.get("DACHUANG_STAGE", "product")
    manifest = build_manifest(
        product_path=args.product,
        source_files=args.sources,
        stage=stage,
    )
    out = write_manifest(args.product, manifest)
    print(f"[OK] manifest 已生成: {out}")
    _sys.exit(0)


if __name__ == "__main__":
    _cli_main()
