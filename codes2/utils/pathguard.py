"""pathguard.py - 输入路径前置校验

在调度/入口层校验关键输入存在性，避免跑到一半才发现路径缺失。
- 必检文件：模板 NC、站点 Excel、北京 SHP
- 必检目录：输出目录
- 可选数据目录：数据源缺失只警告（可能是增量期暂未下载）

默认 warn 不阻断；strict=True 时缺失必检项抛 MissingInputError。
全部文本使用 ASCII 标记，避免 Windows GBK 编码问题（进化.md #002）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

# 必检文件（缺失即视为严重问题）
REQUIRED_FILES = [
    "MASTER_TEMPLATE_PATH",
    "SHP_PATH",
    "STATION_PATH",
]
# 必检目录（缺失即视为严重问题）
REQUIRED_DIRS = [
    "OUT_DIR_CLIP",
]
# 可选数据目录（缺失仅提示，增量期可能尚未下载）
OPTIONAL_DIRS = [
    "DIR_RADAR",
    "DIR_RUISI",
    "DIR_EC",
    "DIR_WG",
    "DIR_DL",
    "DIR_CAIYUN",
]


class MissingInputError(RuntimeError):
    """必检输入缺失"""


def _path_for(config_module, attr: str) -> Path | None:
    val = getattr(config_module, attr, None)
    if val is None:
        return None
    return Path(val)


def verify_inputs(
    config_module,
    strict: bool = False,
) -> list[str]:
    """校验输入存在性，返回所有缺失项描述列表。

    Args:
        config_module: codes2.config 或等价的配置模块
        strict: True 时必检项缺失抛 MissingInputError
    """
    issues: list[str] = []

    for attr in REQUIRED_FILES:
        p = _path_for(config_module, attr)
        if p is None or not p.is_file():
            rel = "" if p is None else f" [{p}]"
            issues.append(f"[MISSING] 必检文件缺失: {attr}{rel}")

    for attr in REQUIRED_DIRS:
        p = _path_for(config_module, attr)
        if p is None or not p.is_dir():
            rel = "" if p is None else f" [{p}]"
            issues.append(f"[MISSING] 必检目录缺失: {attr}{rel}")

    for attr in OPTIONAL_DIRS:
        p = _path_for(config_module, attr)
        if p is None or not p.is_dir():
            logger.warning("[WARN] 数据目录缺失（可能尚未下载）: %s", attr)

    for issue in issues:
        logger.warning("%s", issue)

    if strict and issues:
        raise MissingInputError(
            "前置校验未通过（%d 项必检缺失）:\n" % len(issues) + "\n".join(issues)
        )
    return issues


def require_paths(
    paths: Iterable[str | Path],
    strict: bool = True,
) -> list[str]:
    """通用路径存在性校验（供非 config 场景直接传入路径列表）。"""
    issues: list[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            issues.append(f"[MISSING] {raw}")
    if strict and issues:
        raise MissingInputError(
            "路径校验未通过:\n" + "\n".join(issues)
        )
    return issues