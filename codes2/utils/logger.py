"""
logger.py — 统一日志模块
- 自动创建 logs/ 目录
- 输出到控制台 + 按日滚动的文件
- 替换 sys.stdout，所有 print() 自动落盘
- 提供 get_logger() 供各模块使用
"""

import sys
import os
import logging
from datetime import datetime
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
_LOG_FILE = _LOG_DIR / f"preprocess_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


_LOGGER_READY: bool = False


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger，确保格式统一"""
    if not _LOGGER_READY:
        setup_logger()
    return logging.getLogger(name)


def setup_logger(level: str = "INFO") -> None:
    """配置日志：控制台 + 文件，不替换 sys.stdout。"""
    global _LOGGER_READY
    if _LOGGER_READY:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    _LOGGER_READY = True
    logging.getLogger(__name__).info("日志已初始化 → %s", _LOG_FILE)


def get_log_file() -> str:
    return str(_LOG_FILE)
