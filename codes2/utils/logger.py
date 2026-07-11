"""
logger.py — 统一日志模块
- 自动创建 logs/ 目录
- 输出到控制台 + 按日滚动的文件
- 替换 sys.stdout，所有 print() 自动落盘
"""

import sys
import os
import logging
from datetime import datetime
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
_LOG_FILE = _LOG_DIR / f"preprocess_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


class _TeeStream:
    """同时写到文件句柄和原始 stdout"""

    def __init__(self, file_handle, original_stdout):
        self._file = file_handle
        self._stdout = original_stdout

    def write(self, text):
        self._file.write(text)
        self._file.flush()
        self._stdout.write(text)
        self._stdout.flush()

    def flush(self):
        self._file.flush()
        self._stdout.flush()


_LOGGER_READY: bool = False


def setup_logger():
    """配置日志：控制台 + 文件，替换 sys.stdout"""
    global _LOGGER_READY
    if _LOGGER_READY:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    file_handle = open(_LOG_FILE, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = _TeeStream(file_handle, original_stdout)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(_LOG_FILE, encoding="utf-8"),
        ],
    )
    _LOGGER_READY = True
    logging.info("日志已初始化 → %s", _LOG_FILE)


def get_log_file() -> str:
    return str(_LOG_FILE)
