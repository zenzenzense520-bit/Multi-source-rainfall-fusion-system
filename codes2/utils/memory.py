"""memory.py - 可用内存查询与动态并发数计算

背景：进化.md #004 记录过 ProcessPoolExecutor 因页面文件不足崩溃
（WinError 1455）。本模块提供：
- available_memory_mb(): 跨平台获取物理可用内存（Windows/Linux，标准库实现）
- resolve_max_workers(): 基于内存估算的并发数，支持环境变量覆盖

规则：
- 禁止使用 os.cpu_count() - 2 作为默认值
- 一律优先读取环境变量 DACHUANG_MAX_WORKERS / DACHUANG_WORKER_MEMORY_MB
- 全部文本使用 ASCII 标记，避免 Windows GBK 控制台编码问题（进化.md #002）
"""

from __future__ import annotations

import os

# 默认并发上限（不依赖 CPU 核数，4 为经验值：单 worker 峰值约 1~1.5GB）
DEFAULT_MAX_WORKERS = 4
# 每个 worker 的峰值内存估算（MB）。step1 小文件网格可低于此值，
# VGLM/PDF/BMA 训练需加载多个 NC，取 1024MB 保守值。
DEFAULT_WORKER_MEMORY_MB = 1024
# 可用内存用于 worker 的比例上限，保留系统余量
MEMORY_FRACTION = 0.75
# 保留的系统余量（MB）
MEMORY_RESERVE_MB = 512

_ENV_MAX_WORKERS = "DACHUANG_MAX_WORKERS"
_ENV_WORKER_MEMORY_MB = "DACHUANG_WORKER_MEMORY_MB"


def available_memory_mb() -> int:
    """返回当前可用物理内存（MB）。

    Windows 用 GlobalMemoryStatusEx；Linux 用 /proc/meminfo 的 MemAvailable。
    获取失败返回 -1，调用方应回退到保守值。
    """
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            return -1
        return -1
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb // 1024
    except Exception:
        pass
    return -1


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        val = int(raw.strip())
    except (TypeError, ValueError):
        return default
    return val if val > 0 else default


def resolve_max_workers(
    cap: int | None = None,
    per_worker_mb: int | None = None,
) -> int:
    """计算并返回安全的并行 worker 数。

    优先级：
    1. 环境变量 DACHUANG_MAX_WORKERS（显式覆盖）
    2. 基于可用内存的动态估算：min(cap, floor(可用*比例 / per_worker))
    3. 内存查询失败时回退到 cap（保守上限，默认 4）

    Args:
        cap: 并发上限，None 使用内置默认 4
        per_worker_mb: 单个 worker 峰值内存估算，None 使用内置默认 1024
    """
    cap = cap or DEFAULT_MAX_WORKERS
    per_worker = _env_int(_ENV_WORKER_MEMORY_MB, per_worker_mb or DEFAULT_WORKER_MEMORY_MB)

    env_cap = _env_int(_ENV_MAX_WORKERS, 0)
    if env_cap > 0:
        return max(1, env_cap)

    avail = available_memory_mb()
    if avail <= 0:
        return max(1, cap)

    budget = int(avail * MEMORY_FRACTION) - MEMORY_RESERVE_MB
    mem_workers = max(1, budget // per_worker)
    return max(1, min(cap, mem_workers))


def estimate_worker_peak_mb(
    n_times: int,
    grid_cells: int = 465 * 358,
    bytes_per_cell: int = 4,
    overhead_ratio: float = 3.0,
) -> int:
    """按数据量估算每个 worker 的峰值内存（MB）。

    峰值 = 单文件数组字节数 * 附加开销系数（xarray/重投影中间对象）。
    仅作量级参考，最终仍以 resolve_max_workers 为准。
    """
    est = n_times * grid_cells * bytes_per_cell * overhead_ratio
    return max(1, int(est // (1024 * 1024)))