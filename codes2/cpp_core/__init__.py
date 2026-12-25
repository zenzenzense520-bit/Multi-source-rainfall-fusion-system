"""fast_core — 高性能计算内核 (C DLL + ctypes)

优先加载 C DLL (fast_core.dll)，不可用时自动回退纯 Python 实现。

用法:
    from codes2.cpp_core import fast_core
    fused = fast_core.weighted_fusion_3d(sources, weights, fill=-99999.0)
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# 加载 DLL
_dll = None
_dll_path = Path(__file__).parent / "fast_core.dll"
if _dll_path.exists():
    try:
        _dll = ctypes.CDLL(str(_dll_path))
    except OSError:
        _dll = None

_HAS_CPP = _dll is not None


def weighted_fusion_3d(
    sources: Sequence[np.ndarray],
    weights: Sequence[float],
    fill: float = -99999.0,
) -> np.ndarray:
    """多源加权融合，自动跳过 NaN 和 fill 值。"""
    if _HAS_CPP and all(s.dtype == np.float32 and s.ndim == 3 for s in sources):
        return _fusion_cpp(list(sources), list(weights), float(fill))
    return _fusion_py(sources, weights, fill)


def _fusion_cpp(sources, weights, fill):
    T, Y, X = sources[0].shape
    n_src = len(sources)

    # 创建 C 指针数组
    src_arr = (ctypes.POINTER(ctypes.c_float) * n_src)()
    for i, s in enumerate(sources):
        src_arr[i] = s.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    w_arr = (ctypes.c_double * n_src)(*weights)
    out = np.zeros((T, Y, X), dtype=np.float32)
    out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    _dll.weighted_fusion_3d(
        src_arr, w_arr,
        ctypes.c_int(n_src), ctypes.c_int(T),
        ctypes.c_int(Y), ctypes.c_int(X),
        ctypes.c_double(fill), out_ptr,
    )
    return out


def _fusion_py(sources, weights, fill):
    T, Y, X = sources[0].shape
    out = np.zeros((T, Y, X), dtype=np.float32)
    for t in range(T):
        for y in range(Y):
            for x in range(X):
                v_sum = 0.0
                w_sum = 0.0
                for s, w in zip(sources, weights):
                    val = s[t, y, x]
                    if np.isnan(val) or abs(float(val) - fill) < 1e-6:
                        continue
                    v_sum += w * val
                    w_sum += w
                out[t, y, x] = v_sum / w_sum if w_sum > 0 else 0.0
    return out


def neighborhood_mean_2d(
    grid: np.ndarray, radius: int, fill: float = -99999.0,
) -> np.ndarray:
    """圆形窗口邻域均值平滑。"""
    if _HAS_CPP and grid.dtype == np.float32 and grid.ndim == 2:
        return _neighbor_cpp(grid, radius, fill)
    return _neighbor_py(grid, radius, fill)


def _neighbor_cpp(grid, radius, fill):
    Y, X = grid.shape
    out = np.zeros_like(grid, dtype=np.float32)
    _dll.neighborhood_mean_2d(
        grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(Y), ctypes.c_int(X),
        ctypes.c_int(radius), ctypes.c_double(fill),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def _neighbor_py(grid, radius, fill):
    Y, X = grid.shape
    out = np.zeros_like(grid, dtype=np.float32)
    r2 = radius * radius
    for y in range(Y):
        for x in range(X):
            v_sum = 0.0
            count = 0
            y0, y1 = max(0, y - radius), min(Y - 1, y + radius)
            x0, x1 = max(0, x - radius), min(X - 1, x + radius)
            for dy in range(y0, y1 + 1):
                for dx in range(x0, x1 + 1):
                    if (dy - y) ** 2 + (dx - x) ** 2 > r2:
                        continue
                    val = grid[dy, dx]
                    if np.isnan(val) or abs(float(val) - fill) < 1e-6:
                        continue
                    v_sum += val
                    count += 1
            out[y, x] = v_sum / count if count > 0 else 0.0
    return out


def quantile_1d(data: np.ndarray, q: float) -> float:
    """快速分位数计算。"""
    if _HAS_CPP and data.ndim == 1:
        valid = data[~np.isnan(data)].astype(np.float32)
        if len(valid) == 0:
            return float("nan")
        result = _dll.quantile_1d(
            valid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(len(valid)),
            ctypes.c_double(q),
        )
        return float(result)
    valid = data[~np.isnan(data)].ravel()
    if len(valid) == 0:
        return float("nan")
    return float(np.quantile(valid, q))


def info() -> dict:
    return {
        "cpp_available": _HAS_CPP,
        "backend": "C++ (fast_core.dll)" if _HAS_CPP else "Python fallback",
        "dll_path": str(_dll_path) if _HAS_CPP else None,
    }


def neighborhood_median_2d(
    grid: np.ndarray, size: int = 3, fill: float = -99999.0,
) -> np.ndarray:
    """方窗邻域中值滤波。"""
    if _HAS_CPP and grid.dtype == np.float32 and grid.ndim == 2:
        return _median_cpp(grid, size, fill)
    return _median_py(grid, size, fill)


def _median_cpp(grid, size, fill):
    Y, X = grid.shape
    out = np.zeros_like(grid, dtype=np.float32)
    _dll.neighborhood_median_2d(
        grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(Y), ctypes.c_int(X),
        ctypes.c_int(size), ctypes.c_double(fill),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def _median_py(grid, size, fill):
    from scipy.ndimage import median_filter
    safe = grid.copy()
    safe[np.isnan(safe) | (np.abs(safe - fill) < 1e-6)] = 0.0
    return median_filter(safe, size=size).astype(np.float32)


def quantile_mapping(
    data: np.ndarray,
    m_sorted: np.ndarray,
    o_sorted: np.ndarray,
    q: np.ndarray,
    rain_threshold: float = 0.1,
) -> np.ndarray:
    """批量分位数映射 (QM) 校正。

    对 >= rain_threshold 的有效像素执行:
        q_x = interp(x, m_sorted, q)
        y   = interp(q_x, q, o_sorted)
    """
    if _HAS_CPP and data.dtype == np.float32:
        return _qm_cpp(data, m_sorted, o_sorted, q, rain_threshold)
    return _qm_py(data, m_sorted, o_sorted, q, rain_threshold)


def _qm_cpp(data, m_sorted, o_sorted, q, rain_threshold):
    flat_in = data.ravel().astype(np.float32)
    flat_out = np.empty_like(flat_in)
    m_s = np.ascontiguousarray(m_sorted, dtype=np.float32)
    o_s = np.ascontiguousarray(o_sorted, dtype=np.float32)
    q_a = np.ascontiguousarray(q, dtype=np.float32)
    _dll.quantile_mapping(
        flat_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(len(flat_in)),
        m_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(len(m_s)),
        o_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(len(o_s)),
        q_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(len(q_a)),
        ctypes.c_double(rain_threshold),
        flat_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return flat_out.reshape(data.shape)


def _qm_py(data, m_sorted, o_sorted, q, rain_threshold):
    out = data.copy()
    flat = out.ravel()
    mask_valid = np.isfinite(flat)
    mask_rain = mask_valid & (flat >= rain_threshold)
    x = flat[mask_rain]
    if x.size > 0:
        q_x = np.interp(x, m_sorted, q, left=0.0, right=1.0)
        y = np.interp(q_x, q, o_sorted, left=o_sorted[0], right=o_sorted[-1])
        flat[mask_rain] = y
    return out
