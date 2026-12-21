"""variogram.py — 经验变异函数计算与理论模型拟合

半变异函数 γ(h) 的四种理论模型（h 为滞后距离，a 为变程，c0 为块金，c 为基台）：

- spherical   : h<=a 时 c0 + (c-c0)*(1.5*h/a - 0.5*(h/a)^3)，h>a 时 c
- exponential : c0 + (c-c0)*(1 - exp(-3h/a))          （a 为有效变程）
- gaussian    : c0 + (c-c0)*(1 - exp(-3*(h/a)^2))
- linear      : c0 + (c-c0)*(h/a)，不设平台（c 为参考距离 a 处的半方差）

所有函数均为纯 numpy/scipy 实现，不依赖外部地统计库。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

MODELS: tuple[str, ...] = ("spherical", "exponential", "gaussian", "linear")
# 块金占基台的最小/最大比例：防止零块金高斯模型导致克里金矩阵病态
MIN_NUGGET_RATIO: float = 0.01
MAX_NUGGET_RATIO: float = 0.99


class VariogramError(RuntimeError):
    """变异函数拟合失败（样本不足、参数不可识别等）"""


@dataclass(frozen=True)
class VariogramModel:
    """理论变异函数参数"""

    model: str
    nugget: float
    sill: float
    range_: float

    def gamma(self, h: np.ndarray) -> np.ndarray:
        """计算半变异函数值 γ(h)；γ(0)=0，h→0⁺ 的极限为块金值"""
        if self.model not in MODELS:
            raise VariogramError(f"未知的变异函数模型: {self.model}")
        h = np.asarray(h, dtype=np.float64)
        r = np.clip(h / max(self.range_, 1e-12), 0.0, None)
        if self.model == "spherical":
            core = np.where(r <= 1.0, 1.5 * r - 0.5 * r**3, 1.0)
        elif self.model == "exponential":
            core = 1.0 - np.exp(-3.0 * r)
        elif self.model == "gaussian":
            core = 1.0 - np.exp(-3.0 * r**2)
        else:  # unbounded linear variogram; unlike a truncated line, valid in 2-D
            core = r
        values = self.nugget + (self.sill - self.nugget) * core
        return np.where(h > 0.0, values, 0.0)


@dataclass(frozen=True)
class EmpiricalVariogram:
    """经验变异函数（按滞后分箱的统计结果）"""

    lags: np.ndarray
    semivariance: np.ndarray
    counts: np.ndarray


def empirical_variogram(
    coords_km: np.ndarray,
    values: np.ndarray,
    n_lags: int = 12,
    max_lag: float | None = None,
) -> EmpiricalVariogram:
    """计算经验变异函数（Matheron 估计量）

    Args:
        coords_km: 站点坐标 (n, 2)，单位 km
        values: 观测值 (n,)
        n_lags: 滞后分箱数
        max_lag: 最大滞后距离（km）；None 时取站点包围盒对角线的一半

    Returns:
        EmpiricalVariogram：各箱中心距离、半方差、样本对数
    """
    coords_km = np.asarray(coords_km, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if coords_km.ndim != 2 or coords_km.shape[1] != 2:
        raise VariogramError("coords_km 形状必须为 (n, 2)")
    if len(values) != len(coords_km):
        raise VariogramError("coords_km 与 values 长度不一致")
    if len(values) < 3:
        raise VariogramError(f"站点数不足，无法计算变异函数: {len(values)}")

    if max_lag is None:
        span = coords_km.max(axis=0) - coords_km.min(axis=0)
        max_lag = float(np.hypot(span[0], span[1])) * 0.5
    if max_lag <= 0:
        raise VariogramError("max_lag 必须为正数")

    dist = cdist(coords_km, coords_km)
    iu = np.triu_indices(len(values), k=1)
    pair_dist = dist[iu]
    pair_sq = 0.5 * (values[iu[0]] - values[iu[1]]) ** 2

    edges = np.linspace(0.0, max_lag, n_lags + 1)
    idx = np.digitize(pair_dist, edges) - 1

    lags = np.empty(n_lags, dtype=np.float64)
    semivar = np.full(n_lags, np.nan, dtype=np.float64)
    counts = np.zeros(n_lags, dtype=np.int64)
    for k in range(n_lags):
        mask = idx == k
        counts[k] = int(mask.sum())
        lags[k] = 0.5 * (edges[k] + edges[k + 1])
        if counts[k] > 0:
            semivar[k] = float(pair_sq[mask].mean())
    return EmpiricalVariogram(lags=lags, semivariance=semivar, counts=counts)


def _fit_one(
    lags: np.ndarray,
    semivar: np.ndarray,
    weights: np.ndarray,
    model: str,
    sill_guess: float,
) -> tuple[VariogramModel, float]:
    """单模型加权最小二乘拟合，返回 (模型, 加权残差平方和)。

    参数化为 [基台, 块金占比, 变程]，块金占比限制在 [MIN_NUGGET_RATIO, MAX_NUGGET_RATIO]，
    保证 0 < 块金 < 基台、半变异函数单调不减且克里金方程组数值稳定。
    """
    upper_sill = max(float(np.nanmax(semivar)) * 5.0, sill_guess * 5.0, 1e-8)
    x0 = np.array([max(sill_guess, 1e-8), 0.1, max(float(lags.max()), 1e-6)])
    lower = np.array([1e-12, MIN_NUGGET_RATIO, max(float(lags.min()), 1e-6)])
    upper = np.array([upper_sill, MAX_NUGGET_RATIO, float(lags.max()) * 3.0])
    x0 = np.clip(x0, lower + 1e-8, upper - 1e-8)

    def residual(p: np.ndarray) -> np.ndarray:
        sill, nugget_ratio, range_km = p
        mdl = VariogramModel(
            model, float(sill * nugget_ratio), float(sill), float(range_km)
        )
        return np.sqrt(weights) * (mdl.gamma(lags) - semivar)

    result = least_squares(residual, x0, bounds=(lower, upper), method="trf")
    if not result.success:
        raise VariogramError(f"{model} 拟合未收敛: {result.message}")
    sill, nugget_ratio, range_km = (float(v) for v in result.x)
    sse = float(np.sum(residual(result.x) ** 2))
    return VariogramModel(model, sill * nugget_ratio, sill, range_km), sse


def fit_variogram(
    emp: EmpiricalVariogram,
    model: str = "spherical",
    sill_guess: float | None = None,
) -> VariogramModel:
    """拟合单个理论模型"""
    mask = np.isfinite(emp.semivariance) & (emp.counts > 0)
    if mask.sum() < 3:
        raise VariogramError(f"有效滞后箱不足 3 个（实际 {int(mask.sum())}）")
    lags = emp.lags[mask]
    semivar = emp.semivariance[mask]
    weights = emp.counts[mask].astype(np.float64)
    if sill_guess is None:
        sill_guess = float(np.nanmax(semivar))
    fitted, _ = _fit_one(lags, semivar, weights, model, sill_guess)
    return fitted


def fit_best_variogram(
    emp: EmpiricalVariogram,
    candidates: tuple[str, ...] = MODELS,
    sill_guess: float | None = None,
) -> VariogramModel:
    """遍历候选模型，返回加权残差平方和最小的模型"""
    mask = np.isfinite(emp.semivariance) & (emp.counts > 0)
    if mask.sum() < 3:
        raise VariogramError(f"有效滞后箱不足 3 个（实际 {int(mask.sum())}）")
    lags = emp.lags[mask]
    semivar = emp.semivariance[mask]
    weights = emp.counts[mask].astype(np.float64)
    if sill_guess is None:
        sill_guess = float(np.nanmax(semivar))

    best: VariogramModel | None = None
    best_sse = np.inf
    failures: list[str] = []
    for name in candidates:
        try:
            fitted, sse = _fit_one(lags, semivar, weights, name, sill_guess)
        except VariogramError as exc:
            failures.append(f"{name}: {exc}")
            continue
        if sse < best_sse:
            best, best_sse = fitted, sse
    if best is None:
        raise VariogramError("全部候选模型拟合失败: " + "; ".join(failures))
    return best
