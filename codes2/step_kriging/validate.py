"""validate.py — 克里金插值的留一交叉验证（LOO）与精度指标

留一法：依次剔除一个站点，用其余站点建模并预测被剔除站点，
得到无偏的插值精度估计（RMSE / Bias / Corr / MAE）。
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gridding import fit_model_for_time, is_constant_field, lonlat_to_km  # noqa: E402
from kriging_core import KrigingParams, OrdinaryKriging  # noqa: E402

logger = logging.getLogger(__name__)


class ValidationError(RuntimeError):
    """交叉验证无法执行（样本不足等）"""


@dataclass(frozen=True)
class ValidationMetrics:
    """插值精度指标"""

    rmse: float
    bias: float
    corr: float
    mae: float
    n: int


def evaluate(pred: np.ndarray, obs: np.ndarray) -> ValidationMetrics:
    """计算精度指标"""
    pred = np.asarray(pred, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[mask], obs[mask]
    if len(obs) < 2:
        raise ValidationError(f"有效样本不足: {len(obs)}")
    rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
    bias = float(np.mean(pred - obs))
    mae = float(np.mean(np.abs(pred - obs)))
    if np.std(pred) > 1e-12 and np.std(obs) > 1e-12:
        corr = float(np.corrcoef(pred, obs)[0, 1])
    else:
        corr = float("nan")
    return ValidationMetrics(rmse=rmse, bias=bias, corr=corr, mae=mae, n=int(len(obs)))


def _uses_global_system(n: int, params: KrigingParams) -> bool:
    if params.mode == "global":
        return True
    return params.mode == "auto" and n - 1 <= params.max_global_stations


def _leave_one_out_global(
    coords_km: np.ndarray,
    values: np.ndarray,
    model,
    params: KrigingParams,
) -> np.ndarray:
    """全局克里金留一法：增广矩阵求逆后一次得到全部留一预测。

    对增广矩阵 A = [[Γ, 1], [1ᵀ, 0]]，去掉第 i 行/列后的局部系统右端
    恰好是 A 的第 i 列（γ(x_i, x_j) 与约束 1），由分块矩阵求逆可得
    LOO 预测 = z_i − (A⁻¹ z)_i / (A⁻¹)_ii。
    """
    n = len(values)
    gamma = model.gamma(cdist(coords_km, coords_km))
    a = np.ones((n + 1, n + 1), dtype=np.float64)
    a[:n, :n] = gamma
    a[n, n] = 0.0
    diag = np.arange(n)
    a[diag, diag] += params.jitter * max(float(gamma.max()), 1.0)
    try:
        inverse = np.linalg.inv(a)
    except np.linalg.LinAlgError as exc:
        raise ValidationError(f"留一验证矩阵求逆失败: {exc}") from exc
    return values - (inverse[:n, :n] @ values) / np.diag(inverse)[:n]


def leave_one_out(
    coords_km: np.ndarray,
    values: np.ndarray,
    model,
    params: KrigingParams,
) -> np.ndarray:
    """留一交叉验证，返回每个站点的预测值"""
    coords_km = np.asarray(coords_km, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 3:
        raise ValidationError(f"站点数不足，无法留一验证: {n}")

    if _uses_global_system(n, params):
        return _leave_one_out_global(coords_km, values, model, params)

    preds = np.empty(n, dtype=np.float64)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        interpolator = OrdinaryKriging(coords_km[keep], values[keep], model, params)
        preds[i] = interpolator.predict(coords_km[i : i + 1]).values[0]
    return preds


def run_loo_validation(
    df_stn: pd.DataFrame,
    params: KrigingParams,
    model_choice: str,
    n_lags: int,
    max_lag_ratio: float,
    lon0: float,
    lat0: float,
    min_stations: int,
    max_times: int | None = None,
) -> pd.DataFrame:
    """按时间逐时次做留一验证，返回明细表

    Args:
        df_stn: 长表，需含 lon/lat/time/obs 列
        params: 克里金求解参数
        model_choice: 变异函数模型或 "auto"
        n_lags: 滞后分箱数
        max_lag_ratio: 最大滞后距离占包围盒对角线的比例
        lon0, lat0: 投影原点
        min_stations: 单时次最少站点数
        max_times: 最多验证的时次数（None 表示全部）
    """
    times = np.sort(df_stn["time"].unique())
    if max_times is not None and len(times) > max_times:
        step = max(len(times) // max_times, 1)
        times = times[::step][:max_times]

    records: list[dict] = []
    for t in times:
        sub = df_stn[df_stn["time"] == t].dropna(subset=["lon", "lat", "obs"])
        if len(sub) < min_stations:
            logger.warning("时次 %s 站点数 %d 不足，跳过", t, len(sub))
            continue
        values = sub["obs"].to_numpy(dtype=np.float64)
        coords_km = lonlat_to_km(
            sub["lon"].to_numpy(), sub["lat"].to_numpy(), lon0, lat0
        )
        if is_constant_field(values):
            logger.info("时次 %s 为常数场，跳过验证", t)
            continue
        try:
            model = fit_model_for_time(coords_km, values, model_choice, n_lags, max_lag_ratio)
            preds = leave_one_out(coords_km, values, model, params)
            metrics = evaluate(preds, values)
        except Exception as exc:
            logger.warning("时次 %s 验证失败: %s", t, exc)
            continue
        records.append(
            {
                "time": pd.Timestamp(t),
                "n_station": metrics.n,
                "model": model.model,
                "nugget": model.nugget,
                "sill": model.sill,
                "range_km": model.range_,
                **asdict(metrics),
            }
        )

    if not records:
        raise ValidationError("没有任何时次通过验证")
    return pd.DataFrame(records)
