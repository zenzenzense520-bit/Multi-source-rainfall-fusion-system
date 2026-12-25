"""gridding.py — 站点观测 → 1km 网格的克里金插值主流程

流程：读取网格模板 → 逐时次取站点观测 → 拟合变异函数 → 普通克里金预测
→ 写入 NetCDF（增量追加，可断点续跑）。
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kriging_core import KrigingParams, OrdinaryKriging  # noqa: E402
from variogram import (  # noqa: E402
    VariogramModel,
    empirical_variogram,
    fit_best_variogram,
    fit_variogram,
)

logger = logging.getLogger(__name__)

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320
# 极差低于该阈值时视为常数场，跳过变异函数拟合（避免退化拟合）
CONSTANT_TOL: float = 1e-6


class GriddingError(RuntimeError):
    """网格插值流程错误（模板缺失、坐标无法识别等）"""


@dataclass(frozen=True)
class GridSpec:
    """规则网格定义（1 维经纬度坐标）"""

    lon: np.ndarray
    lat: np.ndarray
    lon0: float
    lat0: float

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.lat), len(self.lon))

    def targets_km(self) -> np.ndarray:
        """返回 (H*W, 2) 的目标点坐标（km），行序为 lat 外层、lon 内层"""
        lon2d, lat2d = np.meshgrid(self.lon, self.lat)
        return lonlat_to_km(lon2d.ravel(), lat2d.ravel(), self.lon0, self.lat0)


def lonlat_to_km(
    lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float
) -> np.ndarray:
    """局部等距圆柱投影：经纬度 → 以 (lon0, lat0) 为原点的平面坐标（km）"""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    x = (lon - lon0) * KM_PER_DEG_LON * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * KM_PER_DEG_LAT
    return np.column_stack([x.ravel(), y.ravel()])


def _open_dataset(path: str | Path) -> xr.Dataset:
    try:
        return xr.open_dataset(path, engine="h5netcdf")
    except Exception as exc:
        logger.debug("h5netcdf 打开失败，回退默认引擎: %s", exc)
        return xr.open_dataset(path)


def _coord_1d(ds: xr.Dataset, names: tuple[str, ...], label: str) -> np.ndarray:
    for name in names:
        if name in ds.coords:
            values = np.asarray(ds[name].values, dtype=np.float64)
            if values.ndim == 1:
                return values
    raise GriddingError(f"网格模板缺少 1 维{label}坐标（候选: {names}）")


def load_grid_template(path: str | Path) -> GridSpec:
    """读取网格模板 NC，返回网格定义"""
    path = Path(path)
    if not path.exists():
        raise GriddingError(f"网格模板不存在: {path}")
    ds = _open_dataset(path)
    try:
        lon = _coord_1d(ds, ("lon", "x"), "经度")
        lat = _coord_1d(ds, ("lat", "y"), "纬度")
    finally:
        ds.close()
    return GridSpec(
        lon=lon,
        lat=lat,
        lon0=float(lon.mean()),
        lat0=float(lat.mean()),
    )


def fit_model_for_time(
    coords_km: np.ndarray,
    values: np.ndarray,
    model_choice: str,
    n_lags: int,
    max_lag_ratio: float,
) -> VariogramModel:
    """按配置拟合当前时次的变异函数"""
    span = coords_km.max(axis=0) - coords_km.min(axis=0)
    max_lag = float(np.hypot(span[0], span[1])) * max_lag_ratio
    emp = empirical_variogram(coords_km, values, n_lags=n_lags, max_lag=max_lag)
    sill_guess = float(np.var(values))
    if model_choice == "auto":
        return fit_best_variogram(emp, sill_guess=sill_guess)
    return fit_variogram(emp, model=model_choice, sill_guess=sill_guess)


def is_constant_field(values: np.ndarray) -> bool:
    """判断是否为常数场（极差小于容差）"""
    return float(np.ptp(values)) <= CONSTANT_TOL


def _validate_field(field: np.ndarray, label: str) -> None:
    ratio_nan = float(np.isnan(field).mean())
    if ratio_nan > 0.5:
        logger.warning("%s 的 NaN 比例过高: %.1f%%", label, ratio_nan * 100)
    finite = field[np.isfinite(field)]
    if finite.size and finite.min() < 0:
        logger.warning("%s 出现负值（已截断为 0）: min=%.4f", label, finite.min())


def interpolate_one_time(
    df_time: pd.DataFrame,
    grid: GridSpec,
    targets_km: np.ndarray,
    params: KrigingParams,
    model_choice: str,
    n_lags: int,
    max_lag_ratio: float,
) -> tuple[np.ndarray, np.ndarray, VariogramModel | None, int]:
    """单个时次的插值

    Returns:
        (降水场 H×W, 方差场 H×W, 变异函数模型或 None(常数场), 参与站点数)
    """
    coords_km = lonlat_to_km(
        df_time["lon"].to_numpy(), df_time["lat"].to_numpy(), grid.lon0, grid.lat0
    )
    values = df_time["obs"].to_numpy(dtype=np.float64)
    n_station = len(values)

    if is_constant_field(values):
        const = float(np.mean(values))
        field = np.full(grid.shape, const, dtype=np.float64)
        var = np.zeros(grid.shape, dtype=np.float64)
        return field, var, None, n_station

    model = fit_model_for_time(coords_km, values, model_choice, n_lags, max_lag_ratio)
    result = OrdinaryKriging(coords_km, values, model, params).predict(targets_km)
    field = np.clip(result.values.reshape(grid.shape), 0.0, None)
    var = result.variance.reshape(grid.shape)
    _validate_field(field, "克里金降水场")
    return field, var, model, n_station


def build_dataset(
    time: pd.Timestamp, grid: GridSpec, field: np.ndarray, variance: np.ndarray
) -> xr.Dataset:
    """组装单时次 Dataset"""
    ds = xr.Dataset(
        {
            "precip_kriging": (("lat", "lon"), field.astype(np.float32)),
            "precip_kriging_var": (("lat", "lon"), variance.astype(np.float32)),
        },
        coords={"lat": grid.lat, "lon": grid.lon, "time": [np.datetime64(time)]},
    )
    ds["precip_kriging"].attrs.update(
        units="mm/h", long_name="ordinary kriging precipitation"
    )
    ds["precip_kriging_var"].attrs.update(
        units="mm^2/h^2", long_name="kriging prediction variance"
    )
    ds.attrs.update(
        title="Beijing 1km Hourly Precipitation — Ordinary Kriging",
        crs="EPSG:4490 (CGCS2000)",
        method="ordinary kriging (station observations)",
    )
    return ds
