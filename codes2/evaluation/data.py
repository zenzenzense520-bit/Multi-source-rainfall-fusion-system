"""已写入：逐源提取站点雨量；严格同小时对齐，保留缺测。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from .metrics import FloatArray


@dataclass(frozen=True)
class Source:
    name: str
    file: str
    variable: str


RAW_SOURCES = (
    Source("radar", "rr_forecast_1h_clipped.nc", "rr_precip"),
    Source("dl", "dl_forecast_clipped.nc", "dl_precip"),
    Source("ec", "ec_forecast_clipped.nc", "ec_precip"),
    Source("wg", "wg_forecast_1h_clipped.nc", "wg_precip"),
)


def extractSource(path: Path, variable: str, samples: pd.DataFrame) -> FloatArray:
    result = np.full(len(samples), np.nan, dtype=np.float64)
    # h5netcdf 支持中文路径；只提取站点，避免四源整网格同时驻留。
    with xr.open_dataset(path, engine="h5netcdf") as dataset:
        field = dataset[variable]
        if "x" in field.dims:
            field = field.rename(x="lon")
        if "y" in field.dims:
            field = field.rename(y="lat")
        if set(field.dims) != {"time", "lat", "lon"}:
            raise ValueError(f"{path.name} 必须先规范为 time/lat/lon 三维小时数据")
        field = field.transpose("time", "lat", "lon")
        times = pd.DatetimeIndex(field.time.values)
        if times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError(f"{path.name} 时间轴含缺失、重复或乱序")
        if not times.equals(times.floor("h")):
            raise ValueError(f"{path.name} 尚未聚合至整点小时，不能直接混入评估")
        stationTimes = pd.DatetimeIndex(samples.time)
        if times.tz != stationTimes.tz:
            raise ValueError("源与观测时区不一致；请在上游显式转换")
        lon, lat = field.lon.values, field.lat.values
        if lon.ndim != 1 or lat.ndim != 1 or not len(lon) or not len(lat):
            raise ValueError("只支持非空一维经纬度网格")
        if not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError("网格坐标含无效值")
        if np.max(np.abs(lon)) > 180 or np.max(np.abs(lat)) > 90:
            raise ValueError("坐标不是经纬度，请先完成重投影")
        timeIndex = times.get_indexer(stationTimes)  # 精确匹配，不使用未来或陈旧帧。
        # 修改：pandas 可能返回只读数组，组合条件时创建新数组。
        inside = (
            samples.lon.between(lon.min(), lon.max()).to_numpy()
            & samples.lat.between(lat.min(), lat.max()).to_numpy()
        )
        valid = (timeIndex >= 0) & inside
        if valid.any():
            gridLon, gridLat = np.meshgrid(lon, lat)
            tree = cKDTree(np.column_stack((gridLon.ravel(), gridLat.ravel())))
            _, flat = tree.query(samples.loc[valid, ["lon", "lat"]].to_numpy())
            values = field.isel(
                time=xr.DataArray(timeIndex[valid], dims="sample"),
                lat=xr.DataArray(flat // len(lon), dims="sample"),
                lon=xr.DataArray(flat % len(lon), dims="sample"),
            ).values
            result[valid] = values
    return result


def loadSamples(stationFile: Path, sourceDirectory: Path) -> tuple[pd.DataFrame, int]:
    # 与既有站点宽表格式一致，但读取失败明确抛错，禁止静默跳过。
    wide = pd.read_excel(stationFile)
    if wide.shape[1] < 5:
        raise ValueError("站点表需要前四列元数据及至少一列时间观测")
    samples = wide.melt(id_vars=list(wide.columns[:4]), var_name="time", value_name="obs")
    samples = samples.rename(columns={
        wide.columns[0]: "sid", wide.columns[2]: "lon", wide.columns[3]: "lat",
    })
    inputCount = len(samples)
    samples["time"] = pd.to_datetime(samples.time, errors="coerce")
    for name in ("lon", "lat", "obs"):
        samples[name] = pd.to_numeric(samples[name], errors="coerce")
    valid = np.isfinite(samples[["lon", "lat", "obs"]]).all(axis=1)
    valid &= samples.time.notna() & samples.sid.notna() & (samples.obs >= 0)
    samples = samples.loc[valid, ["sid", "time", "lon", "lat", "obs"]].copy()
    if samples.duplicated(["sid", "time"]).any():
        raise ValueError("站点表含重复 sid/time，需先确认去重规则")
    if not samples.time.eq(samples.time.dt.floor("h")).all():
        raise ValueError("观测时间必须先统一到整点小时")
    for source in RAW_SOURCES:
        samples[source.name] = extractSource(
            sourceDirectory / source.file, source.variable, samples,
        )
    names = [source.name for source in RAW_SOURCES]
    values = samples[names].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
    samples = samples.loc[valid].sort_values(["time", "sid"]).reset_index(drop=True)
    if samples.empty:
        raise ValueError("四源与观测没有共同有效样本，请核对时间、空间和缺测情况")
    samples["hour"] = samples.time.dt.hour
    return samples, inputCount
