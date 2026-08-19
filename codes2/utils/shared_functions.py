"""
shared_functions.py - 公共函数模块

集中管理所有步骤中重复使用的函数，消除各脚本间的重复代码。
包含：
- load_station_data: 加载站点数据（宽表转长表）
- standardize_dims: 标准化维度名称（x/y <-> lon/lat）
- calculate_accuracy: 计算精度指标（RMSE/Bias/Corr）
- get_common_times: 获取多数据集的公共时间
- match_station_to_grid: 站点数据匹配到网格
- Config: 统一配置基类
"""

import os
import logging
import numpy as np
import pandas as pd
import xarray as xr
import warnings

from utils.memory import resolve_max_workers

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def rolling_sum_exclusive(data: np.ndarray, window: int) -> np.ndarray:
    """
    沿时间轴 (axis=0) 计算独占滚动和：每个时间步 i，
    输出 = sum(data[max(0,i-window) : i])（不含当前时次 i）。
    """
    if window <= 0 or len(data) == 0:
        return np.zeros_like(data)
    safe = np.nan_to_num(data, 0)
    cum = np.cumsum(safe, axis=0)
    result = np.zeros_like(safe)
    n = len(data)
    if n <= 1:
        return result
    if window >= n:
        result[1:] = cum[:-1]
    else:
        result[1:window + 1] = cum[:window]
        result[window + 1:] = cum[window:-1] - cum[:-window - 1]
    return result


def get_base_dir() -> str:
    """返回项目根目录，优先读环境变量 DACHUANG_ROOT，无则根据脚本位置自动定位。"""
    env_val = os.environ.get("DACHUANG_ROOT")
    if env_val:
        return env_val
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Config:
    """统一配置基类（各步骤的 Config 可继承此类）"""
    BASE_DIR = get_base_dir()
    STATION_PATH = os.path.join(BASE_DIR, r"DATA\station_merged.xlsx")
    STATION_PATH_257 = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    PATH_SHP = os.path.join(BASE_DIR, r"DATA\shp\beijing_cgcs2000.shp")
    TARGET_CRS = "EPSG:4490"
    # 引用 memory 模块统一计算，禁止在此重复 os.cpu_count()-2
    MAX_WORKERS = resolve_max_workers()
    RAIN_THRESHOLD = 0.1


def load_station_data(path: str, print_info: bool = True) -> pd.DataFrame | None:
    """
    读取站点观测 Excel，返回长格式 DataFrame。

    输入 Excel 格式：前4列为元数据（sid, name, lon, lat），
    后续列为逐小时降水时间序列。

    Args:
        path: 站点 Excel 文件路径
        print_info: 是否打印加载信息

    Returns:
        DataFrame: 包含 sid, lon, lat, time, obs 列的长格式数据
    """
    try:
        if print_info:
            logger.info("读取站点: %s", os.path.basename(path))

        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]

        id_vars = df.columns[:4]
        time_cols = df.columns[4:]

        df_long = df.melt(
            id_vars=id_vars,
            value_vars=time_cols,
            var_name="time_str",
            value_name="obs"
        )

        rename_map = {
            df.columns[0]: "sid",
            df.columns[2]: "lon",
            df.columns[3]: "lat"
        }
        df_long.rename(columns=rename_map, inplace=True)

        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")

        result = df_long.dropna(subset=["time", "obs"])

        if print_info:
            logger.info("有效记录: %d", len(result))

        return result

    except Exception as e:
        if print_info:
            logger.error("站点读取失败: %s", e)
        return None


def standardize_dims(
    da: xr.DataArray | xr.Dataset,
    to_lonlat: bool = True
) -> xr.DataArray | xr.Dataset:
    """
    标准化维度名称（x/y <-> lon/lat）。

    Args:
        da: xarray DataArray 或 Dataset
        to_lonlat: True 则转 lon/lat；False 则转 x/y

    Returns:
        标准化后的数据
    """
    rename_dict = {}

    if to_lonlat:
        if "x" in da.dims:
            rename_dict["x"] = "lon"
        if "y" in da.dims:
            rename_dict["y"] = "lat"
    else:
        if "lon" in da.dims:
            rename_dict["lon"] = "x"
        if "lat" in da.dims:
            rename_dict["lat"] = "y"

    if rename_dict:
        da = da.rename(rename_dict)

    # 转 x/y 时额外设置 spatial_dims，确保 rioxarray 能正确识别
    if not to_lonlat:
        try:
            da = da.rio.set_spatial_dims(x_dim="x", y_dim="y")
        except Exception:
            pass

    return da


def calculate_accuracy(
    ds_or_da: xr.Dataset | xr.DataArray,
    df_stn: pd.DataFrame,
    var_name: str | None = None,
    print_result: bool = True
) -> dict | None:
    """
    计算精度指标（RMSE, Bias, Corr）。

    将站点观测值与网格预报值在（lon, lat, time）维度上匹配后计算。

    Args:
        ds_or_da: xarray Dataset 或 DataArray（需含 time, lon, lat 维度）
        df_stn: 站点数据 DataFrame（需含 lon, lat, time, obs 列）
        var_name: 当输入为 Dataset 时需要指定变量名
        print_result: 是否打印结果

    Returns:
        dict: {"RMSE": float, "Bias": float, "Corr": float} 或 None
    """
    if isinstance(ds_or_da, xr.Dataset):
        if var_name is None:
            return None
        da = ds_or_da[var_name]
    else:
        da = ds_or_da

    da = standardize_dims(da, to_lonlat=True)

    t_min, t_max = da.time.min().values, da.time.max().values
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]

    if df_sub.empty:
        return None

    lons = xr.DataArray(df_sub["lon"].values, dims="pt")
    lats = xr.DataArray(df_sub["lat"].values, dims="pt")
    times = xr.DataArray(df_sub["time"].values, dims="pt")

    try:
        m = da.sel(lon=lons, lat=lats, time=times, method="nearest").values
    except Exception:
        return None

    o = df_sub["obs"].values
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]

    if len(m) == 0:
        return None

    bias = np.mean(m - o)
    rmse = np.sqrt(np.mean((m - o) ** 2))

    if len(m) > 1 and np.std(m) > 1e-9 and np.std(o) > 1e-9:
        corr = np.corrcoef(m, o)[0, 1]
    else:
        corr = 0.0

    result = {"RMSE": rmse, "Bias": bias, "Corr": corr}

    if print_result:
        logger.info("Bias=%.4f, RMSE=%.4f, Corr=%.4f", bias, rmse, corr)
    return result


def get_common_times(*datasets: xr.Dataset | xr.DataArray) -> np.ndarray:
    """
    获取多个数据集的公共时间。

    Args:
        *datasets: 多个 xarray Dataset 或 DataArray

    Returns:
        array: 公共时间数组
    """
    common = None
    for ds in datasets:
        if common is None:
            common = ds.time.values
        else:
            common = np.intersect1d(common, ds.time.values)
    return common


def match_station_to_grid(
    df_stn: pd.DataFrame,
    da: xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """
    将站点数据匹配到网格数据。

    对每个站点记录，在网格上找到最近的（lon, lat, time）格点，
    提取模型预报值。

    Args:
        df_stn: 站点数据 DataFrame（需含 lon, lat, time, obs 列）
        da: 网格 DataArray（需含 time, lon, lat 维度）

    Returns:
        tuple: (model_values, obs_values) 两个一维数组
    """
    da = standardize_dims(da, to_lonlat=True)

    valid_times = da.time.values
    df_valid = df_stn[df_stn["time"].isin(valid_times)]

    if df_valid.empty:
        return np.array([]), np.array([])

    lons = xr.DataArray(df_valid["lon"].values, dims="pt")
    lats = xr.DataArray(df_valid["lat"].values, dims="pt")
    times = xr.DataArray(df_valid["time"].values, dims="pt")

    try:
        model_vals = da.sel(lon=lons, lat=lats, time=times, method="nearest").values
        obs_vals = df_valid["obs"].values
        return model_vals, obs_vals
    except Exception as e:
        logger.warning("匹配失败: %s", e)
        return np.array([]), np.array([])
