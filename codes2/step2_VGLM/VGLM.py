#!/usr/bin/env python
# coding: utf-8
"""
VGLM.py (MLP 版)

功能：
1. 强制使用 x/y 对齐，lon/lat 提取。
2. 批量训练与预测 (VGLM: MLP 端到端回归)。
3. [优化] 熔断机制：RMSE 恶化或无法评估时回滚到原始数据。
4. [优化] 特征工程：Aspect 转 sin/cos，预测结果强制非负。
5. [新增] 报告升级：输出相关系数 (Corr) 对比。
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import joblib
import traceback
from rasterio.enums import Resampling
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class Config:
    # ========== 路径配置 ==========
    BASE_DIR = r"D:\dachuang"
    # 预处理后的格点 NC 文件目录 (step1 输出)
    DIR_NC_INPUT = os.path.join(BASE_DIR, r"processed1\clipped_v2")

    # 地形特征文件 (DEM、坡度、坡向)
    DIR_DEM = os.path.join(BASE_DIR, r"DATA\DEM_related")
    PATH_DEM_TIF = os.path.join(DIR_DEM, "elevation_aligned.tif")
    PATH_SLOPE_TIF = os.path.join(DIR_DEM, "slope_aligned.tif")
    PATH_ASPECT_TIF = os.path.join(DIR_DEM, "aspect_aligned.tif")

    # 站点观测文件、模型保存目录、校正后输出目录
    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    DIR_MODELS = os.path.join(BASE_DIR, r"processed1\VGLM\models")
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc")

    # ========== 模型参数 ==========
    RAIN_THRESHOLD = 0.1              # 有雨/无雨判定阈值 (mm/h)
    TARGET_CRS = "EPSG:4490"          # 统一坐标系 (CGCS2000)
    MAX_WORKERS = max(1, os.cpu_count() - 2)

    # 数据源清单: 每种源的文件名和变量名
    DATA_SOURCES = {
        "radar": {"filename": "rr_forecast_1h_clipped.nc", "var": "rr_precip"},
        "dl": {"filename": "dl_forecast_clipped.nc", "var": "dl_precip"},
        "wg": {"filename": "wg_forecast_1h_clipped.nc", "var": "wg_precip"},
        "ec": {"filename": "ec_forecast_clipped.nc", "var": "ec_precip"},
        "caiyun_1h": {"filename": "caiyun_forecast_1h_clipped.nc", "var": "precip_1h"},
        "caiyun_2h": {"filename": "caiyun_forecast_2h_clipped.nc", "var": "precip_2h"},
    }


os.makedirs(Config.DIR_MODELS, exist_ok=True)
os.makedirs(Config.DIR_OUTPUT, exist_ok=True)


# ----------------- 工具函数 -----------------

def load_station_data(path):
    """读取站点观测 Excel，返回长格式 DataFrame (sid, time, lon, lat, obs)"""
    print(f"  [Data] 读取站点文件: {os.path.basename(path)}...", flush=True)
    try:
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        # 前4列是元数据，后续列为时间序列
        id_vars = df.columns[:4]
        time_cols = df.columns[4:]
        # 宽表转长表: 每个 (站点, 时间) 一行
        df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")
        rename_map = {df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}
        df_long.rename(columns=rename_map, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
        # 丢弃时间或观测值缺失的行
        return df_long.dropna(subset=["time", "obs"])
    except Exception as e:
        print(f"  [FAIL] 站点读取失败: {e}", flush=True)
        return None


def standardize_dims_xy(da):
    """统一维度名为 x/y (用于 reproject_match 对齐)"""
    rename_dict = {}
    if "lon" in da.dims: rename_dict["lon"] = "x"
    if "lat" in da.dims: rename_dict["lat"] = "y"
    if rename_dict: da = da.rename(rename_dict)
    try:
        da = da.rio.set_spatial_dims(x_dim="x", y_dim="y")
    except:
        pass
    return da


def standardize_dims_lonlat(da):
    """统一维度名为 lon/lat (用于站点值提取和精度评估)"""
    rename_dict = {}
    if "x" in da.dims: rename_dict["x"] = "lon"
    if "y" in da.dims: rename_dict["y"] = "lat"
    if rename_dict: da = da.rename(rename_dict)
    return da


def calculate_accuracy(ds_or_da, df_stn, var_name=None):
    """矢量化的站点精度评估: 返回 RMSE / Bias / Corr"""
    if isinstance(ds_or_da, xr.Dataset):
        if var_name is None: return None
        da = ds_or_da[var_name]
    else:
        da = ds_or_da

    da = standardize_dims_lonlat(da)
    # 筛选与模型时间重叠的站点记录
    t_min, t_max = da.time.min().values, da.time.max().values
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]

    if df_sub.empty: return None

    # 矢量索引: 一次性提取所有 (lon, lat, time) 对应的模型值
    tgt_lon = xr.DataArray(df_sub["lon"].values, dims="p")
    tgt_lat = xr.DataArray(df_sub["lat"].values, dims="p")
    tgt_time = xr.DataArray(df_sub["time"].values, dims="p")

    try:
        m = da.sel(lon=tgt_lon, lat=tgt_lat, time=tgt_time, method="nearest").values
    except:
        return None

    o = df_sub["obs"].values
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]

    if len(m) > 0:
        bias = np.mean(m - o)
        rmse = np.sqrt(np.mean((m - o) ** 2))
        corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 else 0
        return {"RMSE": rmse, "Bias": bias, "Corr": corr}
    else:
        return None


def prepare_topo_features(da_model):
    """
    统一读取并对齐地形数据
    返回: (flat_elev, flat_slope, flat_sin_asp, flat_cos_asp)
    """
    if not os.path.exists(Config.PATH_DEM_TIF): raise FileNotFoundError("缺少地形文件")

    # 读取 DEM、坡度、坡向 三波段地形数据
    da_dem = rioxarray.open_rasterio(Config.PATH_DEM_TIF, masked=True).squeeze()
    da_slope = rioxarray.open_rasterio(Config.PATH_SLOPE_TIF, masked=True).squeeze()
    da_asp = rioxarray.open_rasterio(Config.PATH_ASPECT_TIF, masked=True).squeeze()

    # 统一维度命名为 x/y (rioxarray 的 reproject_match 要求)
    da_model = standardize_dims_xy(da_model)
    da_dem = standardize_dims_xy(da_dem)
    da_slope = standardize_dims_xy(da_slope)
    da_asp = standardize_dims_xy(da_asp)

    # 将所有地形栅格重采样到与模型网格一致
    da_dem = da_dem.rio.reproject_match(da_model, resampling=Resampling.bilinear)
    da_slope = da_slope.rio.reproject_match(da_model, resampling=Resampling.bilinear)
    da_asp = da_asp.rio.reproject_match(da_model, resampling=Resampling.nearest)

    # 展平为一维数组 & 填补 NaN 为 0
    elev = np.nan_to_num(da_dem.values.ravel(), 0)
    slope = np.nan_to_num(da_slope.values.ravel(), 0)

    # 坡向是环状变量 (0-360°)，拆分为 sin/cos 避免 0/360 不连续
    asp_deg = np.nan_to_num(da_asp.values.ravel(), 0)
    asp_rad = np.deg2rad(asp_deg)
    sin_asp = np.sin(asp_rad)
    cos_asp = np.cos(asp_rad)

    return elev, slope, sin_asp, cos_asp


# ----------------- 训练部分 -----------------

def train_single_source(source_name, file_info, df_stn, _unused):
    """对单个数据源训练 MLP 校正模型: 输入 (P_model, 地形) → 输出 (校正后降水量)"""
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        if not os.path.exists(nc_path): return False, f"[{source_name}] 文件缺失"

        # 读取该源的格点预报场
        ds = xr.open_dataset(nc_path)
        da_model = ds[file_info["var"]]
        if da_model.rio.crs is None: da_model.rio.write_crs(Config.TARGET_CRS, inplace=True)

        # Step 1: 统一转 x/y → 与地形栅格对齐
        da_model = standardize_dims_xy(da_model)

        # Step 2: 读取并对齐地形特征
        da_dem = standardize_dims_xy(rioxarray.open_rasterio(Config.PATH_DEM_TIF).squeeze())
        da_slope = standardize_dims_xy(rioxarray.open_rasterio(Config.PATH_SLOPE_TIF).squeeze())
        da_asp = standardize_dims_xy(rioxarray.open_rasterio(Config.PATH_ASPECT_TIF).squeeze())

        try:
            da_dem = da_dem.rio.reproject_match(da_model, resampling=Resampling.bilinear)
            da_slope = da_slope.rio.reproject_match(da_model, resampling=Resampling.bilinear)
            da_asp = da_asp.rio.reproject_match(da_model, resampling=Resampling.nearest)
        except Exception as e:
            return False, f"[{source_name}] 网格对齐失败: {e}"

        # Step 3: 转回 lon/lat → 提取站点经纬度对应的值
        da_model = standardize_dims_lonlat(da_model)
        da_dem = standardize_dims_lonlat(da_dem)
        da_slope = standardize_dims_lonlat(da_slope)
        da_asp = standardize_dims_lonlat(da_asp)

        # Step 4: 匹配站点观测时间
        valid_times = da_model.time.values
        df_valid = df_stn[df_stn["time"].isin(valid_times)]
        if df_valid.empty: return False, f"[{source_name}] 时间无交集"

        # Step 5: 矢量化提取站点处的 (预报值, 地形值)
        lons = xr.DataArray(df_valid["lon"].values, dims="pt")
        lats = xr.DataArray(df_valid["lat"].values, dims="pt")
        times = xr.DataArray(df_valid["time"].values, dims="pt")

        try:
            val_model = da_model.sel(lon=lons, lat=lats, time=times, method="nearest").values
            val_elev = da_dem.sel(lon=lons, lat=lats, method="nearest").values
            val_slope = da_slope.sel(lon=lons, lat=lats, method="nearest").values
            val_asp = da_asp.sel(lon=lons, lat=lats, method="nearest").values
        except Exception as e:
            return False, f"[{source_name}] 索引提取失败: {e}"

        # Step 6: 组装训练数据 (5 维特征)
        asp_rad = np.deg2rad(val_asp)

        df_feat = pd.DataFrame({
            "obs": df_valid["obs"].values,
            "model_p": val_model,
            "elev": val_elev,
            "slope": val_slope,
            "asp_sin": np.sin(asp_rad),
            "asp_cos": np.cos(asp_rad)
        }).dropna()

        # 剔除无效的负预报值
        df_feat = df_feat[df_feat["model_p"] >= 0]

        if len(df_feat) < 50: return False, f"[{source_name}] 样本不足 ({len(df_feat)})"

        X = df_feat[["model_p", "elev", "slope", "asp_sin", "asp_cos"]].values
        y = df_feat["obs"].values

        # Step 7: MLP 训练
        # log1p 变换: 将偏态降水分布映射到近似正态，提升回归质量
        mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32), activation='relu',
                solver='adam', max_iter=500, early_stopping=True,
                random_state=42, verbose=False
            )
        )
        mlp.fit(X, np.log1p(y))

        # 保存模型供后续预测使用
        joblib.dump(mlp, os.path.join(Config.DIR_MODELS, f"{source_name}_mlp.joblib"))

        ds.close()
        return True, "Success"

    except Exception:
        return False, traceback.format_exc()


# ----------------- 4. 预测与熔断机制 -----------------

def predict_chunk(mlp, flat_p_chunk, elev, slope, asp_sin, asp_cos):
    mask_valid = np.isfinite(flat_p_chunk)
    flat_p_safe = np.nan_to_num(flat_p_chunk, 0)

    # 构造特征 [N, 5]
    X = np.column_stack((flat_p_safe, elev, slope, asp_sin, asp_cos))

    # MLP 预测 (log1p 逆变换)
    res = np.expm1(mlp.predict(X))
    res = np.clip(res, 0, None)

    # [物理保护] 强信号唤醒
    heavy = flat_p_safe > 10.0
    res[heavy] = np.maximum(res[heavy], flat_p_safe[heavy] * 0.4)

    res[~mask_valid] = np.nan
    return res


def predict_single_source(source_name, file_info, df_stn):
    """对单个源加载 MLP 模型、逐时次预测全场、熔断回滚"""
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        m_path = os.path.join(Config.DIR_MODELS, f"{source_name}_mlp.joblib")
        out_nc = os.path.join(Config.DIR_OUTPUT, f"{source_name}_vglm.nc")

        if not os.path.exists(m_path): return None

        mlp = joblib.load(m_path)

        ds = xr.open_dataset(nc_path)
        da_p = ds[file_info["var"]]
        if da_p.rio.crs is None: da_p.rio.write_crs(Config.TARGET_CRS, inplace=True)

        # Step 1: 计算原始预报的精度 (作为熔断基准)
        metrics_raw = calculate_accuracy(da_p, df_stn)

        # Step 2: 加载地形特征 (已对齐到模型网格)
        elev, slope, sin_asp, cos_asp = prepare_topo_features(da_p)

        # Step 3: 逐时次调用 MLP 进行格点校正
        vals = da_p.values
        T, H, W = vals.shape
        flat_vals = vals.reshape(T, -1)

        results_flat = []
        for t in tqdm(range(T), desc=f"    {source_name} 逐时次", leave=False):
            res = predict_chunk(mlp, flat_vals[t], elev, slope, sin_asp, cos_asp)
            results_flat.append(res)

        final_data = np.array(results_flat).reshape(T, H, W)

        da_vglm = da_p.copy(data=final_data)
        da_vglm = standardize_dims_lonlat(da_vglm)

        # Step 4: 评估 MLP 校正后的精度
        metrics_vglm = calculate_accuracy(da_vglm, df_stn)

        # Step 5: 【熔断机制】如果 MLP 校正后精度恶化，则回滚到原始场
        final_choice = "VGLM"
        da_final = da_vglm

        # Case A: 原始预报无法评估 (如站点无重叠) → 保守保留原始场
        if metrics_raw is None:
            final_choice = "Raw (NoEval)"
            da_final = da_p
            metrics_raw = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}
            metrics_vglm = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}

        # Case B: MLP 校正后 RMSE 比原始恶化 5% 以上 → 回滚
        elif metrics_vglm and metrics_vglm["RMSE"] > metrics_raw["RMSE"] * 1.05:
            final_choice = "Raw (Rollback)"
            da_final = da_p

        # 保存校正后的 NC 文件
        da_final = da_final.copy()
        da_final.name = f"{file_info['var']}_vglm"
        da_final.attrs["vglm_status"] = final_choice
        da_final.to_netcdf(out_nc)

        ds.close()

        return {
            "source": source_name,
            "choice": final_choice,
            "raw": metrics_raw,
            "vglm": metrics_vglm
        }

    except Exception as e:
        print(f"  [FAIL] [{source_name}] 预测失败: {e}", flush=True)
        return None


# ================= 主流程 =================

def main():
    """主流程: 并行训练 (阶段1) → 并行预测+熔断 (阶段2) → 精度报告"""
    if __name__ != '__main__': return
    print(f"[START] VGLM 校正启动 (进程池: {Config.MAX_WORKERS})...", flush=True)

    # 检查地形数据是否存在
    if not os.path.exists(Config.PATH_DEM_TIF):
        print("[FAIL] 缺少地形文件", flush=True);
        return

    # 加载站点观测数据
    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None: return

    # ========== 阶段 1: 并行训练 (每个数据源独立训练 MLP) ==========
    print("\n>>> 阶段 1: 并行模型训练...", flush=True)
    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(train_single_source, name, info, df_stn, None): name
            for name, info in Config.DATA_SOURCES.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="  训练", unit="src"):
            name = futures[future]
            success, msg = future.result()
            if success:
                tqdm.write(f"  [OK] {name} 训练完毕")
            else:
                tqdm.write(f"  [FAIL] {name} 失败. 原因:\n{msg}")

    # ========== 阶段 2: 并行预测 + 熔断评估 ==========
    print("\n>>> 阶段 2: 并行全场校正与评估...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(predict_single_source, name, info, df_stn): name
            for name, info in Config.DATA_SOURCES.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="  预测", unit="src"):
            res = future.result()
            if res: results.append(res)

    # ========== 阶段 3: 打印汇总精度报告 ==========
    print("\n" + "=" * 115)
    print(
        f"{'Source':<12} | {'Choice':<15} | {'RMSE(Raw)':<10} | {'RMSE(VGLM)':<10} | {'Corr(Raw)':<10} | {'Corr(VGLM)':<10} | {'Improvement':<12}")
    print("-" * 115)

    for item in results:
        src = item["source"]
        choice = item["choice"]
        r = item["raw"]
        v = item["vglm"]

        rmse_r = r['RMSE'] if r else np.nan
        rmse_v = v['RMSE'] if v else np.nan
        corr_r = r['Corr'] if r else np.nan
        corr_v = v['Corr'] if v else np.nan

        imp_str = "-"
        if r and v and r['RMSE'] > 0 and not np.isnan(r['RMSE']) and not np.isnan(v['RMSE']):
            imp = (r['RMSE'] - v['RMSE']) / r['RMSE'] * 100
            imp_str = f"{imp:+.1f}%"

        print(
            f"{src:<12} | {choice:<15} | {rmse_r:<10.4f} | {rmse_v:<10.4f} | {corr_r:<10.4f} | {corr_v:<10.4f} | {imp_str:<12}")

    print("-" * 115)
    print("\n[DONE] 全部处理结束。", flush=True)


if __name__ == "__main__":
    main()