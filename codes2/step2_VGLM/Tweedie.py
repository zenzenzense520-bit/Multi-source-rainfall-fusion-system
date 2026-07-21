#!/usr/bin/env python
# coding: utf-8
"""
VGLM.py (全局最终版: Tweedie算法 + 多地形因子 + 完整精度报告)

升级点：
1. [模型] 使用 TweedieRegressor (Power=1.5) 替代 Gamma，更适合降水数据（无需剔除0值）。
2. [特征] 自动加载 TPI/TRI/Roughness 等地形因子（如果存在），增强对复杂地形的刻画。
3. [策略] 保持全局训练模式 (Global)，避免分区过拟合。
4. [输出] 生成包含 RMSE 和 Corr 对比的详细精度报告。
"""

import os
from utils.shared_functions import get_base_dir
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import joblib
import traceback
from rasterio.enums import Resampling
# 引入 Tweedie 和 Ridge
from sklearn.linear_model import LogisticRegression, TweedieRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = get_base_dir()
    DIR_NC_INPUT = os.path.join(BASE_DIR, r"processed1\clipped_v2")

    DIR_DEM = os.path.join(BASE_DIR, r"DATA\DEM_related")
    # 基础地形因子
    PATH_DEM_TIF = os.path.join(DIR_DEM, "elevation_aligned.tif")
    PATH_SLOPE_TIF = os.path.join(DIR_DEM, "slope_aligned.tif")
    PATH_ASPECT_TIF = os.path.join(DIR_DEM, "aspect_aligned.tif")
    # 高级地形因子 (可选，脚本会自动检测)
    PATH_TPI_TIF = os.path.join(DIR_DEM, "tpi_aligned.tif")
    PATH_TRI_TIF = os.path.join(DIR_DEM, "tri_aligned.tif")
    PATH_ROUGH_TIF = os.path.join(DIR_DEM, "roughness_aligned.tif")

    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    DIR_MODELS = os.path.join(BASE_DIR, r"processed1\VGLM\models")
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc")

    RAIN_THRESHOLD = 0.1
    TARGET_CRS = "EPSG:4490"
    MAX_WORKERS = min(4, max(1, os.cpu_count() - 2))

    DATA_SOURCES = {
        "radar": {"filename": "rr_forecast_1h_clipped.nc", "var": "rr_precip"},
        "ruisi": {"filename": "ruisi_aligned_clipped.nc", "var": "ruisi_1h"},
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
    print(f"  [Data] 读取站点文件: {os.path.basename(path)}...", flush=True)
    try:
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        id_vars = df.columns[:4]
        time_cols = df.columns[4:]
        df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")
        rename_map = {df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}
        df_long.rename(columns=rename_map, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
        return df_long.dropna(subset=["time", "obs"])
    except Exception as e:
        print(f"  ❌ 站点读取失败: {e}", flush=True)
        return None


def standardize_dims_xy(da):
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
    rename_dict = {}
    if "x" in da.dims: rename_dict["x"] = "lon"
    if "y" in da.dims: rename_dict["y"] = "lat"
    if rename_dict: da = da.rename(rename_dict)
    return da


def calculate_accuracy(ds_or_da, df_stn, var_name=None):
    if isinstance(ds_or_da, xr.Dataset):
        if var_name is None: return None
        da = ds_or_da[var_name]
    else:
        da = ds_or_da

    da = standardize_dims_lonlat(da)
    t_min, t_max = da.time.min().values, da.time.max().values
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]
    if df_sub.empty: return None

    lons = xr.DataArray(df_sub["lon"].values, dims="pt")
    lats = xr.DataArray(df_sub["lat"].values, dims="pt")
    times = xr.DataArray(df_sub["time"].values, dims="pt")

    try:
        m = da.sel(lon=lons, lat=lats, time=times, method="nearest").values
    except:
        return None

    o = df_sub["obs"].values
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]

    if len(m) > 0:
        bias = np.mean(m - o)
        rmse = np.sqrt(np.mean((m - o) ** 2))
        corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 and np.std(m) > 0 and np.std(o) > 0 else 0
        return {"RMSE": rmse, "Bias": bias, "Corr": corr}
    return None


def prepare_topo_features(da_model):
    """
    智能读取所有可用的地形特征
    返回: List of flattened arrays [elev, slope, sin_asp, cos_asp, tpi, tri...]
    """
    # 必需文件
    paths = [Config.PATH_DEM_TIF, Config.PATH_SLOPE_TIF, Config.PATH_ASPECT_TIF]
    # 可选文件 (如果存在就加进去)
    optional_paths = [Config.PATH_TPI_TIF, Config.PATH_TRI_TIF, Config.PATH_ROUGH_TIF]

    valid_paths = []
    # 检查必需文件
    for p in paths:
        if not os.path.exists(p): raise FileNotFoundError(f"Missing required topo: {p}")
        valid_paths.append(p)
    # 检查可选文件
    for p in optional_paths:
        if os.path.exists(p): valid_paths.append(p)

    da_model = standardize_dims_xy(da_model)
    feature_arrays = []

    for p in valid_paths:
        d = rioxarray.open_rasterio(p, masked=True).squeeze()
        d = standardize_dims_xy(d)
        d = d.rio.reproject_match(da_model, resampling=Resampling.bilinear)
        # 填补 NaN 为 0 (重要，否则模型报错)
        val = np.nan_to_num(d.values.ravel(), 0)
        feature_arrays.append(val)

    # 处理 Aspect (第3个是 Aspect)
    # 这里的 feature_arrays[2] 是 Aspect 角度
    aspect = feature_arrays[2]
    asp_rad = np.deg2rad(aspect)
    sin_asp = np.sin(asp_rad)
    cos_asp = np.cos(asp_rad)

    # 重新组装特征列表
    # 基础: Elev, Slope, SinAsp, CosAsp
    final_features = [feature_arrays[0], feature_arrays[1], sin_asp, cos_asp]

    # 附加: TPI, TRI, Roughness (如果有)
    # feature_arrays[3:] 是附加特征
    if len(feature_arrays) > 3:
        final_features.extend(feature_arrays[3:])

    return final_features


# ----------------- 训练部分 -----------------

def train_single_source(source_name, file_info, df_stn, _unused):
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        if not os.path.exists(nc_path): return False, f"[{source_name}] 文件缺失"

        ds = xr.open_dataset(nc_path)
        da_model = ds[file_info["var"]]
        if da_model.rio.crs is None: da_model.rio.write_crs(Config.TARGET_CRS, inplace=True)

        # 准备所有地形特征
        da_model_xy = standardize_dims_xy(da_model)
        topo_feats_list = prepare_topo_features(da_model_xy)  # List of flat arrays

        # 转回 lon/lat 提取站点
        da_model_ll = standardize_dims_lonlat(da_model)
        valid_times = da_model.time.values
        df_valid = df_stn[df_stn["time"].isin(valid_times)].dropna()

        if len(df_valid) < 50: return False, f"[{source_name}] 样本不足"

        # 提取模型值 P
        lons = xr.DataArray(df_valid["lon"].values, dims="pt")
        lats = xr.DataArray(df_valid["lat"].values, dims="pt")
        times = xr.DataArray(df_valid["time"].values, dims="pt")

        try:
            val_p = da_model_ll.sel(lon=lons, lat=lats, time=times, method="nearest").values
        except Exception as e:
            return False, f"[{source_name}] 索引失败: {e}"

        # 提取地形值 (利用 KDTree)
        grid_lon = da_model_ll.lon.values
        grid_lat = da_model_ll.lat.values
        X, Y = np.meshgrid(grid_lon, grid_lat)
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([X.ravel(), Y.ravel()]))

        stn_pts = np.column_stack([df_valid["lon"], df_valid["lat"]])
        _, indices = tree.query(stn_pts, k=1)

        # 组装 X_train
        # Col 0: P_model
        # Col 1..N: Topo Features
        cols = [val_p]
        for feat in topo_feats_list:
            cols.append(feat[indices])

        X_train = np.column_stack(cols)
        y_train = df_valid["obs"].values

        # 清洗无效值
        mask_valid = (X_train[:, 0] >= 0)
        X_train = X_train[mask_valid]
        y_train = y_train[mask_valid]

        # --- 模型训练 ---
        # 1. 发生率 (Logistic) - 保持不变，非常稳健
        y_bin = (y_train >= Config.RAIN_THRESHOLD).astype(int)
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', solver='lbfgs'))
        clf.fit(X_train, y_bin)

        # 2. 强度 (Tweedie) - 核心升级
        # Tweedie (Power=1.5) 自动适应 0 值和正偏态
        mask_rain = (y_train >= Config.RAIN_THRESHOLD)
        if mask_rain.sum() < 10: return False, f"[{source_name}] 有雨样本太少"

        try:
            # Alpha=0.1 轻微正则化
            reg = make_pipeline(StandardScaler(), TweedieRegressor(power=1.5, alpha=0.1, link='log', max_iter=500))
            # Tweedie 可以用全样本训练，但为了聚焦降水特征，这里仍用有雨样本
            # 或者混合：用全样本但给 0 值低权重。为了简单，沿用有雨样本策略。
            reg.fit(X_train[mask_rain], y_train[mask_rain])
        except Exception as e:
            # 兜底：Ridge
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            reg.fit(X_train[mask_rain], y_train[mask_rain])

        # 保存模型
        joblib.dump(clf, os.path.join(Config.DIR_MODELS, f"{source_name}_occ.joblib"))
        joblib.dump(reg, os.path.join(Config.DIR_MODELS, f"{source_name}_int.joblib"))

        ds.close()
        return True, "Success"

    except Exception:
        return False, traceback.format_exc()


# ----------------- 预测部分 -----------------

def predict_chunk(clf, reg, flat_p_chunk, topo_feats_list):
    mask_valid = np.isfinite(flat_p_chunk)
    flat_p_safe = np.nan_to_num(flat_p_chunk, 0)

    # 构造特征矩阵 X
    # [P_model, Topo1, Topo2, ...]
    X = np.column_stack([flat_p_safe] + topo_feats_list)

    # 1. 预测概率
    prob = clf.predict_proba(X)[:, 1]

    # [物理保护] 唤醒概率
    strong_signal = flat_p_safe > 2.0
    prob[strong_signal] = np.maximum(prob[strong_signal], 0.6)

    # 2. 预测强度
    amt = reg.predict(X)
    amt = np.clip(amt, 0, None)

    res = prob * amt

    # [物理保护] 强度兜底 (Max of VGLM or 40% Raw)
    heavy_rain = flat_p_safe > 10.0
    res[heavy_rain] = np.maximum(res[heavy_rain], flat_p_safe[heavy_rain] * 0.4)

    res[~mask_valid] = np.nan
    return res


def predict_single_source(source_name, file_info, df_stn):
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        m_occ = os.path.join(Config.DIR_MODELS, f"{source_name}_occ.joblib")
        m_int = os.path.join(Config.DIR_MODELS, f"{source_name}_int.joblib")
        out_nc = os.path.join(Config.DIR_OUTPUT, f"{source_name}_vglm.nc")

        if not (os.path.exists(m_occ) and os.path.exists(m_int)): return None

        clf = joblib.load(m_occ)
        reg = joblib.load(m_int)

        ds = xr.open_dataset(nc_path)
        da_p = ds[file_info["var"]]
        if da_p.rio.crs is None: da_p.rio.write_crs(Config.TARGET_CRS, inplace=True)

        # 1. 评估原始精度
        metrics_raw = calculate_accuracy(da_p, df_stn)
        if metrics_raw is None:
            metrics_raw = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}

        # 2. 准备地形
        da_p_xy = standardize_dims_xy(da_p)
        topo_feats_list = prepare_topo_features(da_p_xy)

        # 3. 逐时次预测
        vals = da_p_xy.values
        T, H, W = vals.shape
        flat_vals = vals.reshape(T, -1)

        results_flat = []
        for t in tqdm(range(T), desc=f"    {source_name} 逐时次", leave=False):
            res = predict_chunk(clf, reg, flat_vals[t], topo_feats_list)
            results_flat.append(res)

        final_data = np.array(results_flat).reshape(T, H, W)

        da_vglm = da_p.copy(data=final_data)
        da_vglm = standardize_dims_lonlat(da_vglm)

        # 4. 评估新精度
        metrics_new = calculate_accuracy(da_vglm, df_stn)
        if metrics_new is None:
            metrics_new = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}

        # 5. 熔断机制 (基于 RMSE)
        final_choice = "VGLM_Tweedie"
        da_final = da_vglm

        # 如果新 RMSE 比旧的差 5% 以上，且旧的是有效值
        if not np.isnan(metrics_raw["RMSE"]) and not np.isnan(metrics_new["RMSE"]):
            if metrics_new["RMSE"] > metrics_raw["RMSE"] * 1.05:
                final_choice = "Raw (Rollback)"
                da_final = da_p

        # 保存
        da_final = da_final.copy()
        da_final.name = f"{file_info['var']}_vglm"
        da_final.attrs["vglm_status"] = final_choice
        da_final.to_netcdf(out_nc)

        ds.close()

        return {
            "source": source_name,
            "choice": final_choice,
            "raw": metrics_raw,
            "new": metrics_new
        }

    except Exception as e:
        print(f"  ❌ [{source_name}] 预测失败: {e}", flush=True)
        return None


# ================= 主流程 =================

def main():
    if __name__ != '__main__': return
    print(f"🚀 启动 VGLM 升级版 (Tweedie + Multi-Topo)...")

    if not os.path.exists(Config.PATH_DEM_TIF):
        print("❌ 缺少基础地形文件", flush=True);
        return

    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None: return

    # 并行训练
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
                tqdm.write(f"  [OK] {name}")
            else:
                tqdm.write(f"  ❌ [Fail] {name}: {msg}")

    # 并行预测 + 评估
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

    # 打印汇总
    print("\n" + "=" * 115)
    print(
        f"{'Source':<12} | {'Choice':<15} | {'RMSE(Raw)':<10} | {'RMSE(VGLM)':<10} | {'Corr(Raw)':<10} | {'Corr(VGLM)':<10} | {'Improvement':<12}")
    print("-" * 115)

    for item in results:
        src = item["source"]
        choice = item["choice"]
        r = item["raw"]
        n = item["new"]

        rmse_r = r['RMSE'];
        rmse_n = n['RMSE']
        corr_r = r['Corr'];
        corr_n = n['Corr']

        imp_str = "-"
        if not np.isnan(rmse_r) and not np.isnan(rmse_n) and rmse_r > 0:
            imp = (rmse_r - rmse_n) / rmse_r * 100
            imp_str = f"{imp:+.1f}%"

        print(
            f"{src:<12} | {choice:<15} | {rmse_r:<10.4f} | {rmse_n:<10.4f} | {corr_r:<10.4f} | {corr_n:<10.4f} | {imp_str:<12}")

    print("-" * 115)
    print("\n🎉 VGLM 处理结束。", flush=True)


if __name__ == "__main__":
    main()