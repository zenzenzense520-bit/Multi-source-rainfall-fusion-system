#!/usr/bin/env python
# coding: utf-8
"""
VGLM.py (MLP 版)

功能：
1. 强制使用 x/y 对齐，lon/lat 提取。
2. 批量训练与预测 (VGLM: MLP 端到端回归)。
3. [优化] 熔断机制：RMSE 恶化或无法评估时回滚到原始数据。
4. [优化] 特征工程：Aspect 转 sin/cos，预测结果强制非负。
5. [新增] 检查点续训 — 已完成的源自动跳过，中断后可续跑。
6. [新增] 熔断日志 — 每次运行记录 Raw vs VGLM 精度至 CSV。
7. [新增] 正偏告警 — 最终预测正偏超过阈值时打印警告。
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

from utils.shared_functions import load_station_data, standardize_dims, calculate_accuracy
from utils.shared_functions import get_base_dir
from utils.memory import resolve_max_workers

warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = get_base_dir()
    DIR_NC_INPUT = os.path.join(BASE_DIR, r"processed1\clipped_v2")
    DIR_DEM = os.path.join(BASE_DIR, r"DATA\DEM_related")
    PATH_DEM_TIF = os.path.join(DIR_DEM, "elevation_aligned.tif")
    PATH_SLOPE_TIF = os.path.join(DIR_DEM, "slope_aligned.tif")
    PATH_ASPECT_TIF = os.path.join(DIR_DEM, "aspect_aligned.tif")
    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    DIR_MODELS = os.path.join(BASE_DIR, r"processed1\VGLM\models")
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc")
    DIR_CHECKPOINTS = os.path.join(BASE_DIR, r"processed1\checkpoints")
    LOG_CSV = os.path.join(BASE_DIR, r"processed1\VGLM\fuse_log.csv")
    RAIN_THRESHOLD = 0.1
    TARGET_CRS = "EPSG:4490"
    MAX_WORKERS = resolve_max_workers()  # 统一并发配置
    BIAS_WARN_THRESHOLD = 0.1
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
os.makedirs(Config.DIR_CHECKPOINTS, exist_ok=True)


# ----------------- 工具函数 -----------------
# load_station_data, standardize_dims, calculate_accuracy 由 utils/shared_functions.py 导入


def has_model(source_name):
    return os.path.exists(os.path.join(Config.DIR_MODELS, f"{source_name}_mlp.joblib"))


def has_output(source_name):
    return os.path.exists(os.path.join(Config.DIR_OUTPUT, f"{source_name}_vglm.nc"))


def append_log(record):
    df = pd.DataFrame([record])
    header = not os.path.exists(Config.LOG_CSV)
    df.to_csv(Config.LOG_CSV, mode="a", header=header, index=False)


def prepare_topo_features(da_model):
    if not os.path.exists(Config.PATH_DEM_TIF):
        raise FileNotFoundError("缺少地形文件")

    da_dem = rioxarray.open_rasterio(Config.PATH_DEM_TIF, masked=True).squeeze()
    da_slope = rioxarray.open_rasterio(Config.PATH_SLOPE_TIF, masked=True).squeeze()
    da_asp = rioxarray.open_rasterio(Config.PATH_ASPECT_TIF, masked=True).squeeze()

    da_model = standardize_dims(da_model, to_lonlat=False)
    da_dem = standardize_dims(da_dem, to_lonlat=False)
    da_slope = standardize_dims(da_slope, to_lonlat=False)
    da_asp = standardize_dims(da_asp, to_lonlat=False)

    da_dem = da_dem.rio.reproject_match(da_model, resampling=Resampling.bilinear)
    da_slope = da_slope.rio.reproject_match(da_model, resampling=Resampling.bilinear)
    da_asp = da_asp.rio.reproject_match(da_model, resampling=Resampling.nearest)

    elev = np.nan_to_num(da_dem.values.ravel(), 0)
    slope = np.nan_to_num(da_slope.values.ravel(), 0)
    asp_deg = np.nan_to_num(da_asp.values.ravel(), 0)
    asp_rad = np.deg2rad(asp_deg)
    sin_asp = np.sin(asp_rad)
    cos_asp = np.cos(asp_rad)
    return elev, slope, sin_asp, cos_asp


# ----------------- 训练 -----------------

def train_single_source(source_name, file_info, df_stn, _unused):
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        if not os.path.exists(nc_path):
            return False, f"[{source_name}] 文件缺失"

        ds = xr.open_dataset(nc_path)
        da_model = ds[file_info["var"]]
        if da_model.rio.crs is None:
            da_model.rio.write_crs(Config.TARGET_CRS, inplace=True)

        da_model = standardize_dims(da_model, to_lonlat=False)
        da_dem = standardize_dims(rioxarray.open_rasterio(Config.PATH_DEM_TIF).squeeze(), to_lonlat=False)
        da_slope = standardize_dims(rioxarray.open_rasterio(Config.PATH_SLOPE_TIF).squeeze(), to_lonlat=False)
        da_asp = standardize_dims(rioxarray.open_rasterio(Config.PATH_ASPECT_TIF).squeeze(), to_lonlat=False)

        try:
            da_dem = da_dem.rio.reproject_match(da_model, resampling=Resampling.bilinear)
            da_slope = da_slope.rio.reproject_match(da_model, resampling=Resampling.bilinear)
            da_asp = da_asp.rio.reproject_match(da_model, resampling=Resampling.nearest)
        except Exception as e:
            return False, f"[{source_name}] 网格对齐失败: {e}"

        da_model = standardize_dims(da_model, to_lonlat=True)
        da_dem = standardize_dims(da_dem, to_lonlat=True)
        da_slope = standardize_dims(da_slope, to_lonlat=True)
        da_asp = standardize_dims(da_asp, to_lonlat=True)

        valid_times = da_model.time.values
        df_valid = df_stn[df_stn["time"].isin(valid_times)]
        if df_valid.empty:
            return False, f"[{source_name}] 时间无交集"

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

        asp_rad = np.deg2rad(val_asp)
        df_feat = pd.DataFrame({
            "obs": df_valid["obs"].values,
            "model_p": val_model,
            "elev": val_elev,
            "slope": val_slope,
            "asp_sin": np.sin(asp_rad),
            "asp_cos": np.cos(asp_rad),
        }).dropna()
        df_feat = df_feat[df_feat["model_p"] >= 0]

        if len(df_feat) < 50:
            return False, f"[{source_name}] 样本不足 ({len(df_feat)})"

        X = df_feat[["model_p", "elev", "slope", "asp_sin", "asp_cos"]].values
        y = df_feat["obs"].values

        mlp = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32), activation="relu",
                solver="adam", max_iter=500, early_stopping=True,
                random_state=42, verbose=False,
            ),
        )
        mlp.fit(X, np.log1p(y))
        joblib.dump(mlp, os.path.join(Config.DIR_MODELS, f"{source_name}_mlp.joblib"))

        ds.close()
        return True, "Success"
    except Exception:
        return False, traceback.format_exc()


# ----------------- 预测与熔断 -----------------

def predict_chunk(mlp, flat_p_chunk, elev, slope, asp_sin, asp_cos):
    mask_valid = np.isfinite(flat_p_chunk)
    flat_p_safe = np.nan_to_num(flat_p_chunk, 0)
    X = np.column_stack((flat_p_safe, elev, slope, asp_sin, asp_cos))
    res = np.expm1(mlp.predict(X))
    res = np.clip(res, 0, None)
    heavy = flat_p_safe > 10.0
    res[heavy] = np.maximum(res[heavy], flat_p_safe[heavy] * 0.4)
    res[~mask_valid] = np.nan
    return res


def predict_single_source(source_name, file_info, df_stn):
    try:
        nc_path = os.path.join(Config.DIR_NC_INPUT, file_info["filename"])
        m_path = os.path.join(Config.DIR_MODELS, f"{source_name}_mlp.joblib")
        out_nc = os.path.join(Config.DIR_OUTPUT, f"{source_name}_vglm.nc")
        if not os.path.exists(m_path):
            return None

        mlp = joblib.load(m_path)
        ds = xr.open_dataset(nc_path)
        da_p = ds[file_info["var"]]
        if da_p.rio.crs is None:
            da_p.rio.write_crs(Config.TARGET_CRS, inplace=True)

        metrics_raw = calculate_accuracy(da_p, df_stn)
        elev, slope, sin_asp, cos_asp = prepare_topo_features(da_p)

        vals = da_p.values
        T, H, W = vals.shape
        flat_vals = vals.reshape(T, -1)
        results_flat = []
        for t in tqdm(range(T), desc=f"    {source_name} 逐时次", leave=False):
            results_flat.append(predict_chunk(mlp, flat_vals[t], elev, slope, sin_asp, cos_asp))

        final_data = np.array(results_flat).reshape(T, H, W)
        da_vglm = da_p.copy(data=final_data)
        da_vglm = standardize_dims(da_vglm, to_lonlat=True)
        metrics_vglm = calculate_accuracy(da_vglm, df_stn)

        final_choice = "VGLM"
        final_bias = 0.0
        da_final = da_vglm
        if metrics_raw is None:
            final_choice = "Raw (NoEval)"
            da_final = da_p
            metrics_raw = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}
            metrics_vglm = {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}
        elif metrics_vglm and metrics_vglm["RMSE"] > metrics_raw["RMSE"] * 1.05:
            final_choice = "Raw (Rollback)"
            da_final = da_p
            final_bias = metrics_vglm["Bias"]

        # 正偏告警
        if final_choice == "VGLM" and metrics_vglm and abs(metrics_vglm["Bias"]) > Config.BIAS_WARN_THRESHOLD:
            bias_dir = "正偏" if metrics_vglm["Bias"] > 0 else "负偏"
            print(f"    [!] {source_name} {bias_dir} {abs(metrics_vglm['Bias']):.3f} mm/h "
                  f"(阈值 {Config.BIAS_WARN_THRESHOLD})", flush=True)

        # 熔断日志
        record = {
            "source": source_name, "choice": final_choice,
            "raw_rmse": metrics_raw["RMSE"], "raw_bias": metrics_raw["Bias"], "raw_corr": metrics_raw["Corr"],
            "vglm_rmse": metrics_vglm["RMSE"], "vglm_bias": metrics_vglm["Bias"], "vglm_corr": metrics_vglm["Corr"],
        }
        append_log(record)

        da_final = da_final.copy()
        da_final.name = f"{file_info['var']}_vglm"
        da_final.attrs["vglm_status"] = final_choice
        da_final.to_netcdf(out_nc)
        ds.close()

        return {"source": source_name, "choice": final_choice, "raw": metrics_raw, "vglm": metrics_vglm}
    except Exception as e:
        print(f"  [FAIL] [{source_name}] 预测失败: {e}", flush=True)
        return None


# ================= 主流程 =================

def main():
    if __name__ != "__main__":
        return
    print(f"[START] VGLM 校正启动 (进程池: {Config.MAX_WORKERS})...", flush=True)
    if not os.path.exists(Config.PATH_DEM_TIF):
        print("[FAIL] 缺少地形文件", flush=True)
        return

    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None:
        return

    # ---------- 阶段 1: 训练（检查点感知） ----------
    to_train = {name: info for name, info in Config.DATA_SOURCES.items() if not has_model(name)}
    skipped = [name for name in Config.DATA_SOURCES if has_model(name)]
    if skipped:
        print(f"  检查点跳过已训练: {skipped}")

    if to_train:
        print(f"\n>>> 阶段 1: 训练 {len(to_train)} 个源...", flush=True)
        with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
            futures = {executor.submit(train_single_source, name, info, df_stn, None): name for name, info in to_train.items()}
            for future in tqdm(as_completed(futures), total=len(futures), desc="  训练", unit="src"):
                name = futures[future]
                success, msg = future.result()
                if success:
                    tqdm.write(f"  [OK] {name} 训练完毕")
                else:
                    tqdm.write(f"  [FAIL] {name} 失败. 原因:\n{msg}")
    else:
        print("\n>>> 阶段 1: 全部已训练，跳过。")

    # ---------- 阶段 2: 预测 + 熔断（检查点感知） ----------
    to_predict = {name: info for name, info in Config.DATA_SOURCES.items() if not has_output(name) and has_model(name)}
    skipped_p = [name for name in Config.DATA_SOURCES if has_output(name)]
    if skipped_p:
        print(f"  检查点跳过已预测: {skipped_p}")

    if to_predict:
        print(f"\n>>> 阶段 2: 预测 {len(to_predict)} 个源...", flush=True)
        results = []
        with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
            futures = {executor.submit(predict_single_source, name, info, df_stn): name for name, info in to_predict.items()}
            for future in tqdm(as_completed(futures), total=len(futures), desc="  预测", unit="src"):
                res = future.result()
                if res:
                    results.append(res)
    else:
        results = []
        print("\n>>> 阶段 2: 全部已预测，跳过。")

    # ---------- 阶段 3: 汇总 ----------
    if results:
        print("\n" + "=" * 115)
        print(f"{'Source':<12} | {'Choice':<15} | {'RMSE(Raw)':<10} | {'RMSE(VGLM)':<10} | {'Corr(Raw)':<10} | {'Corr(VGLM)':<10} | {'Improvement':<12}")
        print("-" * 115)
        for item in results:
            src = item["source"]
            choice = item["choice"]
            r = item["raw"]
            v = item["vglm"]
            rmse_r = r["RMSE"] if r else np.nan
            rmse_v = v["RMSE"] if v else np.nan
            corr_r = r["Corr"] if r else np.nan
            corr_v = v["Corr"] if v else np.nan
            imp_str = "-"
            if r and v and r["RMSE"] > 0 and not np.isnan(r["RMSE"]) and not np.isnan(v["RMSE"]):
                imp = (r["RMSE"] - v["RMSE"]) / r["RMSE"] * 100
                imp_str = f"{imp:+.1f}%"
            print(f"{src:<12} | {choice:<15} | {rmse_r:<10.4f} | {rmse_v:<10.4f} | {corr_r:<10.4f} | {corr_v:<10.4f} | {imp_str:<12}")
        print("-" * 115)
    else:
        print("\n  无需新增结果。")
    print(f"  熔断日志: {Config.LOG_CSV}")
    print("\n[DONE] 全部处理结束。", flush=True)


if __name__ == "__main__":
    main()
