#!/usr/bin/env python
# coding: utf-8
"""
PDF.py (Turbo 加速 + 精度评估版)

功能：
1. 读取 VGLM 校正后的 NC 文件。
2. 并行计算每个源的 QM (Quantile Mapping) 参数。
3. 并行应用校正到全场数据。
4. 输出校正前后的精度对比报告。
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import joblib
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings

# 忽略警告
warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = r"D:\dachuang"

    # [输入] 上一步 VGLM 的输出目录
    DIR_INPUT = os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc")

    # [输入] 站点文件
    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")

    # [输出] QM 参数保存目录
    DIR_QM_PARAMS = os.path.join(BASE_DIR, r"processed1\PDF\params")

    # [输出] 最终校正结果目录 (供 BMA 使用)
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\PDF\final_nc")

    # QM 参数
    RAIN_THRESHOLD = 0.1  # 仅校正大于此值的降水

    # 并行核心数
    MAX_WORKERS = max(1, os.cpu_count() - 2)

    # 数据源清单 (对应 VGLM 输出的文件名)
    DATA_SOURCES = {
        "radar": {"filename": "radar_vglm.nc", "var": "rr_precip_vglm"},
        "dl": {"filename": "dl_vglm.nc", "var": "dl_precip_vglm"},
        "wg": {"filename": "wg_vglm.nc", "var": "wg_precip_vglm"},
        "ec": {"filename": "ec_vglm.nc", "var": "ec_precip_vglm"},
    }


# 自动创建目录
os.makedirs(Config.DIR_QM_PARAMS, exist_ok=True)
os.makedirs(Config.DIR_OUTPUT, exist_ok=True)


# ================= 工具函数 =================

def load_station_data(path):
    print(f"  [Data] 读取站点文件: {os.path.basename(path)}")
    try:
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        id_vars = df.columns[:4]
        time_cols = df.columns[4:]
        df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")
        rename_map = {df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}
        df_long.rename(columns=rename_map, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors='coerce')
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors='coerce')
        return df_long.dropna(subset=["time", "obs"])
    except Exception as e:
        print(f"  [ERROR] 站点读取失败: {e}")
        return None


def match_model_values_vectorized(df_stn, da_model):
    """
    矢量化提取：速度极快
    """
    # 1. 筛选时间
    valid_times = da_model.time.values
    # 快速筛选 dataframe
    df_valid = df_stn[df_stn["time"].isin(valid_times)]

    if df_valid.empty: return np.array([]), np.array([])

    # 2. 构造 xarray 索引器
    lons = xr.DataArray(df_valid["lon"].values, dims="pt")
    lats = xr.DataArray(df_valid["lat"].values, dims="pt")
    times = xr.DataArray(df_valid["time"].values, dims="pt")

    # 自动识别维度名
    x_dim = "lon" if "lon" in da_model.dims else "x"
    y_dim = "lat" if "lat" in da_model.dims else "y"

    indexer = {x_dim: lons, y_dim: lats, "time": times}

    try:
        # 一次性提取所有点
        model_vals = da_model.sel(**indexer, method="nearest").values
        obs_vals = df_valid["obs"].values
        return model_vals, obs_vals
    except Exception as e:
        print(f"    匹配失败: {e}")
        return np.array([]), np.array([])


def fit_qm(m, o):
    """拟合 QM 参数"""
    mask = np.isfinite(m) & np.isfinite(o) & (m > Config.RAIN_THRESHOLD) & (o > Config.RAIN_THRESHOLD)
    m_train, o_train = m[mask], o[mask]

    if len(m_train) < 50: return None

    # 排序
    m_sorted = np.sort(m_train)
    o_sorted = np.sort(o_train)

    # 生成分位数 (0~1)
    n = len(m_sorted)
    q = (np.arange(n) + 0.5) / n

    return {"m_sorted": m_sorted, "o_sorted": o_sorted, "q": q}


def apply_qm_array(data, qm_params):
    """应用 QM 参数"""
    m_sorted = qm_params["m_sorted"]
    o_sorted = qm_params["o_sorted"]
    q = qm_params["q"]

    out = data.copy()
    flat = out.reshape(-1)

    mask_valid = np.isfinite(flat)
    mask_rain = mask_valid & (flat >= Config.RAIN_THRESHOLD)

    x = flat[mask_rain]
    if x.size > 0:
        # Model -> Quantile
        q_x = np.interp(x, m_sorted, q, left=0.0, right=1.0)
        # Quantile -> Obs
        y = np.interp(q_x, q, o_sorted, left=o_sorted[0], right=o_sorted[-1])
        flat[mask_rain] = y

    return flat.reshape(out.shape)


def calc_metrics(m, o):
    """计算指标: RMSE, Bias, Corr"""
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]
    if len(m) == 0: return {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}

    bias = np.mean(m - o)
    rmse = np.sqrt(np.mean((m - o) ** 2))
    corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 else 0
    return {"RMSE": rmse, "Bias": bias, "Corr": corr}


# ================= 核心处理逻辑 (单进程) =================

def process_single_source(name, info, df_stn):
    try:
        # 路径准备
        in_path = os.path.join(Config.DIR_INPUT, info["filename"])
        out_path = os.path.join(Config.DIR_OUTPUT, f"{name}_final.nc")
        qm_path = os.path.join(Config.DIR_QM_PARAMS, f"{name}_qm.npz")

        if not os.path.exists(in_path):
            return {"name": name, "status": "failed", "msg": "输入文件不存在"}

        # 1. 读取数据
        ds = xr.open_dataset(in_path)
        var_name = info["var"]

        # 自动修正变量名
        if var_name not in ds:
            # 尝试找第一个非 grid_mapping 的变量
            candidates = [v for v in ds.data_vars if "spatial_ref" not in v]
            if candidates: var_name = candidates[0]

        da = ds[var_name]

        # 2. 匹配数据 (用于拟合和评估)
        m_vals, o_vals = match_model_values_vectorized(df_stn, da)

        # 记录原始精度 (VGLM Output)
        metrics_vglm = calc_metrics(m_vals, o_vals)

        # 3. 拟合 QM
        qm_params = fit_qm(m_vals, o_vals)

        if qm_params is None:
            # 样本不足，直接复制，不做 QM
            ds.to_netcdf(out_path)
            return {
                "name": name,
                "status": "warning",
                "msg": "有雨样本不足，跳过 QM",
                "metrics": {"vglm": metrics_vglm, "final": metrics_vglm}  # 没变
            }

        # 保存参数
        np.savez(qm_path, **qm_params)

        # 4. 应用校正
        data_corrected = apply_qm_array(da.values, qm_params)

        # 5. 记录最终精度 (Final Output)
        # 为了评估，我们需要重新提取一次校正后对应站点的值
        # 这里用一个小技巧：直接对提取出的 m_vals 应用 QM，近似等于重提取
        m_vals_corrected = apply_qm_array(m_vals, qm_params)
        metrics_final = calc_metrics(m_vals_corrected, o_vals)

        # 6. 保存 NC
        final_var_name = f"{name}_final"
        da_final = da.copy(data=data_corrected)
        da_final.name = final_var_name
        da_final.attrs["description"] = "VGLM + PDF Corrected"

        ds_out = da_final.to_dataset()
        ds_out.to_netcdf(out_path)

        return {
            "name": name,
            "status": "success",
            "metrics": {"vglm": metrics_vglm, "final": metrics_final}
        }

    except Exception:
        return {"name": name, "status": "error", "msg": traceback.format_exc()}


# ================= 主流程 (多进程) =================

def main():
    if __name__ != '__main__': return
    print(f"[启动] PDF 校正 Turbo 模式 (核心数: {Config.MAX_WORKERS})...")

    # 1. 读取站点
    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None: return

    results = []

    # 2. 并行处理
    print("\n>>> 正在并行处理所有数据源...")
    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_single_source, name, info, df_stn): name
            for name, info in Config.DATA_SOURCES.items()
        }

        for future in tqdm(as_completed(futures), total=len(futures), desc="  PDF 校正"):
            res = future.result()
            results.append(res)

    # 3. 输出汇总报告
    print("\n" + "=" * 85)
    print(f"{'Source':<12} | {'Stage':<8} | {'RMSE':<8} | {'Bias':<8} | {'Corr':<8} | {'Improvement':<12}")
    print("-" * 85)

    for res in results:
        name = res["name"]
        if res["status"] == "error":
            print(f"{name:<12} | ERROR    | {res['msg']}")
            continue

        m = res.get("metrics", {})
        vglm = m.get("vglm", {})
        final = m.get("final", {})

        # 计算 RMSE 提升百分比
        imp = 0.0
        if vglm.get('RMSE') and final.get('RMSE'):
            imp = (vglm['RMSE'] - final['RMSE']) / vglm['RMSE'] * 100

        print(
            f"{name:<12} | {'VGLM':<8} | {vglm.get('RMSE', 0):.4f}   | {vglm.get('Bias', 0):.4f}   | {vglm.get('Corr', 0):.4f}   | -")
        print(
            f"{'':<12} | {'Final':<8} | {final.get('RMSE', 0):.4f}   | {final.get('Bias', 0):.4f}   | {final.get('Corr', 0):.4f}           | RMSE {imp:.1f}%")
        print("-" * 85)

    print(f"\n[完成] 结果已保存至: {Config.DIR_OUTPUT}")


if __name__ == "__main__":
    main()