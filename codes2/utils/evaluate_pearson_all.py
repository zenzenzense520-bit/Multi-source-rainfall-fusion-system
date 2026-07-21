#!/usr/bin/env python
# coding: utf-8
"""
evaluate_final_turbo.py

【全流程精度极速阅兵】
核心策略：
1. [并行计算]：利用多核 CPU + KDTree 技术，乱序并行计算所有文件的精度。
2. [顺序输出]：计算完成后，严格按照 "源 -> 阶段" 的顺序整理打印，保证阅读体验。
"""

import os
import sys
import numpy as np
import pandas as pd
import xarray as xr
import warnings
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "codes2"))
from utils.shared_functions import get_base_dir

warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = get_base_dir()
    STATION_PATH = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    OUTPUT_CSV = os.path.join(BASE_DIR, r"final_accuracy_report.csv")

    RAIN_THRESHOLD = 0.0
    MAX_WORKERS = min(4, max(1, os.cpu_count() - 2))

    # 定义数据源结构 (用于顺序输出)
    SOURCES_ORDER = ["radar", "ruisi", "dl", "wg", "ec", "caiyun_1h", "caiyun_2h"]
    STAGES_ORDER = ["Raw", "VGLM", "PDF"]

    # 详细文件映射
    FILES = {
        "radar": {
            "Raw": r"processed1\clipped_v2\rr_forecast_1h_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\radar_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\radar_final.nc"
        },
        "ruisi": {
            "Raw": r"processed1\clipped_v2\ruisi_aligned_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\ruisi_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\ruisi_final.nc"
        },
        "dl": {
            "Raw": r"processed1\clipped_v2\dl_forecast_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\dl_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\dl_final.nc"
        },
        "wg": {
            "Raw": r"processed1\clipped_v2\wg_forecast_1h_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\wg_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\wg_final.nc"
        },
        "ec": {
            "Raw": r"processed1\clipped_v2\ec_forecast_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\ec_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\ec_final.nc"
        },
        "caiyun_1h": {
            "Raw": r"processed1\clipped_v2\caiyun_forecast_1h_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\caiyun_1h_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\caiyun_1h_final.nc"
        },
        "caiyun_2h": {
            "Raw": r"processed1\clipped_v2\caiyun_forecast_2h_clipped.nc",
            "VGLM": r"processed1\VGLM\corrected_nc\caiyun_2h_vglm.nc",
            "PDF": r"processed1\PDF\final_nc\caiyun_2h_final.nc"
        }
    }

    # BMA 产品
    BMA_PRODUCT = {
        "Source": "BMA",
        "Stage": "Product",
        "Path": r"processed1\final_product\precip_bma_final.nc"
    }


# ================= 工具函数 =================

def load_station_data(path):
    print(f"[Data] 读取站点: {os.path.basename(path)}")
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
        print(f"❌ 站点读取失败: {e}")
        return None


def standardize_dims(ds):
    rename = {}
    if "x" in ds.dims: rename["x"] = "lon"
    if "y" in ds.dims: rename["y"] = "lat"
    if rename: ds = ds.rename(rename)
    return ds


# ================= 极速评估内核 (Worker) =================

def evaluate_worker(task_info, stn_data):
    """
    stn_data: 包含 (times, lons, lats, obs) 的元组，方便序列化
    """
    source, stage, rel_path = task_info
    full_path = os.path.join(Config.BASE_DIR, rel_path)

    stn_times, stn_lons, stn_lats, stn_obs = stn_data

    result_base = {
        "Source": source, "Stage": stage, "File": os.path.basename(full_path),
        "RMSE": np.nan, "Corr": np.nan, "Bias": np.nan, "N": 0, "Status": "Init"
    }

    if not os.path.exists(full_path):
        result_base["Status"] = "Missing"
        return result_base

    try:
        # 1. 快速读取
        with xr.open_dataset(full_path) as ds:
            ds = standardize_dims(ds)

            # 自动找变量
            var_name = None
            for v in ds.data_vars:
                if "spatial" not in v and "band" not in v:
                    var_name = v;
                    break

            if not var_name:
                result_base["Status"] = "No Var"
                return result_base

            da = ds[var_name]

            # 2. 时间匹配 (Vectorized)
            model_times = da.time.values
            # 找到站点时间在模型时间中的索引
            # 使用 searchsorted 前需要确保有序，或者用 isin
            valid_mask = np.isin(stn_times, model_times)

            if not np.any(valid_mask):
                result_base["Status"] = "No Time Match"
                return result_base

            # 筛选出有效的时间点和对应观测
            req_times = stn_times[valid_mask]
            req_lons = stn_lons[valid_mask]
            req_lats = stn_lats[valid_mask]
            req_obs = stn_obs[valid_mask]

            # 建立时间索引映射: Time -> Index
            time_map = {t: i for i, t in enumerate(model_times)}
            time_indices = np.array([time_map[t] for t in req_times])

            # 3. 空间匹配 (KDTree)
            grid_lon = da.lon.values
            grid_lat = da.lat.values
            Xg, Yg = np.meshgrid(grid_lon, grid_lat)
            grid_points = np.column_stack([Xg.ravel(), Yg.ravel()])

            tree = cKDTree(grid_points)
            stn_points = np.column_stack([req_lons, req_lats])
            _, space_indices = tree.query(stn_points, k=1)

            # 4. 提取值
            # Flatten: [Time, Space]
            vals_flat = da.values.reshape(len(model_times), -1)

            # Advanced Indexing
            model_vals = vals_flat[time_indices, space_indices]

            # 5. 计算统计量
            mask_val = np.isfinite(model_vals)
            m = model_vals[mask_val]
            o = req_obs[mask_val]

            if len(m) < 10:
                result_base["Status"] = "Low Samples"
                return result_base

            bias = np.mean(m - o)
            rmse = np.sqrt(np.mean((m - o) ** 2))

            if np.std(m) > 1e-9 and np.std(o) > 1e-9:
                corr = np.corrcoef(m, o)[0, 1]
            else:
                corr = 0.0

            result_base.update({
                "Status": "OK", "N": len(m),
                "RMSE": round(rmse, 4), "Bias": round(bias, 4), "Corr": round(corr, 4)
            })
            return result_base

    except Exception as e:
        result_base["Status"] = f"Error: {str(e)[:20]}"
        return result_base


# ================= 主流程 =================

def main():
    print("🚀 启动全流程精度极速阅兵 (Turbo)...")

    # 1. 准备站点数据 (只读一次，传给子进程)
    df_stn = load_station_data(Config.STATION_PATH)
    if df_stn is None: return

    # 转为 numpy 数组以便快速传递和索引
    stn_data = (
        df_stn["time"].values,
        df_stn["lon"].values,
        df_stn["lat"].values,
        df_stn["obs"].values
    )

    # 2. 构建任务列表
    tasks = []
    # 普通源
    for src in Config.SOURCES_ORDER:
        for stage in Config.STAGES_ORDER:
            path = Config.FILES.get(src, {}).get(stage)
            if path:
                tasks.append((src, stage, path))

    # BMA 源
    tasks.append((Config.BMA_PRODUCT["Source"], Config.BMA_PRODUCT["Stage"], Config.BMA_PRODUCT["Path"]))

    print(f"  [Task] 共 {len(tasks)} 个评估任务，启动并行计算...")

    # 3. 并行执行
    results_map = {}  # Key: (Source, Stage) -> Result

    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        # 提交所有任务
        future_map = {executor.submit(evaluate_worker, t, stn_data): t for t in tasks}

        for future in tqdm(as_completed(future_map), total=len(tasks), desc="  评估"):
            res = future.result()
            key = (res["Source"], res["Stage"])
            results_map[key] = res

    print("\n  ✅ 计算完成，生成报告...")

    # 4. 按顺序打印和保存
    final_rows = []

    header = f"{'Source':<12} | {'Stage':<8} | {'RMSE':<8} | {'Corr':<8} | {'Bias':<8} | {'Status':<10}"
    print("\n" + "=" * 80)
    print(header)
    print("-" * 80)

    # 按预定顺序输出
    # A. 各个单源
    for src in Config.SOURCES_ORDER:
        for stage in Config.STAGES_ORDER:
            key = (src, stage)
            if key in results_map:
                res = results_map[key]
                print(
                    f"{res['Source']:<12} | {res['Stage']:<8} | {res['RMSE']:<8} | {res['Corr']:<8} | {res['Bias']:<8} | {res['Status']:<10}")
                final_rows.append(res)
        print("-" * 80)

    # B. BMA
    bma_key = (Config.BMA_PRODUCT["Source"], Config.BMA_PRODUCT["Stage"])
    if bma_key in results_map:
        res = results_map[bma_key]
        print(f"{'BMA FUSION':^80}")
        print("-" * 80)
        print(
            f"{res['Source']:<12} | {res['Stage']:<8} | {res['RMSE']:<8} | {res['Corr']:<8} | {res['Bias']:<8} | {res['Status']:<10}")
        final_rows.append(res)

    print("=" * 80)

    # 5. 保存 CSV
    df_res = pd.DataFrame(final_rows)
    df_res.to_csv(Config.OUTPUT_CSV, index=False)
    print(f"\n📄 报表已保存: {Config.OUTPUT_CSV}")


if __name__ == "__main__":
    main()