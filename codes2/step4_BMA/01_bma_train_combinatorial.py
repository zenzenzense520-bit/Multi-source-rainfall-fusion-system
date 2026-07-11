#!/usr/bin/env python
# coding: utf-8
"""
01_bma_train_combinatorial.py (Corr输出版)
功能：
1. 极速读取所有源数据 (Vectorized IO + 稀疏匹配)。
2. 并行暴力搜索所有源组合的最优 BMA 权重。
3. [新增] 计算并输出相关系数 (Corr) 和 RMSE。
"""
import os
import itertools
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
class Config:
    BASE_DIR = r"D:\dachuang"
    DIR_INPUT = os.path.join(BASE_DIR, r"processed1\PDF\final_nc")
    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    PATH_SHP = os.path.join(BASE_DIR, r"DATA\shp\beijing_district_cgcs2000.shp")
    PATH_RESULT_CSV = os.path.join(BASE_DIR, r"processed1\BMA\bma_combinatorial_results.csv")
    DIR_MODELS = os.path.join(BASE_DIR, r"processed1\BMA\models")

    # 对应 PDF 输出的文件名和变量名
    SOURCES = {
        "radar": {"file": "radar_final.nc", "var": "radar_final"},
        "dl": {"file": "dl_final.nc", "var": "dl_final"},
        "wg": {"file": "wg_final.nc", "var": "wg_final"},
        "ec": {"file": "ec_final.nc", "var": "ec_final"},
    }

    MIN_MEMBERS = 2
    MAX_WORKERS = 4


os.makedirs(Config.DIR_MODELS, exist_ok=True)
os.makedirs(os.path.dirname(Config.PATH_RESULT_CSV), exist_ok=True)


# ================= 1. 数据准备 =================

def load_station_data(path):
    # (同前，省略以节省篇幅)
    try:
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]
        """
        这里感觉有可能有问题 因为表格中有些时间的显示是井号键字符串 不知道能不能具体识别 需要看一下 3.9.12:25
        在draft01中检查了没问题 可以识别到 3.9 12.46
        """
        id_vars = df.columns[:4]
        time_cols = df.columns[4:]
        df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")
        rename_map = {df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}
        df_long.rename(columns=rename_map, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors='coerce')
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors='coerce')
        return df_long.dropna(subset=["time", "obs"])  #检查time和obs列 有缺失值的则删除
    except:
        return None


def map_stations_to_districts(df_stn, shp_path):
    print(f"  [SHP] 映射行政区...")
    if not os.path.exists(shp_path):
        df_stn["district"] = "All_Beijing"
        return df_stn

    stn_unique = df_stn[["sid", "lon", "lat"]].drop_duplicates("sid")
    '''
    用stn_unique来接收站点id 为了防止反复处理 所以同一站点只接收一次 多的删 对此处的问题是 不应该inplace这里改成不改变原数据的参数吗 不然删完了之后对应的时间怎么处理
    '''
    gdf_pts = gpd.GeoDataFrame(stn_unique, geometry=gpd.points_from_xy(stn_unique.lon, stn_unique.lat), crs="EPSG:4326")
    gdf_dist = gpd.read_file(shp_path).to_crs("EPSG:4326")

    name_col = "Name"
    for c in gdf_dist.columns:
        if "name" in c.lower(): name_col = c; break

    joined = gpd.sjoin(gdf_pts, gdf_dist[[name_col, "geometry"]], how="left", predicate="within")
    sid_map = joined.set_index("sid")[name_col].to_dict()
    df_stn["district"] = df_stn["sid"].map(sid_map).fillna("Unknown")
    return df_stn


def get_common_times(sources_cfg):
    common = None
    for name, cfg in sources_cfg.items():
        path = os.path.join(Config.DIR_INPUT, cfg["file"])
        if not os.path.exists(path): continue
        with xr.open_dataset(path) as ds:
            times = ds.time.values
            if common is None:
                common = times
            else:
                common = np.intersect1d(common, times)
    return common


def extract_single_source_sparse(name, cfg, common_times, req_time_idx, req_lons, req_lats):
    try:
        path = os.path.join(Config.DIR_INPUT, cfg["file"])
        with xr.open_dataset(path) as ds:
            if "x" in ds.dims: ds = ds.rename({"x": "lon", "y": "lat"})
            ds_sub = ds.sel(time=common_times)
            var_name = cfg["var"]
            if var_name not in ds_sub:
                candidates = [v for v in ds_sub.data_vars if "spatial" not in v and "band" not in v]
                if candidates:
                    var_name = candidates[0]
                else:
                    return None
            da = ds_sub[var_name]
            grid_lon = da.lon.values
            grid_lat = da.lat.values
            Xg, Yg = np.meshgrid(grid_lon, grid_lat)
            grid_points = np.column_stack([Xg.ravel(), Yg.ravel()])
            tree = cKDTree(grid_points)
            obs_points = np.column_stack([req_lons, req_lats])
            _, grid_indices = tree.query(obs_points, k=1)
            vals_flat = da.values.reshape(len(common_times), -1)
            extracted = vals_flat[req_time_idx, grid_indices]
            return extracted.astype(np.float32)
    except Exception as e:
        return None


def build_mega_table_fast(df_stn, sources_cfg):
    print("  [Extract] 正在扫描时间交集...")
    common_times = get_common_times(sources_cfg)
    if common_times is None or len(common_times) == 0: return None, []
    print(f"    公共时间点: {len(common_times)}")

    df_valid = df_stn[df_stn["time"].isin(common_times)].copy()
    if df_valid.empty: return None, []

    time_map = {t: i for i, t in enumerate(common_times)}
    req_time_idx = df_valid["time"].map(time_map).values
    req_lons = df_valid["lon"].values
    req_lats = df_valid["lat"].values

    print(f"  [Extract] 启动并行提取 (针对 {len(df_valid)} 条观测记录)...")
    valid_sources = []

    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(extract_single_source_sparse, name, cfg, common_times, req_time_idx, req_lons,
                            req_lats): name
            for name, cfg in sources_cfg.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="  提取源数据"):
            name = futures[future]
            data = future.result()
            if data is not None:
                if len(data) == len(df_valid):
                    df_valid[name] = data
                    valid_sources.append(name)

    df_final = df_valid.dropna(subset=valid_sources + ["obs"])
    print(f"    最终有效样本: {len(df_final)}")
    return df_final, valid_sources


# ================= 2. 核心计算 (NNLS BMA权重) =================


def calc_bma_task(district, combo_names, data_matrix, obs_vec):
    """NNLS求解 BMA 权重（替代缓慢的 PyMC MCMC）"""
    X, y = data_matrix, obs_vec
    if len(y) < 10: return None
    if np.any(~np.isfinite(X)) or np.any(~np.isfinite(y)):
        return None

    weights, _ = nnls(X, y)
    if weights.sum() > 0:
        weights /= weights.sum()
    else:
        weights = np.ones(X.shape[1]) / X.shape[1]

    y_pred = np.dot(X, weights)
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))

    if np.std(y_pred) < 1e-9 or np.std(y) < 1e-9:
        corr = 0.0
    else:
        corr = np.corrcoef(y, y_pred)[0, 1]

    return {
        "District": district,
        "Combination": "+".join(combo_names),
        "RMSE": float(rmse),
        "Corr": float(corr),
        "Weights": weights.tolist()
    }


def process_district_group(district_name, df_dist, all_combos):
    results = []
    y = df_dist["obs"].values
    cache_cols = {col: df_dist[col].values for col in df_dist.columns if
                  col not in ["obs", "district", "time", "sid", "lon", "lat", "time_str"]}

    for combo in all_combos:
        try:
            X = np.column_stack([cache_cols[c] for c in combo])
            res = calc_bma_task(district_name, combo, X, y)
            if res: results.append(res)
        except Exception:
            continue
    return results


# ================= 3. 主流程 =================

def main():
    if __name__ != '__main__': return
    print("[启动] BMA 组合探索 (含Corr输出)...")

    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None: return

    df_stn = map_stations_to_districts(df_stn, Config.PATH_SHP)

    df_all, valid_sources = build_mega_table_fast(df_stn, Config.SOURCES)
    if df_all is None or not valid_sources: return

    all_combos = []
    for r in range(Config.MIN_MEMBERS, len(valid_sources) + 1):
        all_combos.extend(itertools.combinations(valid_sources, r))

    districts = df_all["district"].unique()
    print(f"\n任务规模: {len(districts)} 行政区 × {len(all_combos)} 组合")

    final_results = []
    print(">>> 开始并行计算...")

    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {}
        for dist in districts:
            df_sub = df_all[df_all["district"] == dist]
            if len(df_sub) < 50: continue
            f = executor.submit(process_district_group, dist, df_sub, all_combos)
            futures[f] = dist

        for future in tqdm(as_completed(futures), total=len(futures), desc="  BMA 计算"):
            res_list = future.result()
            final_results.extend(res_list)

    print("\n\n[状态] 计算完成，正在写入结果...")
    if not final_results:
        print("[错误] 没有产生任何结果。")
        return

    df_res = pd.DataFrame(final_results)
    # 按 District 分组，再按 RMSE 升序排列
    df_res.sort_values(by=["District", "RMSE"], inplace=True)

    # 保存包含 Corr 的完整表格
    df_res.to_csv(Config.PATH_RESULT_CSV, index=False)

    print("\n[结果] 各区最优融合方案 (Top 1 by RMSE):")
    # 打印时加上 Corr 列
    print(f"{'District':<12} | {'Best Combo':<40} | {'RMSE':<8} | {'Corr':<8}")
    print("-" * 80)

    best_combos = df_res.groupby("District").first()
    for dist, row in best_combos.iterrows():
        print(f"{dist:<12} | {row['Combination']:<40} | {row['RMSE']:.4f}   | {row['Corr']:.4f}")

    print("-" * 80)
    print(f"详细结果已保存: {Config.PATH_RESULT_CSV}")


if __name__ == "__main__":
    main()