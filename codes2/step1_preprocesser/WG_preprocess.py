#!/usr/bin/env python
# coding: utf-8
"""
WG_preprocess.py (Turbo 极速版 - 修复)
"""
import os, sys, re, pandas as pd, numpy as np, xarray as xr, rioxarray, geopandas as gpd, warnings
from rasterio.enums import Resampling
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.state_tracker import filter_new_tasks
from utils.quality_gate import append_ds_to_nc_with_gate  # 带质量门控的追加写入
from utils.logger import setup_logger  # 日志输出到 logs/
warnings.filterwarnings("ignore")
VAR_NAME_OUT = "wg_precip"
MAX_WORKERS = max(1, os.cpu_count() - 2)

def process_single_wg_raw(task):
    vt, fpath, tmpl_path, crs = task
    try:
        ds_tmpl = xr.open_dataset(tmpl_path)
        tmpl_da = ds_tmpl['template_grid']
        if not tmpl_da.rio.crs: tmpl_da = tmpl_da.rio.write_crs(crs)
        da = rioxarray.open_rasterio(fpath, masked=True)
        if "band" in da.dims: da = da.squeeze("band", drop=True)
        if da.rio.crs is None: da = da.rio.write_crs(crs)
        rename_src = {}
        if "lon" in da.dims: rename_src["lon"] = "x"
        if "lat" in da.dims: rename_src["lat"] = "y"
        if rename_src: da = da.rename(rename_src)
        tmpl_xy = tmpl_da.rename({"lon": "x", "lat": "y"}) if "lon" in tmpl_da.dims else tmpl_da
        da_match = da.rio.reproject_match(tmpl_xy, resampling=Resampling.bilinear)
        val = np.nan_to_num(da_match.values, nan=0.0)
        da.close(); ds_tmpl.close()
        return (vt, val)
    except: return None

def parse_wg_filename(fname: str):
    matches = re.findall(r"(\d{12})", fname)
    if len(matches) >= 2:
        return pd.to_datetime(matches[-2], format="%Y%m%d%H%M"), pd.to_datetime(matches[-1], format="%Y%m%d%H%M")
    return None, None

def scan_wg_files(root_dir):
    root = Path(root_dir); print(f"[SCAN] 扫描 WG: {root}")
    all_files = sorted(list(root.rglob("WG_FOR_BJ_SPVT_*.tif")))
    best_map = {}
    for f in all_files:
        base_t, valid_t = parse_wg_filename(f.name)
        if base_t is None: continue
        if valid_t not in best_map or base_t > best_map[valid_t][0]: best_map[valid_t] = (base_t, f)
    tasks = [(vt, str(best_map[vt][1])) for vt in sorted(best_map.keys())]
    print(f"       有效时次(3H): {len(tasks)}")
    return tasks

def disaggregate_3h_to_1h(ds_3h):
    print("\n[TIME] 拆分 3H -> 1H ...")
    times = pd.to_datetime(ds_3h.time.values)
    full_range = pd.date_range(start=times[0] - pd.Timedelta(hours=2), end=times[-1], freq="1h")
    return ds_3h.reindex(time=full_range).bfill(dim="time", limit=2).dropna(dim="time", how="all") / 3.0

def load_station_data(xlsx_path):
    try:
        df = pd.read_excel(xlsx_path)
        df.columns = [str(c).strip() for c in df.columns]
        df_long = df.melt(id_vars=df.columns[:4], value_vars=df.columns[4:], var_name="time_str", value_name="obs")
        df_long.rename(columns={df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
        return df_long.dropna(subset=["time", "obs"])
    except: return None

def calculate_accuracy(ds, df_stn, var_name):
    print(f"[EVAL] 评价 {var_name} ...")
    t_min, t_max = ds.time.min().values, ds.time.max().values
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]
    if df_sub.empty: return
    tgt_lon = xr.DataArray(df_sub["lon"].values, dims="p")
    tgt_lat = xr.DataArray(df_sub["lat"].values, dims="p")
    tgt_time = xr.DataArray(df_sub["time"].values, dims="p")
    try: m = ds[var_name].sel(lon=tgt_lon, lat=tgt_lat, time=tgt_time, method="nearest").values
    except: return
    o = df_sub["obs"].values; mask = np.isfinite(m) & np.isfinite(o); m, o = m[mask], o[mask]
    if len(m) > 0:
        bias = np.mean(m - o); rmse = np.sqrt(np.mean((m - o) ** 2))
        corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 else 0
        print(f"   Bias={bias:.4f}, RMSE={rmse:.4f}, Corr={corr:.4f}")

def main():
    if __name__ != '__main__': return
    setup_logger()  # 初始化日志（控制台 + 文件）
    if not hasattr(config, 'DIR_WG'): return
    if not os.path.exists(config.MASTER_TEMPLATE_PATH): return
    ds_tmpl = xr.open_dataset(config.MASTER_TEMPLATE_PATH)
    grid_coords, grid_dims = ds_tmpl['template_grid'].coords, ds_tmpl['template_grid'].dims
    ds_tmpl.close()
    file_list = scan_wg_files(config.DIR_WG)
    if not file_list: return

    out_path = os.path.join(config.OUT_DIR_CLIP, "wg_forecast_1h_clipped.nc")
    file_list = filter_new_tasks(file_list, out_path)  # 增量：只保留输出 NC 中尚不存在的时次
    if not file_list:
        print("  无新增时次，跳过。")
        return

    tasks = [(vt, fp, config.MASTER_TEMPLATE_PATH, config.TARGET_CRS) for vt, fp in file_list]
    data_list = []
    print(f"\n[Turbo] WG 并行处理 (核心数: {MAX_WORKERS})...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_wg_raw, t) for t in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="  WG 处理"):
            res = future.result()
            if res is not None: data_list.append(res)
    if not data_list: return
    print("\n[MERGE] 重组数据...")
    data_list.sort(key=lambda x: x[0])
    das = [xr.DataArray(arr, coords=grid_coords, dims=grid_dims).expand_dims(time=[vt]) for vt, arr in data_list]
    ds_3h = xr.concat(das, dim="time").to_dataset(name=VAR_NAME_OUT).rio.write_crs(config.TARGET_CRS)
    gdf = gpd.read_file(config.SHP_PATH).to_crs(config.TARGET_CRS)
    ds_1h = disaggregate_3h_to_1h(ds_3h.rio.clip(gdf.geometry, gdf.crs, drop=True))
    append_ds_to_nc_with_gate(ds_1h, out_path)  # 增量：质量门控 + 追加写入
    print(f"✅ 增量保存成功: {out_path}")
    df_stn = load_station_data(config.STATION_PATH)
    if df_stn is not None: calculate_accuracy(ds_1h, df_stn, VAR_NAME_OUT)

if __name__ == "__main__":
    main()
