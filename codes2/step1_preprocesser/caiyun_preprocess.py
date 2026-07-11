#!/usr/bin/env python
# coding: utf-8
"""
caiyun_preprocess.py (Turbo 极速版 - 修复)
"""
import os, sys, re, pandas as pd, numpy as np, xarray as xr, rioxarray as rio, geopandas as gpd, warnings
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
CY_VAR_SRC = "precip"
CY_VAR_1H_OUT = "precip_1h"; CY_VAR_2H_OUT = "precip_2h"
MAX_WORKERS = max(1, os.cpu_count() - 2)

def process_single_caiyun(args):
    fpath, src_var, lead_hours, tmpl_path, target_crs = args
    try:
        m = re.findall(r"(\d{12})", os.path.basename(fpath))
        if not m: return None
        t_valid_bjt = pd.to_datetime(m[-1], format="%Y%m%d%H%M")
        valid_time = t_valid_bjt - pd.Timedelta(hours=8)
        if lead_hours == 0 or valid_time.minute != 0: return None
        ds = xr.open_dataset(fpath)
        if src_var not in ds.data_vars: ds.close(); return None
        da = ds[src_var]
        rename_dict = {};
        if "x" in da.dims: rename_dict["x"] = "lon"
        if "y" in da.dims: rename_dict["y"] = "lat"
        if rename_dict: da = da.rename(rename_dict)
        for dim in list(da.dims):
            if dim not in ("lat", "lon"): da = da.isel({dim: 0}, drop=True)
        if not ({"lat", "lon"} <= set(da.dims)): ds.close(); return None
        if da.rio.crs is None: da = da.rio.write_crs("EPSG:4326")
        ds_tmpl = xr.open_dataset(tmpl_path); tmpl_da = ds_tmpl['template_grid']
        if not tmpl_da.rio.crs: tmpl_da = tmpl_da.rio.write_crs(target_crs)
        da = da.rename({"lon": "x", "lat": "y"})
        tmpl_xy = tmpl_da.rename({"lon": "x", "lat": "y"}) if "lon" in tmpl_da.dims else tmpl_da
        da_match = da.rio.reproject_match(tmpl_xy, resampling=Resampling.bilinear)
        da_match = da_match.rename({"x": "lon", "y": "lat"}).expand_dims(time=[valid_time])
        da_match = da_match.load(); ds.close(); ds_tmpl.close()
        return da_match
    except: return None

def find_forecast_nc_files(search_root: str):
    root = Path(search_root); print(f"[SCAN] 彩云目录: {root}")
    all_nc = sorted(root.rglob("*.nc")); candidates = []
    keyword = "cnmap_precp"
    for f in all_nc:
        if keyword.lower() in f.name.lower(): candidates.append(str(f))
    print(f"       找到文件: {len(candidates)}")
    return candidates

def process_caiyun_parallel(nc_files, src_var, lead_hours, out_var, out_path):
    if not os.path.exists(config.MASTER_TEMPLATE_PATH): return None
    print(f"\n[Turbo] 处理 {src_var} (Lead={lead_hours}h)...")
    file_times = []
    for f in nc_files:
        m = re.findall(r"(\d{12})", os.path.basename(f))
        if m:
            t_valid_bjt = pd.to_datetime(m[-1], format="%Y%m%d%H%M")
            vt = t_valid_bjt - pd.Timedelta(hours=8)
            file_times.append((vt, f))
    file_times = filter_new_tasks(file_times, out_path)  # 增量：只保留新时次
    if not file_times:
        print("  无新增时次，跳过。")
        return None
    tasks = [(f, src_var, lead_hours, config.MASTER_TEMPLATE_PATH, config.TARGET_CRS) for _, f in file_times]
    da_list = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_caiyun, t) for t in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"  处理 {src_var}"):
            res = future.result()
            if res is not None: da_list.append(res)
    if not da_list: return None
    print(f"\n[MERGE] 合并 {len(da_list)} 个时次...")
    da_all = xr.concat(da_list, dim="time").sortby("time").rio.write_crs(config.TARGET_CRS)
    gdf = gpd.read_file(config.SHP_PATH).to_crs(config.TARGET_CRS)
    return da_all.rio.clip(gdf.geometry, gdf.crs, drop=True).to_dataset(name=out_var)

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
    if not hasattr(config, 'DIR_CAIYUN'): return
    nc_files = find_forecast_nc_files(config.DIR_CAIYUN)
    df_stn = load_station_data(config.STATION_PATH)

    out_1h = os.path.join(config.OUT_DIR_CLIP, "caiyun_forecast_1h_clipped.nc")
    ds_1h = process_caiyun_parallel(nc_files, CY_VAR_SRC, 1, CY_VAR_1H_OUT, out_1h)
    if ds_1h is not None:
        append_ds_to_nc_with_gate(ds_1h, out_1h)  # 增量：质量门控 + 追加写入
        print(f"✅ 增量保存成功: {out_1h}")
        if df_stn is not None: calculate_accuracy(ds_1h, df_stn, CY_VAR_1H_OUT)

    out_2h = os.path.join(config.OUT_DIR_CLIP, "caiyun_forecast_2h_clipped.nc")
    ds_2h = process_caiyun_parallel(nc_files, CY_VAR_SRC, 2, CY_VAR_2H_OUT, out_2h)
    if ds_2h is not None:
        append_ds_to_nc_with_gate(ds_2h, out_2h)  # 增量：质量门控 + 追加写入
        print(f"✅ 增量保存成功: {out_2h}")
        if df_stn is not None: calculate_accuracy(ds_2h, df_stn, CY_VAR_2H_OUT)

if __name__ == "__main__":
    main()