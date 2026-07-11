#!/usr/bin/env python
# coding: utf-8
"""
ruisi_preprocess.py (Turbo 极速版 - 修复)
"""

import os
import sys
import re
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
from rasterio.enums import Resampling
import geopandas as gpd
from pathlib import Path
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.state_tracker import filter_new_tasks
from utils.quality_gate import append_ds_to_nc_with_gate  # 带质量门控的追加写入
from utils.logger import setup_logger  # 日志输出到 logs/

warnings.filterwarnings("ignore")

VAR_NAME = "ruisi_1h"
MAX_WORKERS = max(1, os.cpu_count() - 2)


# ======================
# Worker
# ======================
def process_single_ruisi_safe(task):
    vt, fpath, template_path, target_crs = task
    try:
        ds_tmpl = xr.open_dataset(template_path)
        tmpl_da = ds_tmpl['template_grid']
        if not tmpl_da.rio.crs: tmpl_da = tmpl_da.rio.write_crs(target_crs)

        da = rioxarray.open_rasterio(fpath, masked=True)
        if "band" in da.dims: da = da.squeeze("band", drop=True)
        if da.rio.crs is None: da = da.rio.write_crs(target_crs)

        rename_src = {}
        if "lon" in da.dims: rename_src["lon"] = "y"
        if "lat" in da.dims: rename_src["lat"] = "x"
        if rename_src: da = da.rename(rename_src)

        tmpl_xy = tmpl_da.rename({"lon": "y", "lat": "x"}) if "lon" in tmpl_da.dims else tmpl_da
        da_match = da.rio.reproject_match(tmpl_xy, resampling=Resampling.bilinear)

        rename_back = {}
        if "x" in da_match.dims: rename_back["x"] = "lat"
        if "y" in da_match.dims: rename_back["y"] = "lon"
        if rename_back: da_match = da_match.rename(rename_back)

        da_match = da_match.assign_coords(time=vt).expand_dims("time")
        da_match.name = VAR_NAME
        return da_match.load()
    except:
        return None


# ======================
# 评价函数 (补全)
# ======================
def load_station_data(xlsx_path):
    try:
        df = pd.read_excel(xlsx_path)
        df.columns = [str(c).strip() for c in df.columns]
        df_long = df.melt(id_vars=df.columns[:4], value_vars=df.columns[4:], var_name="time_str", value_name="obs")
        df_long.rename(columns={df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}, inplace=True)
        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
        return df_long.dropna(subset=["time", "obs"])
    except:
        return None


def calculate_accuracy(ds, df_stn, var_name):
    print(f"\n[EVAL] 评价 {var_name} ...")
    t_min, t_max = ds.time.min().values, ds.time.max().values
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]
    if df_sub.empty: return
    tgt_lon = xr.DataArray(df_sub["lon"].values, dims="p")
    tgt_lat = xr.DataArray(df_sub["lat"].values, dims="p")
    tgt_time = xr.DataArray(df_sub["time"].values, dims="p")
    try:
        m = ds[var_name].sel(lon=tgt_lon, lat=tgt_lat, time=tgt_time, method="nearest").values
    except:
        return
    o = df_sub["obs"].values
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]
    if len(m) > 0:
        bias = np.mean(m - o)
        rmse = np.sqrt(np.mean((m - o) ** 2))
        corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 else 0
        print(f"  Bias={bias:.4f}, RMSE={rmse:.4f}, Corr={corr:.4f}")


# ======================
# 主程序 (修复)
# ======================
def extract_valid_time(fname: str):
    matches = re.findall(r"(\d{12})", fname)
    if len(matches) < 2: return None
    return pd.to_datetime(matches[1], format="%Y%m%d%H%M")


def main():
    if __name__ != '__main__': return
    setup_logger()  # 初始化日志（控制台 + 文件）
    if not hasattr(config, 'DIR_RUISI'): return

    root = Path(config.DIR_RUISI)
    print(f"[SCAN] 扫描 Ruisi: {root}")
    files = sorted(list(root.rglob("*.tif")))

    tasks = []
    for f in files:
        if "RS_FOR_BJ" in f.name:
            vt = extract_valid_time(f.name)
            if vt: tasks.append((vt, str(f), config.MASTER_TEMPLATE_PATH, config.TARGET_CRS))

    print(f"       任务数: {len(tasks)}")
    out_path = os.path.join(config.OUT_DIR_CLIP, "ruisi_aligned_clipped.nc")
    tasks = filter_new_tasks(tasks, out_path)  # 增量：只保留输出 NC 中尚不存在的时次
    print(f"       新增任务数: {len(tasks)}")
    result_das = []
    print(f"\n[Turbo] 启动并行 (核心数: {MAX_WORKERS})...")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_ruisi_safe, t) for t in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="  Ruisi 处理"):
            res = future.result()
            if res is not None: result_das.append(res)

    if not result_das: return

    print("\n[MERGE] 合并数据...")
    ds_merged = xr.concat(result_das, dim="time").sortby("time").to_dataset()
    ds_merged = ds_merged.rio.write_crs(config.TARGET_CRS)
    gdf = gpd.read_file(config.SHP_PATH).to_crs(config.TARGET_CRS)
    ds_clip = ds_merged.rio.clip(gdf.geometry, gdf.crs, drop=True)

    append_ds_to_nc_with_gate(ds_clip, out_path)  # 增量：质量门控 + 追加写入
    print(f"✅ 增量保存成功: {out_path}")

    # 直接调用
    df_stn = load_station_data(config.STATION_PATH)
    if df_stn is not None:
        calculate_accuracy(ds_clip, df_stn, VAR_NAME)


if __name__ == "__main__":
    main()