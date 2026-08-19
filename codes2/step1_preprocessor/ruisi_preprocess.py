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
from utils.shared_functions import load_station_data, calculate_accuracy

warnings.filterwarnings("ignore")

VAR_NAME = "ruisi_1h"
MAX_WORKERS = config.MAX_WORKERS  # 统一并发配置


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

    # 显式释放大对象，降低写盘期内存峰值
    del result_das
    ds_clip.close()


if __name__ == "__main__":
    main()