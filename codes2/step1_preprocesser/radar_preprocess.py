#!/usr/bin/env python
# coding: utf-8
"""
radar_preprocess.py (Turbo 极速版 - 修复)
"""

import os
import sys
import re
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
from rasterio.enums import Resampling
from pathlib import Path
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.state_tracker import get_existing_times
from utils.quality_gate import append_ds_to_nc_with_gate  # 带质量门控的追加写入
from utils.logger import setup_logger  # 日志输出到 logs/

warnings.filterwarnings("ignore")

# ======================
# 配置
# ======================
VAR_NAME_OUT = "rr_precip"
MAX_WORKERS = min(4, max(1, os.cpu_count() - 2))


# ======================
# Worker 函数
# ======================
def process_single_radar_raw(file_path, template_path, target_crs):
    try:
        fname = os.path.basename(file_path)
        matches = re.findall(r"(\d{12})", fname)
        if len(matches) < 2: return None
        valid_t = pd.to_datetime(matches[-1], format="%Y%m%d%H%M")

        ds_tmpl = xr.open_dataset(template_path)
        tmpl_da = ds_tmpl['template_grid']
        if not tmpl_da.rio.crs: tmpl_da = tmpl_da.rio.write_crs(target_crs)

        da = rioxarray.open_rasterio(file_path, masked=True).squeeze()
        if da.rio.crs is None: da = da.rio.write_crs(target_crs)

        rename_src = {}
        if "lon" in da.dims: rename_src["lon"] = "x"
        if "lat" in da.dims: rename_src["lat"] = "y"
        if rename_src: da = da.rename(rename_src)

        da_match = da.rio.reproject_match(tmpl_da, resampling=Resampling.nearest)
        val = np.nan_to_num(da_match.values, nan=0.0)

        da.close()
        ds_tmpl.close()
        return (valid_t, val)
    except Exception:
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
    if df_sub.empty:
        print("  [WARN] 时间无重叠，跳过评价")
        return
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
# 主程序 (修复 Import)
# ======================
def scan_files(root_dir):
    root = Path(root_dir)
    print(f"[SCAN] 扫描 RR 目录: {root}")
    all_files = sorted(list(root.rglob("*.tif")))
    valid_files = [str(f) for f in all_files if "RR_FOR_BJ" in f.name]
    print(f"       找到文件数: {len(valid_files)}")
    return valid_files


def main():
    if __name__ != '__main__': return
    setup_logger()  # 初始化日志（控制台 + 文件）

    if not os.path.exists(config.MASTER_TEMPLATE_PATH):
        raise FileNotFoundError("未找到标准模板！")

    ds_tmpl_master = xr.open_dataset(config.MASTER_TEMPLATE_PATH)
    grid_coords = ds_tmpl_master['template_grid'].coords
    grid_dims = ds_tmpl_master['template_grid'].dims
    grid_shape = ds_tmpl_master['template_grid'].shape
    ds_tmpl_master.close()

    file_list = scan_files(config.DIR_RADAR)
    if not file_list: return

    hourly_buffer = {}
    hourly_counts = {}

    print(f"\n[Turbo] 启动极速处理 (核心数: {MAX_WORKERS})...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_single_radar_raw, fp, config.MASTER_TEMPLATE_PATH, config.TARGET_CRS): fp
            for fp in file_list
        }
        for future in tqdm(as_completed(futures), total=len(file_list), desc="  Radar 处理"):
            res = future.result()
            if res is not None:
                vt, arr = res
                h_key = vt.ceil("1h")
                if h_key not in hourly_buffer:
                    hourly_buffer[h_key] = np.zeros(grid_shape, dtype=np.float32)
                    hourly_counts[h_key] = 0
                hourly_buffer[h_key] += arr
                hourly_counts[h_key] += 1

    out_path = os.path.join(config.OUT_DIR_NC, "rr_forecast_1h_clipped.nc")
    existing_times = get_existing_times(out_path)  # 增量：读取已有时次

    print(f"\n[DONE] 处理完毕。打包 NetCDF...")
    aggregated_list = []
    for h_time in sorted(hourly_buffer.keys()):
        if hourly_counts[h_time] < 6: continue
        if h_time in existing_times:  # 增量：跳过已处理的小时
            continue
        da_h = xr.DataArray(hourly_buffer[h_time], coords=grid_coords, dims=grid_dims).expand_dims(time=[h_time])
        da_h.name = VAR_NAME_OUT
        aggregated_list.append(da_h)

    if not aggregated_list: return

    ds_merged = xr.concat(aggregated_list, dim="time").sortby("time").to_dataset()
    ds_merged = ds_merged.rio.write_crs(config.TARGET_CRS)

    append_ds_to_nc_with_gate(ds_merged, out_path)  # 增量：质量门控 + 追加写入
    print(f"✅ 增量保存成功: {out_path}")

    # 直接调用，不再 Import
    df_stn = load_station_data(config.STATION_PATH)
    if df_stn is not None:
        calculate_accuracy(ds_merged, df_stn, VAR_NAME_OUT)


if __name__ == "__main__":
    main()
