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
from utils.shared_functions import load_station_data, calculate_accuracy
warnings.filterwarnings("ignore")
CY_VAR_SRC = "precip"
CY_VAR_1H_OUT = "precip_1h"; CY_VAR_2H_OUT = "precip_2h"
MAX_WORKERS = config.MAX_WORKERS  # 统一并发配置


def parse_caiyun_issue_and_valid(path: str):
    """返回 (issue_time_bjt, valid_time_bjt)；用于按 validTime 去重，保留每小时最新起报。"""
    name = os.path.basename(path)
    matches = re.findall(r"(\d{12})", name)
    if len(matches) < 2:
        return None, None
    issue_t = pd.to_datetime(matches[0], format="%Y%m%d%H%M")
    valid_t = pd.to_datetime(matches[-1], format="%Y%m%d%H%M")
    return issue_t - pd.Timedelta(hours=8), valid_t - pd.Timedelta(hours=8)


def select_unique_caiyun_hourly_tasks(paths):
    """按 validTime 去重：每个有效小时只保留最新 issueTime 的预测。"""
    latest_by_valid: dict[pd.Timestamp, tuple[pd.Timestamp, str]] = {}
    for path in paths:
        issue_t_bjt, valid_t_bjt = parse_caiyun_issue_and_valid(path)
        if issue_t_bjt is None or valid_t_bjt is None:
            continue
        if valid_t_bjt.minute != 0:
            continue
        current = latest_by_valid.get(valid_t_bjt)
        if current is None or issue_t_bjt > current[0]:
            latest_by_valid[valid_t_bjt] = (issue_t_bjt, path)
    return [item[1] for _, item in sorted(latest_by_valid.items())]


def process_single_caiyun(args):
    fpath, src_var, lead_hours, tmpl_path, target_crs = args
    try:
        m = re.findall(r"(\d{12})", os.path.basename(fpath))
        if not m: return None
        t_valid_bjt = pd.to_datetime(m[-1], format="%Y%m%d%H%M")
        valid_time = t_valid_bjt - pd.Timedelta(hours=8)
        if lead_hours == 0 or valid_time.minute != 0: return None
        try:
            ds = xr.open_dataset(fpath, engine="h5netcdf")
        except Exception:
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
        try:
            ds_tmpl = xr.open_dataset(tmpl_path, engine="h5netcdf")
        except Exception:
            ds_tmpl = xr.open_dataset(tmpl_path)
        tmpl_da = ds_tmpl['template_grid']
        if not tmpl_da.rio.crs: tmpl_da = tmpl_da.rio.write_crs(target_crs)
        da = da.rename({"lon": "x", "lat": "y"})
        tmpl_xy = tmpl_da.rename({"lon": "x", "lat": "y"}) if "lon" in tmpl_da.dims else tmpl_da
        da_match = da.rio.reproject_match(tmpl_xy, resampling=Resampling.bilinear)
        da_match = da_match.rename({"x": "lon", "y": "lat"}).expand_dims(time=[valid_time])
        da_match = da_match.load(); ds.close(); ds_tmpl.close()
        return da_match
    except Exception as exc:
        print(f"[WARN] 彩云任务失败: {os.path.basename(fpath)}: {exc}", flush=True)
        return None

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
    unique_files = select_unique_caiyun_hourly_tasks(nc_files)
    file_times = []
    for f in unique_files:
        _, vt = parse_caiyun_issue_and_valid(f)
        if vt is not None:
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
    del da_list  # 显式释放临时列表
    gdf = gpd.read_file(config.SHP_PATH).to_crs(config.TARGET_CRS)
    return da_all.rio.clip(gdf.geometry, gdf.crs, drop=True).to_dataset(name=out_var)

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
        ds_1h.close()  # 显式释放

    out_2h = os.path.join(config.OUT_DIR_CLIP, "caiyun_forecast_2h_clipped.nc")
    ds_2h = process_caiyun_parallel(nc_files, CY_VAR_SRC, 2, CY_VAR_2H_OUT, out_2h)
    if ds_2h is not None:
        append_ds_to_nc_with_gate(ds_2h, out_2h)  # 增量：质量门控 + 追加写入
        print(f"✅ 增量保存成功: {out_2h}")
        if df_stn is not None: calculate_accuracy(ds_2h, df_stn, CY_VAR_2H_OUT)
        ds_2h.close()  # 显式释放

if __name__ == "__main__":
    main()