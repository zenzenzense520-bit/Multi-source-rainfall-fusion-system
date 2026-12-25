#!/usr/bin/env python
# coding: utf-8
"""
radar_preprocess.py

雷达产品按 issueTime / validTime / leadMinutes 规则筛选候选文件，
并按 5 分钟有效时次去重、按小时聚合，避免重复起报以及缺失时次被默认为零。
每个输入文件的解析、读取和筛选结果写入雷达审计 CSV。
"""

import os
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import rioxarray
import xarray as xr
from concurrent.futures import ProcessPoolExecutor, as_completed
from rasterio.enums import Resampling
from tqdm import tqdm

import config

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.quality_gate import append_ds_to_nc_with_gate
from utils.logger import setup_logger
from utils.shared_functions import calculate_accuracy, load_station_data
from utils.state_tracker import get_existing_times

warnings.filterwarnings("ignore")

VAR_NAME_OUT = "rr_precip"
MAX_WORKERS = config.MAX_WORKERS


def parse_radar_filename(fname: str):
    """解析雷达文件名中的 issueTime / validTime / leadMinutes."""
    match = re.search(r"_(\d{12})_(\d{12})_5M_([+-]\d{3})\.", fname)
    if match:
        issue_t = pd.to_datetime(match.group(1), format="%Y%m%d%H%M")
        valid_t = pd.to_datetime(match.group(2), format="%Y%m%d%H%M")
        lead_minutes = int(match.group(3))
        return issue_t, valid_t, lead_minutes

    matches = re.findall(r"(\d{12})", fname)
    if len(matches) >= 2:
        issue_t = pd.to_datetime(matches[0], format="%Y%m%d%H%M")
        valid_t = pd.to_datetime(matches[1], format="%Y%m%d%H%M")
        lead_minutes = int((valid_t - issue_t).total_seconds() // 60)
        return issue_t, valid_t, lead_minutes
    return None, None, None


def process_single_radar_raw(file_path, template_path, target_crs):
    """读取单张雷达 TIF，并返回带时间元数据的重投影结果."""
    ds_tmpl = None
    da = None
    issue_t = valid_t = lead_minutes = None
    try:
        fname = os.path.basename(file_path)
        issue_t, valid_t, lead_minutes = parse_radar_filename(fname)
        if issue_t is None or valid_t is None:
            return {
                "status": "parse_error",
                "path": file_path,
                "error": "文件名中未解析到 issueTime 和 validTime",
            }

        try:
            ds_tmpl = xr.open_dataset(template_path, engine="h5netcdf")
        except Exception:
            ds_tmpl = xr.open_dataset(template_path)
        tmpl_da = ds_tmpl["template_grid"]
        if not tmpl_da.rio.crs:
            tmpl_da = tmpl_da.rio.write_crs(target_crs)

        da = rioxarray.open_rasterio(file_path, masked=True).squeeze()
        if da.rio.crs is None:
            da = da.rio.write_crs(target_crs)

        rename_src = {}
        if "lon" in da.dims:
            rename_src["lon"] = "x"
        if "lat" in da.dims:
            rename_src["lat"] = "y"
        if rename_src:
            da = da.rename(rename_src)

        da_match = da.rio.reproject_match(tmpl_da, resampling=Resampling.nearest)
        da_match.values[da_match.values == -99999] = np.nan
        val = np.nan_to_num(da_match.values, nan=0.0).astype(np.float32, copy=False)
        return {
            "status": "processed",
            "issue_time": issue_t,
            "valid_time": valid_t,
            "lead_minutes": lead_minutes,
            "array": val,
            "path": file_path,
        }
    except Exception as exc:
        return {
            "status": "read_error",
            "path": file_path,
            "issue_time": issue_t,
            "valid_time": valid_t,
            "lead_minutes": lead_minutes,
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if da is not None:
            da.close()
        if ds_tmpl is not None:
            ds_tmpl.close()


def scan_files(root_dir):
    root = Path(root_dir)
    print(f"[SCAN] 扫描 RR 目录: {root}")
    files = sorted(p for p in root.rglob("*.tif") if "RR_FOR_BJ" in p.name)
    print(f"       找到文件数: {len(files)}")
    return [str(p) for p in files]


def select_best_radar_for_valid_time(candidates):
    """对同一 validTime 的候选起报版本做去重：只保留 issueTime <= validTime 的最新版本。"""
    if not candidates:
        return None
    usable = [c for c in candidates if c["issue_time"] <= c["valid_time"]]
    if not usable:
        return None
    return max(usable, key=lambda item: item["issue_time"])


def aggregate_hourly_radar(selected_by_valid):
    """按 5 分钟 validTime 聚合到整点小时：要求完整 12 个 5 分钟时次，缺失时次保留缺测。"""
    hourly_slots = defaultdict(dict)
    for valid_t, item in selected_by_valid.items():
        h_key = valid_t.floor("1h")
        hourly_slots[h_key][valid_t] = item

    hourly_arrays = {}
    for h_key, slot_map in sorted(hourly_slots.items()):
        expected_slots = pd.date_range(
            h_key,
            h_key + pd.Timedelta(hours=1) - pd.Timedelta(minutes=5),
            freq="5min",
        )
        if set(slot_map.keys()) != set(expected_slots):
            continue

        acc = slot_map[expected_slots[0]]["array"].astype(np.float32, copy=True)
        for valid_t in expected_slots[1:]:
            arr = slot_map[valid_t]["array"]
            acc = acc + arr
        hourly_arrays[h_key] = acc
    return hourly_arrays


def build_radar_audit_records(processing_results, selected_by_valid, complete_hours):
    selected_paths = {item["path"] for item in selected_by_valid.values()}
    selected_times = set(selected_by_valid)
    audit_records = []
    for result in processing_results:
        status = result["status"]
        row = {
            "path": result["path"],
            "issue_time": result.get("issue_time"),
            "valid_time": result.get("valid_time"),
            "lead_minutes": result.get("lead_minutes"),
            "status": status,
            "error": result.get("error"),
            "missing_hour_slots": None,
        }
        if status == "processed":
            valid_t = result["valid_time"]
            if result["path"] in selected_paths:
                hour = valid_t.floor("1h")
                row["status"] = "selected_complete_hour"
                if hour not in complete_hours:
                    row["status"] = "selected_hour_incomplete"
                    expected = pd.date_range(
                        hour,
                        hour + pd.Timedelta(hours=1) - pd.Timedelta(minutes=5),
                        freq="5min",
                    )
                    hour_times = {
                        time for time in selected_times if time.floor("1h") == hour
                    }
                    missing = sorted(set(expected) - hour_times)
                    row["missing_hour_slots"] = ";".join(
                        time.strftime("%Y-%m-%d %H:%M") for time in missing
                    )
            elif result["issue_time"] > valid_t:
                row["status"] = "future_issue"
            else:
                row["status"] = "superseded_issue"
        audit_records.append(row)
    return audit_records


def main():
    if __name__ != "__main__":
        return

    setup_logger()

    if not os.path.exists(config.MASTER_TEMPLATE_PATH):
        raise FileNotFoundError("未找到标准模板！")

    try:
        ds_tmpl_master = xr.open_dataset(config.MASTER_TEMPLATE_PATH, engine="h5netcdf")
    except Exception:
        ds_tmpl_master = xr.open_dataset(config.MASTER_TEMPLATE_PATH)
    grid_coords = ds_tmpl_master["template_grid"].coords
    grid_dims = ds_tmpl_master["template_grid"].dims
    ds_tmpl_master.close()

    file_list = scan_files(config.DIR_RADAR)
    if not file_list:
        return

    valid_candidates = defaultdict(list)
    processing_results = []
    print(f"\n[Turbo] 启动极速处理 (核心数: {MAX_WORKERS})...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(
                process_single_radar_raw,
                fp,
                config.MASTER_TEMPLATE_PATH,
                config.TARGET_CRS,
            ): fp
            for fp in file_list
        }
        for future in tqdm(as_completed(futures), total=len(file_list), desc="  Radar 处理"):
            file_path = futures[future]
            try:
                res = future.result()
            except Exception as exc:
                res = {
                    "status": "worker_error",
                    "path": file_path,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            processing_results.append(res)
            if res["status"] == "processed":
                valid_candidates[res["valid_time"]].append(res)

    selected_by_valid = {}
    for valid_t, candidates in sorted(valid_candidates.items()):
        best = select_best_radar_for_valid_time(candidates)
        if best is not None:
            selected_by_valid[valid_t] = best

    hourly_arrays = aggregate_hourly_radar(selected_by_valid)
    audit_records = build_radar_audit_records(
        processing_results, selected_by_valid, set(hourly_arrays)
    )
    audit_path = os.path.join(config.OUT_DIR_NC, "radar_preprocess_audit.csv")
    pd.DataFrame(audit_records).to_csv(audit_path, index=False, encoding="utf-8-sig")
    status_counts = Counter(row["status"] for row in audit_records)
    print(f"[RADAR] 审计清单已写入: {audit_path}")
    print(f"[RADAR] 文件处理状态: {dict(status_counts)}")
    if not hourly_arrays:
        print("[RADAR] 没有满足 12 个 5 分钟时次的完整小时，跳过输出。")
        return

    out_path = os.path.join(config.OUT_DIR_NC, "rr_forecast_1h_clipped.nc")
    existing_times = get_existing_times(out_path)

    print(f"\n[DONE] 处理完毕。打包 NetCDF...")
    aggregated_list = []
    for h_time in sorted(hourly_arrays.keys()):
        if h_time in existing_times:
            continue
        da_h = xr.DataArray(hourly_arrays[h_time], coords=grid_coords, dims=grid_dims).expand_dims(time=[h_time])
        da_h.name = VAR_NAME_OUT
        aggregated_list.append(da_h)

    if not aggregated_list:
        return

    ds_merged = xr.concat(aggregated_list, dim="time").sortby("time").to_dataset()
    ds_merged = ds_merged.rio.write_crs(config.TARGET_CRS)

    append_ds_to_nc_with_gate(ds_merged, out_path)
    print(f"✅ 增量保存成功: {out_path}")

    df_stn = load_station_data(config.STATION_PATH)
    if df_stn is not None:
        calculate_accuracy(ds_merged, df_stn, VAR_NAME_OUT)

    del hourly_arrays, aggregated_list
    ds_merged.close()


if __name__ == "__main__":
    main()
