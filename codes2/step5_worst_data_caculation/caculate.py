#!/usr/bin/env python
# coding: utf-8
"""
03_generate_extreme_scenario_refined.py (修复版)

【基于最不利原则的数据集构建 - 含名称映射 + 维度修复】
修复内容：
1. [Bug Fix] 强制移除 'band' 维度和坐标，解决 xr.concat 报错 "band not present in all datasets"。
2. 保留了去噪 (Median Filter) 和平滑 (Gaussian) 逻辑。
3. 保留了 Source Index 的名称映射 (Flag Meanings)。
"""

import os
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime
from scipy.ndimage import median_filter, gaussian_filter
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class Config:
    BASE_DIR = r"D:\dachuang"

    # 输入：预处理后的原始数据 (Raw)
    DIR_INPUT = os.path.join(BASE_DIR, r"processed1\clipped_v2")
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\final_product")
    OUTPUT_FILENAME = "precip_extreme_scenario_refined.nc"

    # 定义顺序 (对应的 ID 分别为 0, 1, 2, 3, 4, 5, 6)
    SOURCES_ORDER = ["radar", "dl", "wg", "ec"]

    FILES = {
        "radar": {"file": "rr_forecast_1h_clipped.nc", "var": "rr_precip"},
        "dl": {"file": "dl_forecast_clipped.nc", "var": "dl_precip"},
        "wg": {"file": "wg_forecast_1h_clipped.nc", "var": "wg_precip"},
        "ec": {"file": "ec_forecast_clipped.nc", "var": "ec_precip"},
    }

    TARGET_CRS = "EPSG:4490"

    # 物理一致性参数
    MEDIAN_FILTER_SIZE = 3
    GAUSSIAN_SIGMA = 0.8


os.makedirs(Config.DIR_OUTPUT, exist_ok=True)


def standardize_dims(ds):
    rename = {}
    if "x" in ds.dims: rename["x"] = "lon"
    if "y" in ds.dims: rename["y"] = "lat"
    if rename: ds = ds.rename(rename)
    return ds


def apply_spatial_filter(da, method="none"):
    """对单时刻、单成员进行空间滤波"""
    vals = da.values.copy()
    vals = np.nan_to_num(vals, 0.0)

    if method == "median":
        vals = median_filter(vals, size=Config.MEDIAN_FILTER_SIZE)
    elif method == "gaussian":
        vals = gaussian_filter(vals, sigma=Config.GAUSSIAN_SIGMA)

    return vals


def main():
    print("[START] 最不利原则构建 (含维度修复)...")

    # 1. 扫描公共时间
    print("  [1/5] 时间对齐...")
    datasets = []
    valid_sources = []
    common_times = None

    for src in Config.SOURCES_ORDER:
        info = Config.FILES[src]
        path = os.path.join(Config.DIR_INPUT, info["file"])
        if not os.path.exists(path): continue
        ds = xr.open_dataset(path)
        if common_times is None:
            common_times = ds.time.values
        else:
            common_times = np.intersect1d(common_times, ds.time.values)

    if common_times is None or len(common_times) == 0:
        print("    [FAIL] 无公共时间！");
        return
    print(f"    公共时间步: {len(common_times)}")

    # 2. 加载数据并做【预去噪】
    print(f"  [2/5] 加载数据并执行预去噪...")

    for src in Config.SOURCES_ORDER:
        info = Config.FILES[src]
        path = os.path.join(Config.DIR_INPUT, info["file"])
        if not os.path.exists(path): continue

        ds = xr.open_dataset(path)
        ds = standardize_dims(ds)
        da = ds[info["var"]].sel(time=common_times)

        # 【关键修复】清理 band 维度/坐标
        if "band" in da.coords:
            da = da.drop_vars("band")
        if "band" in da.dims:
            da = da.squeeze("band", drop=True)

        # 确保只有 (time, lat, lon) 三维
        # 如果还有 spatial_ref 这种标量坐标，也最好 drop 掉，防止 concat 冲突
        if "spatial_ref" in da.coords:
            da = da.drop_vars("spatial_ref")

        # 物理修正 I: 雷达去噪
        if "radar" in src or "dl" in src:
            cleaned_data = np.zeros_like(da.values)
            for t in tqdm(range(len(da.time)), desc=f"    去噪 {src}", leave=False):
                cleaned_data[t] = apply_spatial_filter(da.isel(time=t), method="median")
            da.values = cleaned_data

        da.name = "precip"
        datasets.append(da)
        valid_sources.append(src)

    # 3. 堆叠
    print("  [3/5] 数据堆叠...")
    # 此时所有 da 应该都是纯净的 (time, lat, lon)
    try:
        ds_stack = xr.concat(datasets, dim="member")
        ds_stack = ds_stack.assign_coords(member=valid_sources)
    except Exception as e:
        print(f"    [FAIL] 堆叠失败: {e}")
        print("    建议检查输入数据的维度是否完全一致。")
        return

    # 4. 计算极值
    print("  [4/5] 计算极值与后平滑...")

    # A. 原始最大值
    da_max_raw = ds_stack.max(dim="member")

    # 物理修正 II: 最终场平滑
    smoothed_max_vals = np.zeros_like(da_max_raw.values)
    for t in tqdm(range(len(da_max_raw.time)), desc="  后平滑"):
        smoothed_max_vals[t] = apply_spatial_filter(da_max_raw.isel(time=t), method="gaussian")

    da_max_refined = da_max_raw.copy(data=smoothed_max_vals)

    # B. 最小值与极差
    da_min = ds_stack.min(dim="member")
    da_range = da_max_raw - da_min

    # C. 来源追踪
    da_source_idx = ds_stack.argmax(dim="member")

    # 添加 Flag 属性
    flag_values = list(range(len(valid_sources)))
    flag_meanings = " ".join(valid_sources)

    da_source_idx.attrs = {
        "long_name": "Source of Maximum Value",
        "units": "1",
        "flag_values": np.array(flag_values, dtype='int8'),
        "flag_meanings": flag_meanings,
        "description": "Index mapping: " + str(dict(zip(flag_values, valid_sources)))
    }

    # 5. 封装
    print("  [5/5] 封装保存...")
    ds_out = xr.Dataset({
        "precip_max": da_max_refined,
        "precip_max_raw": da_max_raw,
        "precip_range": da_range,
        "source_index": da_source_idx
    })

    ds_out.rio.write_crs(Config.TARGET_CRS, inplace=True)

    ds_out.attrs["title"] = "Extreme Scenario Dataset (Refined)"
    ds_out.attrs["source_list"] = ", ".join(valid_sources)

    out_file = os.path.join(Config.DIR_OUTPUT, Config.OUTPUT_FILENAME)
    ds_out.to_netcdf(out_file)

    print(f"\n[OK] 物理一致性极端情景已生成: {out_file}")
    print(f"   [Source Index Mappings]:")
    for i, name in enumerate(valid_sources):
        print(f"    {i} -> {name}")


if __name__ == "__main__":
    main()