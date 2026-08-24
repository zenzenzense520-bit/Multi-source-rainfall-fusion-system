#!/usr/bin/env python
# coding: utf-8
"""
【最不利原则极值场景 - 来源追踪版】
功能：
1. 取 4 源逐像素最大值
2. 雷达/DL 中值滤波预去噪
3. Source Index 追踪每像素最大值来源
"""

import os
from utils.shared_functions import get_base_dir, standardize_dims
import numpy as np
import xarray as xr
import pandas as pd
from datetime import datetime
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

try:
    from cpp_core import neighborhood_median_2d
    _HAS_CPP = True
except ImportError:
    _HAS_CPP = False
    from scipy.ndimage import median_filter


class Config:
    BASE_DIR = get_base_dir()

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

    MEDIAN_FILTER_SIZE = 3


os.makedirs(Config.DIR_OUTPUT, exist_ok=True)


def apply_spatial_filter(da, method="none"):
    """对单时刻、单成员进行空间滤波"""
    vals = da.values.copy()
    vals = np.nan_to_num(vals, 0.0)

    if method == "median":
        if _HAS_CPP:
            vals = neighborhood_median_2d(
                da.values.astype(np.float32),
                size=Config.MEDIAN_FILTER_SIZE,
                fill=0.0,
            )
        else:
            vals = median_filter(vals, size=Config.MEDIAN_FILTER_SIZE)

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

    # 4. 计算极值与来源追踪
    print("  [4/5] 计算极值与来源追踪...")

    da_max = ds_stack.max(dim="member")

    da_min = ds_stack.min(dim="member")
    da_range = da_max - da_min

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
        "precip_max": da_max,
        "precip_max_raw": da_max,
        "precip_range": da_range,
        "source_index": da_source_idx
    })

    ds_out.rio.write_crs(Config.TARGET_CRS, inplace=True)

    ds_out.attrs.update({
        "title": "Extreme Scenario Dataset (Refined)",
        "project": "Multi-source Precipitation Fusion System",
        "version": "1.3.0",
        "source_list": ", ".join(valid_sources),
        "Conventions": "CF-1.8",
        "date_created": datetime.now().isoformat(timespec="seconds"),
        "processing_stage": "worst_case",
    })

    out_file = os.path.join(Config.DIR_OUTPUT, Config.OUTPUT_FILENAME)
    ds_out.to_netcdf(out_file)

    print(f"\n[OK] 物理一致性极端情景已生成: {out_file}")
    print(f"   [Source Index Mappings]:")
    for i, name in enumerate(valid_sources):
        print(f"    {i} -> {name}")


if __name__ == "__main__":
    main()