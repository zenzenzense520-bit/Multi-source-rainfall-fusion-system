#!/usr/bin/env python
# coding: utf-8
"""
predict_best.py (最终拼图版)
功能：
1. 读取各行政区最优 BMA 组合配置 (bma_combinatorial_results.csv)。
2. 读取所需的 PDF 校正后 NC 文件。
3. 逐行政区进行加权融合 (Mosaic)。
4. 对行政区边界进行平滑处理。
5. 输出最终融合产品。
"""
import os
from datetime import datetime
from utils.shared_functions import get_base_dir
import ast
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
class Config:
    BASE_DIR = get_base_dir()

    # [输入] 训练结果 CSV (来自上一步)
    PATH_RESULT_CSV = os.path.join(BASE_DIR, r"processed1\BMA\bma_combinatorial_results.csv")

    # [输入] PDF 校正后的数据目录 (和 01 脚本一致)
    DIR_INPUT = os.path.join(BASE_DIR, r"processed1\PDF\final_nc")

    # [输入] 行政区 SHP
    PATH_SHP = os.path.join(BASE_DIR, r"DATA\shp\beijing_district_cgcs2000.shp")

    # [输出] 最终融合结果
    PATH_OUTPUT_NC = os.path.join(BASE_DIR, r"processed1\final_product\precip_bma_final.nc")

    # 源映射 (必须和 PDF.py 输出的变量名一致)
    SOURCES = {
        "radar": {"file": "radar_final.nc", "var": "radar_final"},
        "dl": {"file": "dl_final.nc", "var": "dl_final"},
        "wg": {"file": "wg_final.nc", "var": "wg_final"},
        "ec": {"file": "ec_final.nc", "var": "ec_final"},
    }

    TARGET_CRS = "EPSG:4490"


os.makedirs(os.path.dirname(Config.PATH_OUTPUT_NC), exist_ok=True)


# ================= 工具函数 =================

def load_best_configs(csv_path):
    """从 CSV 中提取每个区 RMSE 最小的组合"""
    print(f"  [Config] 读取最优策略: {os.path.basename(csv_path)}")
    df = pd.read_csv(csv_path)

    # 按 District 分组，取 RMSE 最小的行
    df.sort_values(by=["District", "RMSE"], inplace=True)
    best_df = df.groupby("District").first().reset_index()

    configs = {}
    for _, row in best_df.iterrows():
        dist = row["District"]
        # 解析组合名 "radar+ec" -> ["radar", "ec"]
        combo = row["Combination"].split("+")
        # 解析权重字符串 "[0.1, 0.9]" -> [0.1, 0.9]
        weights = ast.literal_eval(row["Weights"])

        configs[dist] = {
            "sources": combo,
            "weights": weights
        }
    return configs


def create_district_mask(ds_template, shp_path):
    """创建行政区掩膜 (Rasterize)"""
    print("  [Mask] 创建行政区掩膜...")
    gdf = gpd.read_file(shp_path).to_crs(Config.TARGET_CRS)

    # 查找 Name 列
    name_col = "Name"
    for c in gdf.columns:
        if "name" in c.lower(): name_col = c; break

    # 给每个区编个号 ID
    dist_names = gdf[name_col].unique()
    name_to_id = {name: i + 1 for i, name in enumerate(dist_names)}
    id_to_name = {i + 1: name for i, name in enumerate(dist_names)}

    gdf["dist_id"] = gdf[name_col].map(name_to_id)

    # Rasterize using rasterio
    from rasterio.features import rasterize

    # 获取 transform 和 shape
    # 注意：rioxarray 的 transform 有时需要手动构造
    width = ds_template.rio.width
    height = ds_template.rio.height
    transform = ds_template.rio.transform()

    shapes = ((geom, val) for geom, val in zip(gdf.geometry, gdf["dist_id"]))

    # out_shape = (height, width)
    mask_id = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype='uint8')

    return mask_id, id_to_name


# ================= 主流程 =================

def main():
    print("[启动] BMA 最优融合拼图...")

    # 1. 加载配置
    best_configs = load_best_configs(Config.PATH_RESULT_CSV)
    print(f"    覆盖行政区数: {len(best_configs)}")

    # 2. 准备所有源数据 (Lazy Load)
    # 只需要加载被选中的源
    used_sources = set()
    for cfg in best_configs.values():
        used_sources.update(cfg["sources"])

    print(f"  [Data] 加载源数据 ({len(used_sources)} 个)...")
    common_times = None
    source_ds = {}

    for src in used_sources:
        fname = Config.SOURCES[src]["file"]
        path = os.path.join(Config.DIR_INPUT, fname)

        if not os.path.exists(path):
            print(f"    [ERROR] 致命错误：找不到文件 {path}")
            return

        ds = xr.open_dataset(path)
        # 维度统一
        if "x" in ds.dims: ds = ds.rename({"x": "lon", "y": "lat"})
        var = Config.SOURCES[src]["var"]

        # 记录时间交集
        if common_times is None:
            common_times = ds.time.values
        else:
            common_times = np.intersect1d(common_times, ds.time.values)

        source_ds[src] = ds[var]

    print(f"    公共时间步: {len(common_times)}")
    if len(common_times) == 0:
        print("    [ERROR] 没有公共时间，无法融合！")
        return

    # 3. 创建行政区掩膜
    # 使用任意一个源做模板
    template_da = list(source_ds.values())[0]
    # 确保模板有 CRS
    if template_da.rio.crs is None:
        template_da.rio.write_crs(Config.TARGET_CRS, inplace=True)

    mask_id, id_to_name = create_district_mask(template_da, Config.PATH_SHP)

    # 4. 逐行政区融合
    # 初始化输出数组 [Time, Lat, Lon]
    shape = (len(common_times), mask_id.shape[0], mask_id.shape[1])
    final_grid = np.zeros(shape, dtype=np.float32)

    print("  [Fusion] 开始拼图...")

    for dist_id, dist_name in id_to_name.items():
        if dist_name not in best_configs:
            print(f"    [WARN] 未找到配置: {dist_name} (跳过)")
            continue

        cfg = best_configs[dist_name]
        srcs = cfg["sources"]
        weights = cfg["weights"]

        # print(f"    -> {dist_name}: {srcs}")

        # 提取该区掩膜 (2D boolean)
        region_mask = (mask_id == dist_id)
        if not np.any(region_mask): continue

        # 计算加权平均
        # region_vals shape: [Time, N_pixels]
        region_vals = np.zeros((len(common_times), region_mask.sum()), dtype=np.float32)

        for src, w in zip(srcs, weights):
            da = source_ds[src].sel(time=common_times)
            # 提取该区的所有像素值 [Time, N_pixels]
            # Advanced indexing: da.values[:, region_mask]
            # 注意: da.values 是 [Time, Y, X]
            vals = da.values[:, region_mask]

            # 填补 NaN
            vals = np.nan_to_num(vals, 0.0)
            region_vals += vals * w

        # 填回大数组 (逐时间步赋值，稳健)
        for t in range(len(common_times)):
            final_grid[t][region_mask] = region_vals[t]

    # 5. 边界平滑 (消除拼缝)
    print("  [Smooth] 执行边界平滑 (Sigma=0.5)...")
    for t in tqdm(range(len(common_times)), desc="  平滑"):
        final_grid[t] = gaussian_filter(final_grid[t], sigma=0.5)

    # 6. 保存结果
    print("  [Save] 保存最终 NC...")
    da_final = xr.DataArray(
        final_grid,
        coords={
            "time": common_times,
            "lat": template_da.lat,
            "lon": template_da.lon
        },
        dims=("time", "lat", "lon"),
        name="precip_bma",
        attrs={
            "description": "BMA Multi-Source Fusion (District-based Optimal Combination)",
            "units": "mm/h"
        }
    )

    ds_final = da_final.to_dataset()
    ds_final.attrs.update({
        "title": "BMA Multi-Source Precipitation Fusion (District-based)",
        "project": "Multi-source Precipitation Fusion System",
        "version": "1.3.0",
        "Conventions": "CF-1.8",
        "date_created": datetime.now().isoformat(timespec="seconds"),
        "processing_stage": "bma_fusion",
    })
    ds_final.rio.write_crs(Config.TARGET_CRS, inplace=True)
    ds_final.to_netcdf(Config.PATH_OUTPUT_NC)

    print(f"\n[完成] 任务完成！最终融合产品已生成: \n   {Config.PATH_OUTPUT_NC}")


if __name__ == "__main__":
    main()