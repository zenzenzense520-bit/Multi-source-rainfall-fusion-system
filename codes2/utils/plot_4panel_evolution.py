#!/usr/bin/env python
# coding: utf-8
"""
plot_4panel_evolution.py (SHP裁剪版)

功能：生成 1行4列 的 GIF，展示数据演变。
改进：
1. 使用 SHP 文件对每一帧数据进行【实时裁剪】，只显示北京行政区范围。
2. 边界外显示为白色 (NaN)。
3. 叠加行政区边界线。
"""
import warnings

# 只过滤特定的弃用警告
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="pkg_resources is deprecated as an API"
)

# 或者过滤所有来自 setuptools 的弃用警告
warnings.filterwarnings(
    "ignore",
    module="pkg_resources"
)
import os
import sys
import io
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "codes2"))
from utils.shared_functions import get_base_dir
import geopandas as gpd
import rioxarray
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from shapely.geometry import mapping

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class Config:
    BASE_DIR = get_base_dir()
    OUT_GIF = os.path.join(BASE_DIR, r"processed1\vis_output\evolution_4panel_clipped.gif")

    # 必须要有 SHP 文件路径
    PATH_SHP = os.path.join(BASE_DIR, r"DATA\shp\beijing_district_cgcs2000.shp")

    # 定义 4 个面板
    PRODUCTS = [
        {
            "title": "① 原始雷达 (Raw)",
            "path": os.path.join(BASE_DIR, r"processed1\clipped_v2\rr_forecast_1h_clipped.nc"),
            "var": "rr_precip"
        },
        {
            "title": "② VGLM 地形修正",
            "path": os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc\radar_vglm.nc"),
            "var": "rr_precip_vglm"
        },
        {
            "title": "③ BMA 融合产品",
            "path": os.path.join(BASE_DIR, r"processed1\final_product\precip_bma_final.nc"),
            "var": "precip_bma"
        },
        {
            "title": "④ 最不利情景 (风险上限)",
            "path": os.path.join(BASE_DIR, r"processed1\final_product\precip_extreme_scenario_refined.nc"),
            "var": "precip_max"
        }
    ]

    FRAME_STEP = 1
    GIF_DURATION = 1.0
    PCTL_VMAX = 98
    TARGET_CRS = "EPSG:4490"


os.makedirs(os.path.dirname(Config.OUT_GIF), exist_ok=True)


def ensure_lon_lat(ds):
    rename = {}
    if "x" in ds.dims: rename["x"] = "lon"
    if "y" in ds.dims: rename["y"] = "lat"
    if rename: ds = ds.rename(rename)
    return ds


def clip_by_shp(da, gdf):
    """利用 Geopandas 对 DataArray 进行裁剪"""
    # 确保 CRS 一致
    if da.rio.crs is None:
        da = da.rio.write_crs(Config.TARGET_CRS)

    # 转换维度名以配合 rioxarray
    # rioxarray clip 需要 x, y
    da_xy = da.rename({"lon": "x", "lat": "y"})

    try:
        # 执行裁剪 (all_touched=True 保证边缘网格不丢失)
        clipped = da_xy.rio.clip(gdf.geometry.apply(mapping), gdf.crs, drop=False, all_touched=True)
        # 转回 lon/lat
        return clipped.rename({"x": "lon", "y": "lat"})
    except Exception as e:
        print(f"Warning: Clip failed ({e}), returning original.")
        return da


def main():
    print("🚀 开始生成演变对比图 (SHP裁剪版)...")

    # 1. 加载 SHP
    print("  [Data] 加载行政区边界...")
    gdf_shp = gpd.read_file(Config.PATH_SHP).to_crs(Config.TARGET_CRS)

    # 2. 加载数据并寻找公共时间
    print("  [Data] 加载数据并对齐时间...")
    datasets = []
    common_times = None

    for cfg in Config.PRODUCTS:
        if not os.path.exists(cfg["path"]):
            print(f"    ❌ 文件缺失: {cfg['path']}");
            return

        ds = xr.open_dataset(cfg["path"])
        ds = ensure_lon_lat(ds)
        da = ds[cfg["var"]]

        if common_times is None:
            common_times = da.time.values
        else:
            common_times = np.intersect1d(common_times, da.time.values)

        datasets.append(da)

    print(f"    公共时间步: {len(common_times)} 个")
    if len(common_times) == 0: return

    # 3. 提取数据并做 SHP 裁剪 (Pre-Clip to Memory)
    print("  [Calc] 预加载并裁剪数据 (这可能需要一点时间)...")
    aligned_vals = []
    plot_times = common_times[::Config.FRAME_STEP]

    for da in datasets:
        # 截取时间
        sub_da = da.sel(time=plot_times)

        # 【核心步骤】按 SHP 裁剪 (将外部设为 NaN)
        # 注意：这里是对整个时间序列做裁剪，效率较高
        clipped_da = clip_by_shp(sub_da, gdf_shp)

        # 载入内存
        vals = clipped_da.values
        aligned_vals.append(vals)

        # 更新坐标 (因为裁剪可能改变了范围，虽然这里 drop=False 不会变)
        # 我们假设所有数据格点是一致的，取最后一个的坐标用于绘图
        lons = clipped_da.lon.values
        lats = clipped_da.lat.values

    # 4. 计算统一色标
    print("  [Calc] 计算统一色标...")
    # 忽略 NaN 计算分位数
    all_data_flat = np.concatenate([v.ravel() for v in aligned_vals])
    # 移除 NaN
    valid_data = all_data_flat[~np.isnan(all_data_flat)]

    if len(valid_data) > 0:
        vmax = np.percentile(valid_data, Config.PCTL_VMAX)
        vmax = max(vmax, 5.0)
    else:
        vmax = 10.0

    vmin = 0.0
    print(f"    色标范围: {vmin} ~ {vmax:.2f} mm/h")

    # 5. 绘图循环
    print("  [Plot] 开始渲染帧...")
    frames = []

    for t_idx, t in enumerate(plot_times):
        print(f"    Frame {t_idx + 1}/{len(plot_times)}: {str(t)[:16]}", end="\r")

        fig, axes = plt.subplots(1, 4, figsize=(20, 5), constrained_layout=True)

        time_str = pd.to_datetime(t).strftime("%Y-%m-%d %H:%M")
        fig.suptitle(f"降水融合全流程演变对比  {time_str}", fontsize=18, fontweight='bold')

        im = None
        for i, (cfg, data_arr) in enumerate(zip(Config.PRODUCTS, aligned_vals)):
            ax = axes[i]
            val_t = data_arr[t_idx]  # [Lat, Lon]

            # 绘图 (pcolormesh 支持 NaN 透明显示)
            # 使用 'jet' 并且 set_bad='white' 让 NaN 变白
            cmap = plt.cm.jet
            cmap.set_bad('white', 1.0)  # 或者 'none' 透明

            im = ax.pcolormesh(lons, lats, val_t,
                               vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')

            # 叠加 SHP 边界 (黑色轮廓)
            gdf_shp.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=0.8)

            # 装饰
            ax.set_title(cfg["title"], fontsize=14)
            ax.set_aspect('equal')

            # 设置显示范围为 SHP 边界 (Zoom in)
            minx, miny, maxx, maxy = gdf_shp.total_bounds
            ax.set_xlim(minx - 0.05, maxx + 0.05)
            ax.set_ylim(miny - 0.05, maxy + 0.05)

            if i == 0:
                ax.set_ylabel("Latitude")
            else:
                ax.set_yticks([])

            ax.set_xlabel("Longitude")

        # 添加 Colorbar
        cbar = fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.02, pad=0.02)
        cbar.set_label("Precipitation (mm/h)", fontsize=12)

        # 保存帧
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, facecolor='white')
        plt.close(fig)
        buf.seek(0)
        frames.append(imageio.imread(buf))

    # 6. 保存
    print("\n  [Save] 保存 GIF/MP4...")
    imageio.mimsave(Config.OUT_GIF, frames, duration=Config.GIF_DURATION, loop=0)
    print(f"    ✅ GIF 已保存: {Config.OUT_GIF}")

    mp4_path = Config.OUT_GIF.replace(".gif", ".mp4")
    try:
        imageio.mimsave(mp4_path, frames, fps=1 / Config.GIF_DURATION, quality=8, macro_block_size=None)
        print(f"    ✅ MP4 已保存: {mp4_path}")
    except:
        pass


if __name__ == "__main__":
    main()