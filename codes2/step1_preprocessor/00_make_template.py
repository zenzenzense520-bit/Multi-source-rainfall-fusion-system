# 00_make_template.py
import sys
import numpy as np
import pandas as pd
import rioxarray
import geopandas as gpd
from pathlib import Path
import os
import config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import setup_logger


def create_master_template():
    setup_logger()
    print("[INIT] 正在基于雷达数据创建标准网格模板...")

    # 1. 找一个雷达文件（按优先级依次尝试已有数据源）
    src_dirs = [
        ("雷达", config.DIR_RADAR),
        ("EC", config.DIR_EC),
        ("睿思", config.DIR_RUISI),
    ]
    files = []
    src_name = ""
    for name, d in src_dirs:
        p = Path(d)
        if p.exists():
            files = list(p.rglob("*.tif"))
            if files:
                src_name = name
                break
    if not files:
        raise FileNotFoundError("所有数据源均未找到 .tif 文件！请检查 DATA/compressed/ 下的数据")

    sample_file = files[0]
    print(f"       使用源: {src_name}, 样本: {sample_file.name}")

    # 2. 读取数据 (挤压掉 band 维度)
    da = rioxarray.open_rasterio(sample_file, masked=True).squeeze()

    # 3. 【核心修复】强制规范化维度名为 x, y，以便进行裁剪
    # 检查当前维度名，如果是 lon/lat，先改回 x/y
    rename_for_clip = {}
    if "lon" in da.dims: rename_for_clip["lon"] = "x"
    if "lat" in da.dims: rename_for_clip["lat"] = "y"
    # 如果已经是 x, y 就不动；如果是其他名字这里可能需要视情况调整，但通常 TIF 读出来是 x/y 或 lon/lat
    if rename_for_clip:
        da = da.rename(rename_for_clip)

    # 显式指定空间维度 (这一步是解决 "y dimension not found" 的关键)
    da = da.rio.set_spatial_dims(x_dim="x", y_dim="y")

    # 确保有坐标系
    if da.rio.crs is None:
        da = da.rio.write_crs(config.TARGET_CRS)

    # 4. 读取 SHP 并裁剪
    print(f"       正在读取 SHP: {config.SHP_PATH}")  # 注意：这里使用 config.SHP_PATH，请确保 config.py 里变量名一致
    # 如果你的 config.py 里叫 DIR_SHP，请在这里改为 config.DIR_SHP
    # 根据报错日志，你的 config 应该是对的，因为已经读到了文件

    gdf = gpd.read_file(config.SHP_PATH).to_crs(da.rio.crs)

    try:
        # 执行裁剪
        da_clip = da.rio.clip(gdf.geometry, gdf.crs, drop=True)
    except Exception as e:
        print(f"[FATAL ERROR] 裁剪失败: {e}")
        print(f"       当前维度: {da.dims}")
        print(f"       CRS: {da.rio.crs}")
        return

    # 5. 【收尾】将裁剪后的结果改名为 lon/lat (为了符合后续脚本的习惯)
    rename_final = {}
    if "x" in da_clip.dims: rename_final["x"] = "lon"
    if "y" in da_clip.dims: rename_final["y"] = "lat"
    if rename_final:
        da_clip = da_clip.rename(rename_final)

    # 6. 保存空模板
    ds_template = da_clip.to_dataset(name="template_grid")
    if "time" in ds_template.coords:
        ds_template = ds_template.drop_vars("time")

    os.makedirs(os.path.dirname(config.MASTER_TEMPLATE_PATH), exist_ok=True)

    # 添加元数据
    ds_template.attrs = {
        "title": "Beijing 1km Grid Template (EPSG:4490)",
        "description": "Standard grid template for multi-source precipitation fusion reprojection",
        "crs": "EPSG:4490 (CGCS2000)",
        "nx": da_clip.sizes.get("lon", 0),
        "ny": da_clip.sizes.get("lat", 0),
        "dx": float(np.diff(da_clip.lon.values[:2])[0]) if "lon" in da_clip.coords and da_clip.sizes.get("lon", 0) > 1 else 0,
        "dy": float(np.diff(da_clip.lat.values[:2])[0]) if "lat" in da_clip.coords and da_clip.sizes.get("lat", 0) > 1 else 0,
        "Conventions": "CF-1.8",
        "date_created": str(pd.Timestamp.now()),
    }
    tmp = os.path.join(os.environ.get("TEMP", "/tmp"), "grid_template_radar.nc")
    try:
        ds_template.to_netcdf(tmp, engine="h5netcdf")
    except Exception:
        ds_template.to_netcdf(tmp)
    import shutil
    shutil.copy2(tmp, config.MASTER_TEMPLATE_PATH)
    os.remove(tmp)

    sizes = ds_template.sizes
    print(f"✅ 标准模板已生成: {config.MASTER_TEMPLATE_PATH}")
    print(f"   网格尺寸: {sizes['lon']} x {sizes['lat']}")
    print(f"   分辨率: {da_clip.rio.resolution()}")


if __name__ == "__main__":
    create_master_template()