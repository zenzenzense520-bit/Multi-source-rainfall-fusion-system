#!/usr/bin/env python
# coding: utf-8
"""
evaluate_lag_unified.py

【双源诊断】同时对 睿思(Ruisi) 和 水利部短期(DL) 进行点对点滞后扫描。
功能：
1. 读取站点观测数据。
2. 依次读取 Ruisi 和 DL 的原始 TIF。
3. 暴力测试 -6h 到 +6h 的时间平移。
4. 输出各自的最佳修正方案。
"""

import os
import re
import pandas as pd
import numpy as np
import xarray as xr
import rioxarray
import geopandas as gpd
from pathlib import Path
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# ================= 配置区 =================

STATION_XLSX = r"D:\大创\DATA\卢亚静-257气象.xlsx"

# 定义要诊断的数据源列表
SOURCES = [
    {
        "name": "Ruisi",
        "root": r"D:\大创\DATA\compressed\睿思722-801数据",
        "pattern": "RS_FOR_BJ_FMP_*1H_*.tif"
    },
    {
        "name": "DL",
        "root": r"D:\大创\DATA\compressed\水利部722801weather",
        "pattern": "DL_FOR_BJ_SNP_*1H_*.tif"
    }
]


# ==========================================

def parse_time_from_filename(fname):
    # 提取第二个12位数字作为有效时间
    matches = re.findall(r"(\d{12})", os.path.basename(fname))
    if len(matches) >= 2:
        return pd.to_datetime(matches[1], format="%Y%m%d%H%M")
    return None


def load_station_data(path):
    print(f"[DATA] 读取站点: {path}")
    try:
        df = pd.read_excel(path)
        df.columns = [str(c).strip() for c in df.columns]

        # 提取元数据
        meta = df.iloc[:, :4].copy()
        meta.columns = ["sid", "name", "lon", "lat"]

        # 提取时序
        id_vars = df.columns[:4]
        time_cols = df.columns[4:]
        df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")

        # 【关键修复】重命名 sid 列
        original_sid_col = df.columns[0]
        df_long.rename(columns={original_sid_col: "sid"}, inplace=True)

        df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
        df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
        df_long = df_long.dropna(subset=["time", "obs"])

        print(f"       有效观测记录: {len(df_long)}")
        return meta, df_long[["sid", "time", "obs"]]
    except Exception as e:
        print(f"[ERROR] 站点读取失败: {e}")
        return None, None


def process_source(source_cfg, station_meta, df_obs):
    name = source_cfg["name"]
    root = source_cfg["root"]
    pattern = source_cfg["pattern"]

    print(f"\n{'-' * 20} 正在诊断: {name} {'-' * 20}")
    print(f"扫描目录: {root}")
    files = sorted(list(Path(root).rglob(pattern)))
    print(f"找到 {len(files)} 个文件。")

    if not files:
        print(f"[WARN] 未找到 {name} 的文件，跳过。")
        return

    # 1. 提取预报值
    # 限制处理文件数 (前200个足够看清趋势，全量跑太慢)
    process_files = files[:]
    print(f"正在提取前 {len(process_files)} 个文件的站点值...")

    # 建立坐标系投影
    try:
        sample = rioxarray.open_rasterio(process_files[0])
        if sample.rio.crs is None:
            sample.rio.write_crs("EPSG:4490", inplace=True)  # 默认4490或4326

        gdf_stn = gpd.GeoDataFrame(
            station_meta,
            geometry=gpd.points_from_xy(station_meta.lon, station_meta.lat),
            crs="EPSG:4326"
        )
        stn_proj = gdf_stn.to_crs(sample.rio.crs)
        tgt_x = xr.DataArray(stn_proj.geometry.x, dims="sid")
        tgt_y = xr.DataArray(stn_proj.geometry.y, dims="sid")
        stn_ids = station_meta["sid"].values
    except Exception as e:
        print(f"[ERROR] 坐标系初始化失败: {e}")
        return

    extracted_data = []
    for f in tqdm(process_files, desc=f"提取 {name}"):
        valid_time = parse_time_from_filename(f.name)
        if valid_time is None: continue

        try:
            da = rioxarray.open_rasterio(f, masked=True)
            if "band" in da.dims: da = da.squeeze("band", drop=True)
            vals = da.sel(x=tgt_x, y=tgt_y, method="nearest").values

            tmp_df = pd.DataFrame({
                "sid": stn_ids,
                "time": valid_time,
                "pred": vals
            })
            extracted_data.append(tmp_df)
        except:
            continue

    if not extracted_data:
        print("[WARN] 提取结果为空。")
        return

    df_pred = pd.concat(extracted_data, ignore_index=True)

    # 2. 滞后扫描
    print(f"开始滞后扫描 ({name})...")
    results = []
    lags = range(-6, 7)  # -6 到 +6 小时

    for lag in lags:
        df_p_shifted = df_pred.copy()
        # 施加偏移：修正时间 = 原时间 + lag
        df_p_shifted["time"] = df_p_shifted["time"] + pd.Timedelta(hours=lag)

        merged = pd.merge(df_obs, df_p_shifted, on=["sid", "time"], how="inner")
        merged = merged.dropna()

        if len(merged) < 100: continue

        rmse = np.sqrt(((merged["pred"] - merged["obs"]) ** 2).mean())
        corr = merged["pred"].corr(merged["obs"])

        print(f"  Lag {lag:+d}h | Corr: {corr:.4f} | RMSE: {rmse:.4f}")

        results.append({"Lag": lag, "Corr": corr, "RMSE": rmse})

    # 3. 输出结论
    if results:
        res_df = pd.DataFrame(results)
        best = res_df.loc[res_df["Corr"].idxmax()]
        print(f"\n🏆 [{name}] 最终裁决:")
        print(f"   最佳 Lag : {int(best['Lag']):+d} 小时")
        print(f"   最佳 Corr: {best['Corr']:.4f}")
        print(f"   (原 Corr : {res_df.loc[res_df['Lag'] == 0, 'Corr'].values[0]:.4f})")
    else:
        print("[WARN] 无法计算相关性。")


if __name__ == "__main__":
    meta, obs = load_station_data(STATION_XLSX)
    if meta is not None:
        for src in SOURCES:
            process_source(src, meta, obs)