#!/usr/bin/env python
# coding: utf-8
"""
ruisi_lat_lon_debug_fast.py

功能：
1. 读取原始睿思 TIF 数据；
2. 将其统一重投影到 WGS84 (EPSG:4326)；
3. 对两种经纬度解释方式（正常 lon/lat & 调换 lat/lon）分别：
   - 预计算每个站点对应的最近邻格点索引 (ilat, ilon)；
   - 扫描时间偏移 -12h ~ +12h；
   - 使用【严格整点匹配】在站点层面计算 R / Bias / RMSE。
4. 输出 R 最高的 (经纬度模式, 时间偏移) 组合，辅助你确定最终的 ruisi_preprocess 方案。

特点：
- 时间匹配：严格 t_model == t_obs；
- 空间匹配：最近邻格点（预先算索引，循环内只做数组索引，显著加速）。
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import rioxarray  # noqa: F401
import rasterio   # noqa: F401

from shared_functions import get_base_dir

BASE = Path(get_base_dir())

# ================= 配置区 =================

# 站点 Excel
STATION_XLSX = str(BASE / "DATA" / "卢亚静-257气象.xlsx")

# 睿思 TIF 文件夹
TIF_ROOT = str(BASE / "DATA" / "compressed" / "睿思722-801数据")

RS_VAR = "ruisi_1h"
RUISI_NATIVE_CRS = "EPSG:4490"   # CGCS2000
TARGET_CRS = "EPSG:4326"        # WGS84

# 有效降雨阈值 (用于计算 R 时是否过滤微量降水)
TH_RAIN = 0.0  # 目前设为 0.0，即所有样本都参与

# ================= 工具函数 =================

def load_station_long(path: str) -> pd.DataFrame:
    """读取站点数据并转为长表：每行是一个 (站点, 时间) 观测。"""
    print(f"[Station] 正在读取: {path}")
    df = pd.read_excel(path)

    non_time_cols = df.columns[:4]
    time_cols = df.columns[4:]

    df_long = df.melt(
        id_vars=non_time_cols,
        value_vars=time_cols,
        var_name="time",
        value_name="obs",
    )

    df_long = df_long.rename(columns={
        df.columns[0]: "station_id",
        df.columns[1]: "station_name",
        df.columns[2]: "lon",
        df.columns[3]: "lat",
    })

    df_long["time"] = pd.to_datetime(df_long["time"], errors="coerce")
    df_long = df_long.dropna(subset=["time", "obs"])

    # 重置索引，方便后面用位置索引对齐格点索引
    df_long = df_long.reset_index(drop=True)

    print(f"[Station] 加载完成，共 {len(df_long)} 条有效记录")
    return df_long


def extract_ruisi_time(fname: str) -> pd.Timestamp:
    """
    从睿思文件名中提取时间（不做时区修正）。

    假定文件名里包含至少一个 12 位时间戳，例如：
    RS_FOR_BJ_FMP_202507220100_202507220200.tif
    """
    m = re.findall(r"(\d{12})", fname)
    if not m:
        raise ValueError(f"[Time] 无法从文件名提取时间: {fname}")

    # 通常第二个是预报结束时间，这里用最后一个更稳（两者等价）
    return pd.to_datetime(m[-1], format="%Y%m%d%H%M")


def load_ruisi_tif_dataset(root_dir: str) -> xr.Dataset:
    """
    读取睿思 TIF 文件并合并为一个 Dataset（保持原生 CRS）。

    返回：
      ds_raw: Dataset(time, y, x) with data_var=RS_VAR
    """
    print(f"[Ruisi] 正在扫描 TIF 目录: {root_dir}")
    files = sorted(Path(root_dir).rglob("RS_FOR_BJ_FMP_*.tif"))
    if not files:
        raise FileNotFoundError("未在指定目录下找到任何 RS_FOR_BJ_FMP_*.tif 文件")

    da_list = []
    print(f"[Ruisi] 共发现 {len(files)} 个 TIF 文件，开始读取...")

    for f in files:
        try:
            t = extract_ruisi_time(f.name)
            with rioxarray.open_rasterio(f, masked=True) as da:
                # 压掉 band 维度
                if "band" in da.dims:
                    da = da.squeeze("band", drop=True)
                da = da.assign_coords(time=t).expand_dims("time")
                da_list.append(da)
        except Exception as e:
            print(f"[Ruisi] 跳过 {f.name}: {e}")
            continue

    if not da_list:
        raise RuntimeError("[Ruisi] 没有成功读取任何有效 TIF 数据")

    ds = xr.concat(da_list, dim="time").sortby("time")
    ds = ds.to_dataset(name=RS_VAR)

    # 写入原生 CRS
    if not ds.rio.crs:
        ds = ds.rio.write_crs(RUISI_NATIVE_CRS)

    print(f"[Ruisi] 原始 Dataset 维度: {ds[RS_VAR].shape}")
    return ds


def prepare_ds_and_indices(
    df_stn: pd.DataFrame,
    ds_wgs: xr.Dataset,
    swap_coords: bool = False,
):
    """
    在重投影到 WGS84 的基础上，为指定的经纬度解释方式：
      - 正常模式：x->lon, y->lat
      - 调换模式：x->lat, y->lon

    返回：
      ds_sorted: 已重命名并按 lat, lon 排序的 Dataset
      lat_idx:   每条站点记录对应的 lat 维最近邻索引 (array, len=N_stn)
      lon_idx:   每条站点记录对应的 lon 维最近邻索引 (array, len=N_stn)
    """
    ds = ds_wgs

    if not swap_coords:
        # 正常：x->lon, y->lat
        if "x" in ds.dims and "lon" not in ds.dims:
            ds = ds.rename({"x": "lon"})
        if "y" in ds.dims and "lat" not in ds.dims:
            ds = ds.rename({"y": "lat"})
    else:
        # 调换：x->lat, y->lon
        if "x" in ds.dims and "lat" not in ds.dims:
            ds = ds.rename({"x": "lat"})
        if "y" in ds.dims and "lon" not in ds.dims:
            ds = ds.rename({"y": "lon"})

    # 确保 lat / lon 存在
    if "lat" not in ds.dims or "lon" not in ds.dims:
        raise RuntimeError("Dataset 中未找到 lat / lon 维度，请检查重投影或维度命名。")

    # 保证 lat / lon 单调递增，避免 nearest 逻辑出错
    ds_sorted = ds.sortby(["lat", "lon"])

    lats = ds_sorted["lat"].values  # (Ny,)
    lons = ds_sorted["lon"].values  # (Nx,)

    stn_lat = df_stn["lat"].values  # (N_stn,)
    stn_lon = df_stn["lon"].values

    # 计算每个站点最近邻格点索引：使用绝对差 argmin
    lat_idx = np.abs(stn_lat[:, None] - lats[None, :]).argmin(axis=1)  # (N_stn,)
    lon_idx = np.abs(stn_lon[:, None] - lons[None, :]).argmin(axis=1)

    print(f"[Index] swap_coords={swap_coords}, lat范围: {lats.min():.4f}~{lats.max():.4f}, lon范围: {lons.min():.4f}~{lons.max():.4f}")
    return ds_sorted, lat_idx, lon_idx


def compute_stats_for_shift(
    df_stn: pd.DataFrame,
    ds_sorted: xr.Dataset,
    lat_idx: np.ndarray,
    lon_idx: np.ndarray,
    time_shift: int = 0,
    th_rain: float = TH_RAIN,
):
    """
    在给定的 Dataset（已重投影并排序 + 对应的格点索引）下，
    对指定时间平移量 time_shift 进行【严格整点匹配】统计。

    返回 dict:
      {"N": N, "R": R, "Bias": Bias, "RMSE": RMSE}
    """
    da = ds_sorted[RS_VAR].copy()  # (time, lat, lon)

    # 时间平移（单位：小时）
    da["time"] = pd.to_datetime(da["time"].values) + pd.Timedelta(hours=time_shift)
    model_times = pd.to_datetime(da["time"].values)
    t_index = pd.Index(model_times)

    # 构建严格匹配的时间 -> 下标映射
    time_to_pos = {t: i for i, t in enumerate(t_index)}

    mdl_vals = []
    obs_vals = []

    da_vals = da.values  # ndarray, (Nt, Ny, Nx)

    # 遍历所有站点观测记录（注意 df_stn 已 reset_index）
    for i in range(len(df_stn)):
        row = df_stn.iloc[i]
        t_obs = row["time"]
        if pd.isna(t_obs):
            continue

        j = time_to_pos.get(t_obs, None)
        if j is None:
            # 当前 shift 下这个时刻不存在
            continue

        ii = lat_idx[i]
        jj = lon_idx[i]

        # 数组索引取值
        try:
            v = float(da_vals[j, ii, jj])
        except Exception:
            # 万一越界或其它异常
            continue

        mdl_vals.append(v)
        obs_vals.append(float(row["obs"]))

    N = len(mdl_vals)
    if N < 50:
        return {"N": N, "R": 0.0, "Bias": 0.0, "RMSE": 0.0}

    m_arr = np.array(mdl_vals, dtype="float32")
    o_arr = np.array(obs_vals, dtype="float32")

    mask = np.isfinite(m_arr) & np.isfinite(o_arr)
    if th_rain > 0:
        mask &= ((m_arr > th_rain) | (o_arr > th_rain))

    m_clean = m_arr[mask]
    o_clean = o_arr[mask]

    if m_clean.size < 10:
        return {"N": int(m_clean.size), "R": 0.0, "Bias": 0.0, "RMSE": 0.0}

    R = float(np.corrcoef(m_clean, o_clean)[0, 1])
    Bias = float(np.mean(m_clean - o_clean))
    RMSE = float(np.sqrt(np.mean((m_clean - o_clean) ** 2)))

    return {
        "N": int(m_clean.size),
        "R": R,
        "Bias": Bias,
        "RMSE": RMSE,
    }


# ================= 主程序 =================

def main():
    # 1) 读取站点长表
    df_stn = load_station_long(STATION_XLSX)

    # 2) 读取原始睿思 TIF -> Dataset (原生 CRS)
    ds_raw = load_ruisi_tif_dataset(TIF_ROOT)

    # 3) 统一重投影到 WGS84，一次性完成
    print("\n[Ruisi] 正在重投影到 WGS84 (EPSG:4326)...")
    ds_wgs = ds_raw.rio.reproject(TARGET_CRS)
    print("[Ruisi] 重投影完成。")

    print("\n" + "=" * 80)
    print("【开始全量诊断（加速版，严格整点匹配）】")
    print("扫描：经纬度解释方式 (2种) × 时间偏移 (-12h ~ +12h)")
    print(
        f"{'经纬度模式':<15} | {'时间平移':<10} | {'样本数(N)':<10} | {'相关系数(R)':<12} | {'偏差(Bias)':<10} | {'均方根(RMSE)':<10}")
    print("-" * 80)

    results = []

    modes = [
        (False, "LON/LAT(正常)"),
        (True,  "LAT/LON(调换)"),
    ]

    # 对两种经纬度模式分别预计算格点索引
    for swap_coords, label_coord in modes:
        ds_mode, lat_idx, lon_idx = prepare_ds_and_indices(
            df_stn, ds_wgs, swap_coords=swap_coords
        )

        # 扫描时间偏移：-12 ~ +12
        for shift in range(-12, 13):
            res = compute_stats_for_shift(
                df_stn, ds_mode, lat_idx, lon_idx,
                time_shift=shift,
                th_rain=TH_RAIN,
            )

            if res["N"] == 0:
                continue

            prefix = " "
            if res["R"] > 0.4:
                prefix = "⭐"
            elif res["R"] > 0.2:
                prefix = "✅"

            print(
                f"{prefix} {label_coord:<12} | {shift:+3d} h      | {res['N']:<10} | {res['R']:<12.4f} | {res['Bias']:<10.4f} | {res['RMSE']:<10.4f}"
            )

            results.append({
                "mode": label_coord,
                "shift": shift,
                "N": res["N"],
                "R": res["R"],
                "Bias": res["Bias"],
                "RMSE": res["RMSE"],
            })

    print("-" * 80)

    if results:
        best = sorted(results, key=lambda x: x["R"], reverse=True)[0]
        print("\n🏆 最佳匹配结果（按 R 最大）：")
        print(f"   经纬度模式：{best['mode']}")
        print(f"   时间平移量：{best['shift']:+d} 小时")
        print(f"   样本数(N)：{best['N']}")
        print(f"   相关系数R：{best['R']:.4f}")
        print(f"   偏差Bias：{best['Bias']:.4f}")
        print(f"   RMSE    ：{best['RMSE']:.4f}")

        print("\n[后续建议]")
        if "正常" in best["mode"]:
            print("1. 在 ruisi_preprocess.py 中维持 x->lon, y->lat 的正常解释方式。")
        else:
            print("1. 在 ruisi_preprocess.py 中需要将 x 视为 lat, y 视为 lon（即存反了）。")

        print(f"2. 时间方面：可以在最终的时间解析函数中加上 +{best['shift']} 小时的修正。")
    else:
        print("❌ 未找到任何有效匹配结果，请检查睿思格点范围是否覆盖所有站点。")


if __name__ == "__main__":
    main()
