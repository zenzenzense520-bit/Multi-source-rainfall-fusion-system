#!/usr/bin/env python
# coding: utf-8
"""
PDF.py (Turbo 加速 + 精度评估版)

VGLM 降尺度后的 PDF 分位数映射校正。
默认仅对 radar 做 QM（因为 DL/WG/EC 被 QM 校正后 RMSE 反而变差），
可通过 Config.ENABLE_QM 控制每个源是否启用。
"""

import os
import sys
import numpy as np
import xarray as xr
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.shared_functions import load_station_data, match_station_to_grid
from utils.shared_functions import get_base_dir
from utils.memory import resolve_max_workers

try:
    from cpp_core import quantile_mapping
    _HAS_CPP = True
except ImportError:
    _HAS_CPP = False

warnings.filterwarnings("ignore")


def open_netcdf(path):
    last_error = None
    for kwargs in ({}, {"engine": "h5netcdf"}):
        try:
            return xr.open_dataset(path, **kwargs)
        except Exception as exc:
            last_error = exc
    raise last_error


class Config:
    BASE_DIR = get_base_dir()
    DIR_INPUT = os.path.join(BASE_DIR, r"processed1\VGLM\corrected_nc")
    PATH_STATION = os.path.join(BASE_DIR, r"DATA\卢亚静-257气象.xlsx")
    DIR_QM_PARAMS = os.path.join(BASE_DIR, r"processed1\PDF\params")
    DIR_OUTPUT = os.path.join(BASE_DIR, r"processed1\PDF\final_nc")
    RAIN_THRESHOLD = 0.1
    MAX_WORKERS = resolve_max_workers()  # 统一并发配置
    DATA_SOURCES = {
        "radar": {"filename": "radar_vglm.nc", "var": "rr_precip_vglm"},
        "dl": {"filename": "dl_vglm.nc", "var": "dl_precip_vglm"},
        "wg": {"filename": "wg_vglm.nc", "var": "wg_precip_vglm"},
        "ec": {"filename": "ec_vglm.nc", "var": "ec_precip_vglm"},
    }
    # ----- 每个源是否启用分位数映射 -----
    # radar 可用（VGLM 后仍存在系统性偏差）
    # DL/WG/EC 跳过（历史验证：QM 使其 RMSE 恶化 42-53%）
    ENABLE_QM = {
        "radar": True,
        "dl": False,
        "wg": False,
        "ec": False,
    }


os.makedirs(Config.DIR_QM_PARAMS, exist_ok=True)
os.makedirs(Config.DIR_OUTPUT, exist_ok=True)


# ================= 工具函数 =================


def fit_qm(m, o):
    """训练分位数映射参数（仅在有雨样本上）"""
    mask = np.isfinite(m) & np.isfinite(o) & (m > Config.RAIN_THRESHOLD) & (o > Config.RAIN_THRESHOLD)
    m_train, o_train = m[mask], o[mask]
    if len(m_train) < 50:
        return None
    m_sorted = np.sort(m_train)
    o_sorted = np.sort(o_train)
    n = len(m_sorted)
    q = (np.arange(n) + 0.5) / n
    return {"m_sorted": m_sorted, "o_sorted": o_sorted, "q": q}


def apply_qm_array(data, qm_params):
    """对数组应用分位数映射"""
    m_sorted = qm_params["m_sorted"]
    o_sorted = qm_params["o_sorted"]
    q = qm_params["q"]

    if _HAS_CPP and data.dtype == np.float32:
        return quantile_mapping(data, m_sorted, o_sorted, q, Config.RAIN_THRESHOLD)

    # Python 回退
    out = data.copy()
    flat = out.reshape(-1)
    mask_valid = np.isfinite(flat)
    mask_rain = mask_valid & (flat >= Config.RAIN_THRESHOLD)
    x = flat[mask_rain]
    if x.size > 0:
        q_x = np.interp(x, m_sorted, q, left=0.0, right=1.0)
        y = np.interp(q_x, q, o_sorted, left=o_sorted[0], right=o_sorted[-1])
        flat[mask_rain] = y
    return flat.reshape(out.shape)


def calc_metrics(m, o):
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]
    if len(m) == 0:
        return {"RMSE": np.nan, "Bias": np.nan, "Corr": np.nan}
    bias = np.mean(m - o)
    rmse = np.sqrt(np.mean((m - o) ** 2))
    corr = np.corrcoef(m, o)[0, 1] if len(m) > 1 else 0
    return {"RMSE": rmse, "Bias": bias, "Corr": corr}


# ================= 核心处理逻辑 =================


def process_single_source(name, info, df_stn):
    try:
        in_path = os.path.join(Config.DIR_INPUT, info["filename"])
        out_path = os.path.join(Config.DIR_OUTPUT, f"{name}_final.nc")
        qm_path = os.path.join(Config.DIR_QM_PARAMS, f"{name}_qm.npz")
        if not os.path.exists(in_path):
            return {"name": name, "status": "failed", "msg": "输入文件不存在"}

        ds = open_netcdf(in_path)
        var_name = info["var"]
        if var_name not in ds:
            candidates = [v for v in ds.data_vars if "spatial_ref" not in v]
            if candidates:
                var_name = candidates[0]
        da = ds[var_name]

        # 站点匹配与 VGLM 精度评估
        m_vals, o_vals = match_station_to_grid(df_stn, da)
        metrics_vglm = calc_metrics(m_vals, o_vals)

        enable_qm = Config.ENABLE_QM.get(name, False)

        if enable_qm:
            # ---- PDF 校正路径 ----
            qm_params = fit_qm(m_vals, o_vals)
            if qm_params is None:
                ds.to_netcdf(out_path)
                return {
                    "name": name, "status": "warning", "msg": "有雨样本不足，跳过 QM",
                    "metrics": {"vglm": metrics_vglm, "final": metrics_vglm},
                }

            np.savez(qm_path, **qm_params)
            data_corrected = apply_qm_array(da.values, qm_params)
            m_vals_corrected = apply_qm_array(m_vals, qm_params)
            metrics_final = calc_metrics(m_vals_corrected, o_vals)

            da_final = da.copy(data=data_corrected)
            da_final.name = f"{name}_final"
            da_final.attrs["description"] = "VGLM + PDF Corrected"
        else:
            # ---- 跳过 QM：直接复制 VGLM 输出 ----
            metrics_final = metrics_vglm
            da_final = da.copy(data=da.values)
            da_final.name = f"{name}_final"
            da_final.attrs["description"] = "VGLM only (PDF skipped: degrades DL/WG/EC)"

        da_final.to_dataset().to_netcdf(out_path, engine="h5netcdf")

        return {
            "name": name,
            "status": "success",
            "metrics": {"vglm": metrics_vglm, "final": metrics_final},
        }
    except Exception:
        return {"name": name, "status": "error", "msg": traceback.format_exc()}


# ================= 主流程 =================


def main():
    if __name__ != "__main__":
        return
    print("[启动] PDF 校正 (QM 跳过 DL/WG/EC)...")
    print("  启用 QM:", {k: v for k, v in Config.ENABLE_QM.items()})

    df_stn = load_station_data(Config.PATH_STATION)
    if df_stn is None:
        return

    results = []
    with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_single_source, name, info, df_stn): name
            for name, info in Config.DATA_SOURCES.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="  PDF 校正"):
            results.append(future.result())

    print("\n" + "=" * 85)
    print(f"{'Source':<12} | {'Stage':<8} | {'RMSE':<8} | {'Bias':<8} | {'Corr':<8} | {'Improvement':<12}")
    print("-" * 85)
    for res in results:
        name = res["name"]
        if res["status"] == "error":
            print(f"{name:<12} | ERROR    | {res['msg']}")
            continue
        m = res.get("metrics", {})
        vglm = m.get("vglm", {})
        final = m.get("final", {})
        imp = 0.0
        if vglm.get("RMSE") and final.get("RMSE"):
            imp = (vglm["RMSE"] - final["RMSE"]) / vglm["RMSE"] * 100
        print(f"{name:<12} | {'VGLM':<8} | {vglm.get('RMSE', 0):.4f}   | {vglm.get('Bias', 0):.4f}   | {vglm.get('Corr', 0):.4f}   | -")
        print(f"{'':<12} | {'Final':<8} | {final.get('RMSE', 0):.4f}   | {final.get('Bias', 0):.4f}   | {final.get('Corr', 0):.4f}           | RMSE {imp:.1f}%")
        print("-" * 85)
    print(f"\n[完成] 结果已保存至: {Config.DIR_OUTPUT}")


if __name__ == "__main__":
    main()
