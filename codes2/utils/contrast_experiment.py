#!/usr/bin/env python
# coding: utf-8
"""对比实验（固定验证协议版）

统一输入（PDF 校正后 4 源）、统一评估窗口（公共时次 ∩ 站点），
在三种 CV 协议下对 单源 / 算术平均 / BMA(NNLS) / XGBoost(两阶段) 公平评估。

用法:
    uv run python codes2/utils/contrast_experiment.py --cv random
    uv run python codes2/utils/contrast_experiment.py --cv time
    uv run python codes2/utils/contrast_experiment.py --cv group --k 5

--cv:
    random  按样本随机切分（KFold）
    time    按时序前 k-1 折训练 / 最后 1 折测试（TimeSeriesSplit 简化版）
    group   按自然日分组（GroupKFold），避免相邻时次泄漏

说明:
    BMA 权重与 XGBoost 模型均在每个 fold 的训练集上重新拟合/训练，
    但输入读取自 processed1/PDF/final_nc（其上游 VGLM/PDF 订正已在全量观测上拟合），
    因此存在上游分布泄露，仅作历史兼容对照。严格零泄露评估请使用
    codes2/evaluation/benchmark.py 或 codes2/radar/fusion_experiment.py。
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.shared_functions import load_station_data, get_base_dir
from utils.metrics import log_metrics

BASE = get_base_dir()
# netCDF4 不支持中文路径，使用短名 D:\dachuang
_BASE_NC = "D:\\dachuang" if os.path.exists("D:\\dachuang") else BASE
PDF_DIR = os.path.join(_BASE_NC, "processed1", "PDF", "final_nc")
ML_DIR = os.path.join(_BASE_NC, "processed1", "ml_model")
PROC = os.path.join(_BASE_NC, "processed1")

# 统一输入：PDF 校正后产品（BMA 同源），保证公平对比
SOURCES = {
    "radar": ("radar_final.nc", "radar_final"),
    "dl":    ("dl_final.nc",    "dl_final"),
    "ec":    ("ec_final.nc",    "ec_final"),
    "wg":    ("wg_final.nc",    "wg_final"),
}
OBS_FILE = os.path.join(BASE, "DATA", "卢亚静-257气象.xlsx")

RAIN_THRESHOLD = 0.1
XGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}


def load_nc(path: str, var: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取 NC 返回 (data T,H,W; times; lon; lat)，统一 (time,lat,lon) 轴序。"""
    if not os.path.exists(path):
        return None, None, None, None
    ds = xr.open_dataset(path)
    da = ds[var]
    data = da.values
    if len(data.shape) != 3:
        data = np.squeeze(data)
    dims = list(da.dims)
    lon = da.lon.values if "lon" in da.coords else da.x.values
    lat = da.lat.values if "lat" in da.coords else da.y.values
    times = da.time.values.astype("datetime64[ns]")
    if dims.index("lat") > dims.index("lon"):
        data = np.transpose(data, (0, 2, 1))
    ds.close()
    return data, times, lon, lat


def kge(pred, obs) -> float:
    r = np.corrcoef(pred, obs)[0, 1]
    a = np.std(pred) / (np.std(obs) + 1e-10)
    b = np.mean(pred) / (np.mean(obs) + 1e-10)
    return 1 - np.sqrt((r - 1)**2 + (a - 1)**2 + (b - 1)**2)


def calc_all(pred, obs, label) -> dict:
    p, o = pred, obs
    if len(p) < 50:
        return None
    rmse = np.sqrt(mean_squared_error(o, p))
    mae = np.mean(np.abs(p - o))
    bias = np.mean(p - o)
    r2 = r2_score(o, p)
    kg = kge(p, o)
    result = {"model": label, "RMSE": rmse, "MAE": mae, "Bias": bias,
              "R2": r2, "KGE": kg, "n": len(p)}
    log_metrics(label, "contrast_cv", {k: v for k, v in result.items() if k != "model"})
    return result


def extract_row_indexed(src, df_stn):
    """返回 (pred 全行, obs 全行)，pred 与 df_stn 行序一一对应（NaN=无源）。"""
    d, t, lo, la = src
    if d is None:
        return np.full(len(df_stn), np.nan), df_stn["obs"].values.astype(np.float32)
    xx, yy = np.meshgrid(lo, la)
    tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]))
    _, fi = tree.query(np.column_stack([df_stn["lon"].values, df_stn["lat"].values]))
    sr, sc = fi // len(lo), fi % len(lo)
    stn_ns = df_stn["time"].values.astype("datetime64[ns]").astype("int64")
    ti = np.searchsorted(t.astype("int64"), stn_ns)
    ti = np.clip(ti, 0, len(t) - 1)
    ti[np.abs(t[ti].astype("int64") - stn_ns) > 86400_000_000_000] = -1
    pred = np.full(len(df_stn), np.nan, dtype=np.float32)
    v = ti >= 0
    if v.any():
        pred[v] = d[ti[v], sr[v], sc[v]]
    obs = df_stn["obs"].values.astype(np.float32)
    return pred, obs


def make_folds(tab, cv, k, seed=42):
    """返回 folds: list[(train_idx, test_idx)]。"""
    if cv == "random":
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        return list(kf.split(tab))
    if cv == "group":
        days = tab["time"].dt.date
        gkf = GroupKFold(n_splits=min(k, days.nunique()))
        return list(gkf.split(tab, groups=days))
    # time：按时间升序，前 k-1 段训练 / 最后 1 段测试（扩展窗口）
    t_sorted = np.sort(tab["time"].values)
    bounds = np.array_split(t_sorted, k)
    folds = []
    train_end = bounds[0][-1]
    for i in range(1, k):
        tr = tab["time"].values <= train_end
        te = (tab["time"].values > train_end) & (tab["time"].values <= bounds[i][-1])
        if tr.sum() == 0 or te.sum() == 0:
            continue
        folds.append((np.where(tr)[0], np.where(te)[0]))
        train_end = bounds[i][-1]
    if not folds:
        mid = len(t_sorted) // 2
        folds.append((np.where(tab["time"].values <= t_sorted[mid])[0],
                      np.where(tab["time"].values > t_sorted[mid])[0]))
    return folds


def fit_bma_weights(X_tr, y_tr, names):
    """NNLS 非负权重（BMA 的经验贝叶斯近似）。"""
    w, _ = nnls(X_tr, y_tr)
    if w.sum() > 0:
        w = w / w.sum()
    else:
        w = np.ones(len(names)) / len(names)
    return w


def fit_predict_xgb(X_tr, y_tr, X_te):
    """两阶段 XGBoost（分类器+回归器），返回测试预测。"""
    yb_tr = (y_tr > RAIN_THRESHOLD).astype(int)
    pos = yb_tr.sum() / max(len(yb_tr), 1)
    scale = (1.0 - pos) / max(pos, 0.001)
    clf = XGBClassifier(**XGB_PARAMS, objective="binary:logistic", scale_pos_weight=scale)
    clf.fit(X_tr, yb_tr)
    p_bin = clf.predict(X_te)
    reg = XGBRegressor(**XGB_PARAMS, objective="reg:squarederror")
    rain_tr = yb_tr == 1
    if rain_tr.sum() >= 10:
        reg.fit(X_tr[rain_tr], y_tr[rain_tr])
        pred = np.where(p_bin == 1, reg.predict(X_te), 0.0)
    else:
        pred = np.zeros(len(X_te))
    return pred


def main():
    ap = argparse.ArgumentParser(description="固定验证协议对比实验")
    ap.add_argument("--cv", choices=["random", "time", "group"], default="random")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    print("=" * 70)
    print("对比实验 (CV=%s, k=%d)：单源 / 算术平均 / BMA / XGBoost" % (args.cv, args.k))
    print("统一输入：PDF 校正后 4 源；统一窗口：公共时次 ∩ 站点")
    print("[WARN] 上游 VGLM/PDF 产物基于全量观测拟合，本脚本仅作历史兼容对照；")
    print("       严格零泄露评估请改用 codes2/radar/fusion_experiment.py。")
    print("=" * 70)

    df_obs = load_station_data(OBS_FILE, print_info=False)
    print("观测记录: %d, 站点: %d" % (len(df_obs), df_obs["sid"].nunique()))

    # 1. 加载 PDF 校正后源
    src_data = {}
    common_t = None
    for name, (f, v) in SOURCES.items():
        d, t, lo, la = load_nc(os.path.join(PDF_DIR, f), v)
        src_data[name] = (d, t, lo, la)
        if d is not None:
            common_t = t if common_t is None else np.intersect1d(common_t, t)
    print("公共时次: %d" % len(common_t))
    obs_t = df_obs["time"].values.astype("datetime64[ns]")
    df_obs = df_obs[np.isin(obs_t, common_t)].reset_index(drop=True)
    print("窗口内观测: %d" % len(df_obs))

    # 2. 统一样本表
    tab = df_obs[["time", "lon", "lat", "obs"]].copy()
    tab["hour"] = tab["time"].dt.hour.astype(np.int32)
    for name in SOURCES:
        pred_full, _ = extract_row_indexed(src_data[name], df_obs)
        tab[name] = pred_full
    tab = tab.dropna(subset=list(SOURCES) + ["obs"]).reset_index(drop=True)
    print("有效样本: %d\n" % len(tab))

    # 3. folds
    folds = make_folds(tab, args.cv, args.k)
    print("folds: %d\n" % len(folds))

    src_cols = list(SOURCES)
    feat_cols = src_cols + ["lon", "lat", "hour"]

    fold_records = []
    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr, te = tab.iloc[tr_idx], tab.iloc[te_idx]
        y_tr, y_te = tr["obs"].values, te["obs"].values
        print(">>> Fold %d/%d  (train=%d, test=%d)" % (fi + 1, len(folds), len(tr), len(te)))

        # 单源
        for name in src_cols:
            r = calc_all(te[name].values, y_te, name)
            if r:
                r["fold"] = fi + 1
                fold_records.append(r)
        # 算术平均（测试集内源值平均，忽略 NaN 行已被 dropna 排除）
        mean_pred = te[src_cols].mean(axis=1).values
        r = calc_all(mean_pred, y_te, "mean")
        if r:
            r["fold"] = fi + 1
            fold_records.append(r)
        # BMA：训练集 NNLS 权重 → 测试集加权
        w = fit_bma_weights(tr[src_cols].values, y_tr, src_cols)
        bma_pred = te[src_cols].values @ w
        r = calc_all(bma_pred, y_te, "BMA")
        if r:
            r["fold"] = fi + 1
            r["weights"] = "%.3f/%.3f/%.3f/%.3f" % tuple(w)
            fold_records.append(r)
        # XGBoost：训练集重训 → 测试集预测
        xgb_pred = fit_predict_xgb(tr[feat_cols].values, y_tr, te[feat_cols].values)
        r = calc_all(xgb_pred, y_te, "XGBoost")
        if r:
            r["fold"] = fi + 1
            fold_records.append(r)

    # 4. 汇总
    df = pd.DataFrame(fold_records)
    print("\n" + "=" * 70)
    print("单折明细 (RMSE)")
    pivot = df.pivot_table(index="model", columns="fold", values="RMSE")
    print(pivot.round(3).to_string())
    print("=" * 70)

    agg = df.groupby("model").agg(
        RMSE=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAE=("MAE", "mean"), R2=("R2", "mean"), KGE=("KGE", "mean"),
    ).round(3).sort_values("RMSE")
    print("\n汇总（CV=%s, mean±std over folds）" % args.cv)
    print(agg.to_string())

    out = os.path.join(PROC, "contrast_cv_%s.csv" % args.cv)
    df.to_csv(out, index=False)
    print("\n明细已保存: %s" % out)


if __name__ == "__main__":
    main()
