#!/usr/bin/env python
# coding: utf-8
"""伪独立验证：时间留出法（Pseudo-Independent Holdout）

受限于观测数据时长（仅覆盖 2025-07-23~07-29），
采用最后 20h 观测作为测试集，模拟时间外推场景。

与 random CV 和 time CV 的区别：
  - random CV: 随机打乱切分 → 有泄漏，R² 虚高
  - time CV: 按fold时间切分 → 可能因分布偏移而 R² 为负
  - 本方法: 严格时间先后切分 → 最接近真实预报场景

用法:
    uv run python codes2/utils/independent_validation.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.shared_functions import load_station_data, get_base_dir

BASE = get_base_dir()
_BASE_NC = "D:\\dachuang" if os.path.exists("D:\\dachuang") else BASE
PDF_DIR = os.path.join(_BASE_NC, "processed1", "PDF", "final_nc")
PROC = os.path.join(_BASE_NC, "processed1")

SOURCES = {
    "radar": ("radar_final.nc", "radar_final"),
    "dl":    ("dl_final.nc",    "dl_final"),
    "ec":    ("ec_final.nc",    "ec_final"),
    "wg":    ("wg_final.nc",    "wg_final"),
}
_obs_files = glob.glob(os.path.join(BASE, "DATA", "*257*.xlsx"))
OBS_FILE = _obs_files[0] if _obs_files else os.path.join(BASE, "DATA", "卢亚静-257气象.xlsx")
RAIN_THRESHOLD = 0.1
XGB_PARAMS = {
    "n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
    "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1,
}


def compute_holdout_hours(num_hours: int) -> int:
    """返回最后 1/3 时次作为测试集，模拟时间外推。"""
    if num_hours <= 0:
        return 1
    return max(1, int(np.ceil(num_hours / 3.0)))


def load_nc(path, var):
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


def kge(pred, obs):
    r = np.corrcoef(pred, obs)[0, 1]
    a = np.std(pred) / (np.std(obs) + 1e-10)
    b = np.mean(pred) / (np.mean(obs) + 1e-10)
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)


def calc_metrics(pred, obs, label):
    if len(pred) < 50:
        return None
    rmse = float(np.sqrt(mean_squared_error(obs, pred)))
    mae = float(np.mean(np.abs(pred - obs)))
    bias = float(np.mean(pred - obs))
    r2 = float(r2_score(obs, pred))
    kg = float(kge(pred, obs))
    return {
        "model": label, "RMSE": round(rmse, 3), "MAE": round(mae, 3),
        "Bias": round(bias, 3), "R2": round(r2, 3), "KGE": round(kg, 3), "n": len(pred),
    }


def extract_at_stations(data, times, lon, lat, df_stn):
    xx, yy = np.meshgrid(lon, lat)
    tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]))
    _, fi = tree.query(np.column_stack([df_stn["lon"].values, df_stn["lat"].values]))
    sr, sc = fi // len(lon), fi % len(lon)
    stn_ns = df_stn["time"].values.astype("datetime64[ns]").astype("int64")
    ti = np.searchsorted(times.astype("int64"), stn_ns)
    ti = np.clip(ti, 0, len(times) - 1)
    ti[np.abs(times[ti].astype("int64") - stn_ns) > 86400_000_000_000] = -1
    pred = np.full(len(df_stn), np.nan, dtype=np.float32)
    v = ti >= 0
    if v.any():
        pred[v] = data[ti[v], sr[v], sc[v]]
    return pred


def fit_bma_weights(X_tr, y_tr):
    w, _ = nnls(X_tr, y_tr)
    return w / w.sum() if w.sum() > 0 else np.ones(X_tr.shape[1]) / X_tr.shape[1]


def fit_predict_xgb(X_tr, y_tr, X_te):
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
        return np.where(p_bin == 1, reg.predict(X_te), 0.0)
    return np.zeros(len(X_te))


def main():
    print("=" * 70)
    print("伪独立验证 (Pseudo-Independent Holdout)")
    print("按可用观测时次的最后 1/3 作为测试集，模拟时间外推")
    print("=" * 70)

    # 1. 加载观测
    df_obs = load_station_data(OBS_FILE, print_info=False)
    print("观测记录: %d, 站点: %d" % (len(df_obs), df_obs["sid"].nunique()))

    # 2. 加载 4 源，求公共时次
    src_data = {}
    common_t = None
    for name, (f, v) in SOURCES.items():
        d, t, lo, la = load_nc(os.path.join(PDF_DIR, f), v)
        src_data[name] = (d, t, lo, la)
        if d is not None:
            common_t = t if common_t is None else np.intersect1d(common_t, t)
    print("NC 公共时次: %d (%s ~ %s)" % (
        len(common_t), pd.Timestamp(common_t[0]), pd.Timestamp(common_t[-1])))

    # 3. 只保留观测覆盖的时次
    obs_t = df_obs["time"].values.astype("datetime64[ns]").ravel()
    df_obs = df_obs[np.isin(obs_t, common_t)].reset_index(drop=True)
    obs_times_unique = np.sort(np.unique(df_obs["time"].values.astype("datetime64[ns]").ravel()))
    print("观测覆盖时次: %d (%s ~ %s)" % (
        len(obs_times_unique), pd.Timestamp(obs_times_unique[0]),
        pd.Timestamp(obs_times_unique[-1])))

    # 4. 时间留出：最后 HOLDOUT_HOURS 个时次做 test
    holdout_hours = compute_holdout_hours(len(obs_times_unique))
    if len(obs_times_unique) <= holdout_hours:
        print("[ERROR] 可用观测时次不足 %d" % holdout_hours)
        return

    split_idx = len(obs_times_unique) - holdout_hours
    train_times_set = set(obs_times_unique[:split_idx].astype("int64").tolist())
    test_times_set = set(obs_times_unique[split_idx:].astype("int64").tolist())

    print("\n训练期: %s ~ %s (%d 时次)" % (
        pd.Timestamp(obs_times_unique[0]), pd.Timestamp(obs_times_unique[split_idx - 1]),
        split_idx))
    print("测试期: %s ~ %s (%d 时次)" % (
        pd.Timestamp(obs_times_unique[split_idx]), pd.Timestamp(obs_times_unique[-1]),
        holdout_hours))

    # 5. 构建样本表
    tab = df_obs[["time", "lon", "lat", "obs"]].copy()
    hour = tab["time"].dt.hour.astype(np.int32)
    tab["hour"] = hour
    tab["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    tab["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)

    for name, (d, t, lo, la) in src_data.items():
        tab[name] = extract_at_stations(d, t, lo, la, tab)
        tab[f"delta_1h_{name}"] = tab[name].values - tab[name].shift(1).values

    tab = tab.dropna(subset=list(SOURCES) + ["obs"]).reset_index(drop=True)

    tab_time_ns = tab["time"].values.astype("datetime64[ns]").ravel().astype("int64")
    train_mask = np.isin(tab_time_ns, list(train_times_set))
    test_mask = np.isin(tab_time_ns, list(test_times_set))

    tab_train = tab[train_mask].reset_index(drop=True)
    tab_test = tab[test_mask].reset_index(drop=True)
    print("\n训练样本: %d, 测试样本: %d" % (len(tab_train), len(tab_test)))

    if len(tab_test) < 50:
        print("[ERROR] 测试样本不足 50")
        return

    # 6. 评估
    src_cols = list(SOURCES)
    trend_cols = [f"delta_1h_{name}" for name in src_cols]
    feat_cols = src_cols + trend_cols + ["lon", "lat", "hour_sin", "hour_cos"]
    y_tr = tab_train["obs"].values
    y_te = tab_test["obs"].values
    results = []

    for name in src_cols:
        r = calc_metrics(tab_test[name].values, y_te, name)
        if r:
            results.append(r)

    r = calc_metrics(tab_test[src_cols].mean(axis=1).values, y_te, "mean")
    if r:
        results.append(r)

    w = fit_bma_weights(tab_train[src_cols].values, y_tr)
    bma_pred = tab_test[src_cols].values @ w
    r = calc_metrics(bma_pred, y_te, "BMA")
    if r:
        r["weights"] = "/".join("%.3f" % wi for wi in w)
        results.append(r)

    xgb_pred = fit_predict_xgb(tab_train[feat_cols].values, y_tr, tab_test[feat_cols].values)
    r = calc_metrics(xgb_pred, y_te, "XGBoost")
    if r:
        results.append(r)

    # 7. 输出
    df_res = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("伪独立验证结果 (测试: %s ~ %s)" % (
        pd.Timestamp(obs_times_unique[split_idx]),
        pd.Timestamp(obs_times_unique[-1])))
    print("=" * 70)
    print(df_res[["model", "RMSE", "R2", "KGE", "Bias", "n"]].to_string(index=False))
    print("=" * 70)

    # 8. 与 CV 对比
    cv_path = os.path.join(PROC, "contrast_cv_time.csv")
    if os.path.exists(cv_path):
        print("\n--- 与 time CV 结果对比 ---")
        df_cv = pd.read_csv(cv_path)
        cv_summary = df_cv.groupby("model")[["RMSE", "R2"]].mean()
        for _, row in df_res.iterrows():
            m = row["model"]
            if m in cv_summary.index:
                cv_r = cv_summary.loc[m]
                print("  %s: 伪独立 RMSE=%.3f R2=%.3f | time CV RMSE=%.3f R2=%.3f" % (
                    m, row["RMSE"], row["R2"], cv_r["RMSE"], cv_r["R2"]))

    out_path = os.path.join(PROC, "pseudo_independent_validation.csv")
    df_res.to_csv(out_path, index=False)
    print("\n结果已保存: %s" % out_path)


if __name__ == "__main__":
    main()
