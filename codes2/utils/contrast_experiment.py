"""对比实验：单源最优 / 算术平均 / BMA / XGBoost 统一评估"""

import os, sys, warnings, numpy as np, pandas as pd, xarray as xr
from scipy.spatial import cKDTree
from sklearn.metrics import mean_squared_error, r2_score
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.shared_functions import get_base_dir, load_station_data
from utils.metrics import log_metrics

BASE = get_base_dir()
# netCDF4 不支持中文路径，使用短名 D:\dachuang
_BASE_NC = os.path.join("D:\\", "dachuang") if os.path.exists("D:\\dachuang") else BASE
PROC = os.path.join(_BASE_NC, "processed1")
CLIP = os.path.join(PROC, "clipped_v2")
ML_DIR = os.path.join(PROC, "ml_model")

SOURCES = {
    "radar": ("rr_forecast_1h_clipped.nc", "rr_precip"),
    "dl":    ("dl_forecast_clipped.nc",    "dl_precip"),
    "ec":    ("ec_forecast_clipped.nc",    "ec_precip"),
    "wg":    ("wg_forecast_1h_clipped.nc", "wg_precip"),
}
BMA_FILE = os.path.join(PROC, "final_product", "precip_bma_final.nc")
ML_FILE  = os.path.join(ML_DIR, "precip_ml.nc")
OBS_FILE = os.path.join(BASE, "DATA", "卢亚静-257气象.xlsx")


NcData = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None, None]

def load_nc(path: str, var: str) -> NcData:
    if not os.path.exists(path):
        return None, None, None, None
    ds = xr.open_dataset(path)
    da = ds[var]
    data = da.values
    if len(data.shape) != 3:
        data = np.squeeze(data)
    dims = list(da.dims)
    lon = da.lon.values if "lon" in da.coords else (da.x.values if "x" in da.coords else None)
    lat = da.lat.values if "lat" in da.coords else (da.y.values if "y" in da.coords else None)
    times = da.time.values.astype("datetime64[ns]")
    if dims.index("lat") > dims.index("lon"):
        data = np.transpose(data, (0, 2, 1))
    ds.close()
    return data, times, lon, lat


def extract(data: np.ndarray | None, times: np.ndarray, lon: np.ndarray, lat: np.ndarray, df_stn: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    if data is None: return None, None
    xx, yy = np.meshgrid(lon, lat)
    tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]))
    _, fi = tree.query(np.column_stack([df_stn["lon"].values, df_stn["lat"].values]))
    sr, sc = fi // len(lon), fi % len(lon)
    stn_ns = df_stn["time"].values.astype("datetime64[ns]").astype("int64")
    ti = np.clip(np.searchsorted(times.astype("int64"), stn_ns), 0, len(times) - 1)
    ti[np.abs(times[ti].astype("int64") - stn_ns) > 86400_000_000_000] = -1
    pred = np.full(len(df_stn), np.nan, dtype=np.float32)
    v = ti >= 0
    if v.any():
        pred[v] = data[ti[v], sr[v], sc[v]]
    obs = df_stn["obs"].values.astype(np.float32)
    m = np.isfinite(pred) & np.isfinite(obs) & (pred >= 0)
    return pred[m], obs[m]


def kge(pred, obs):
    """King-Gupta Efficiency"""
    r = np.corrcoef(pred, obs)[0, 1]
    a = np.std(pred) / (np.std(obs) + 1e-10)
    b = np.mean(pred) / (np.mean(obs) + 1e-10)
    return 1 - np.sqrt((r - 1)**2 + (a - 1)**2 + (b - 1)**2)


def cat_metrics(pred, obs, thresh=0.1):
    p = pred > thresh
    o = obs > thresh
    tp, fp, fn = np.sum(p & o), np.sum(p & ~o), np.sum(~p & o)
    pod = tp / (tp + fn) if (tp + fn) > 0 else 0
    far = fp / (tp + fp) if (tp + fp) > 0 else 0
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    return pod, far, csi


MetricRow = dict[str, float | str]

def calc_all(pred: np.ndarray, obs: np.ndarray, label: str) -> MetricRow | None:
    m = np.isfinite(pred) & np.isfinite(obs) & (pred >= 0) & (obs >= 0)
    p, o = pred[m], obs[m]
    if len(p) < 50: return None
    rmse = np.sqrt(mean_squared_error(o, p))
    mae  = np.mean(np.abs(p - o))
    bias = np.mean(p - o)
    r2   = r2_score(o, p)
    kg   = kge(p, o)
    pod, far, csi = cat_metrics(p, o)
    result: MetricRow = {"model": label, "RMSE": rmse, "MAE": mae, "Bias": bias,
                         "R2": r2, "KGE": kg, "POD": pod, "FAR": far, "CSI": csi, "n": len(p)}
    log_metrics(label, "contrast", {k: v for k, v in result.items() if k != "model"})
    return result


def main():
    print("=" * 70)
    print("对比实验：单源 / 算术平均 / BMA / XGBoost")
    print("=" * 70)

    df_obs = load_station_data(OBS_FILE, print_info=False)
    print(f"观测记录: {len(df_obs)}\n")

    # 1. 加载所有源到 dict
    src_data = {}
    print("[1] 加载各源 NC ...")
    for name, (f, v) in SOURCES.items():
        d, t, lo, la = load_nc(os.path.join(CLIP, f), v)
        src_data[name] = (d, t, lo, la)
        n = d.shape[0] if d is not None else 0
        print(f"    {name}: {n} 时次")

    ref = next((v for v in src_data.values() if v[0] is not None), None)
    if ref is None:
        print("没有可用的源数据!"); return
    _, common_t, common_lo, common_la = ref

    # 2. 算术平均（对齐所有源到公共时空网格）
    print("[2] 计算算术平均 ...")
    aligned = []
    for name, (d, t, lo, la) in src_data.items():
        if d is None: continue
        ds_xr = xr.Dataset({"v": xr.DataArray(d, dims=["time", "lat", "lon"],
                         coords={"time": t, "lat": la, "lon": lo})})
        ds_aligned = ds_xr.interp(time=common_t, lat=common_la, lon=common_lo, method="nearest")
        aligned.append(ds_aligned["v"].values)
    mean_field = np.mean(aligned, axis=0)

    # 3. 评估
    results = []
    for name, (d, t, lo, la) in src_data.items():
        p, o = extract(d, t, lo, la, df_obs)
        r = calc_all(p, o, name)
        if r: results.append(r)

    p, o = extract(mean_field, common_t, common_lo, common_la, df_obs)
    r = calc_all(p, o, "mean")
    if r: results.append(r)

    bma_d, bma_t, bma_lo, bma_la = None, None, None, None
    if os.path.exists(BMA_FILE):
        with xr.open_dataset(BMA_FILE) as _ds:
            _vars = [v for v in _ds.data_vars if v != "spatial_ref"]
        for v in _vars:
            bma_d, bma_t, bma_lo, bma_la = load_nc(BMA_FILE, v)
            if bma_d is not None: break
    if bma_d is not None:
        p, o = extract(bma_d, bma_t, bma_lo, bma_la, df_obs)
        r = calc_all(p, o, "BMA")
        if r: results.append(r)

    ml_d, ml_t, ml_lo, ml_la = load_nc(ML_FILE, "precip")
    if ml_d is not None:
        p, o = extract(ml_d, ml_t, ml_lo, ml_la, df_obs)
        r = calc_all(p, o, "XGBoost")
        if r: results.append(r)

    # 4. 表格输出
    print("\n" + "=" * 70)
    print(f"{'Model':<12} {'RMSE':>7} {'MAE':>7} {'R2':>6} {'KGE':>6} {'POD':>6} {'FAR':>6} {'CSI':>6} {'n':>6}")
    print("-" * 70)
    for r in results:
        print(f"{r['model']:<12} {r['RMSE']:>7.3f} {r['MAE']:>7.3f} {r['R2']:>6.3f} "
              f"{r['KGE']:>6.3f} {r['POD']:>6.3f} {r['FAR']:>6.3f} {r['CSI']:>6.3f} {r['n']:>6}")
    print("=" * 70)

    # 5. 单源最优推荐
    src_rows = [r for r in results if r["model"] in SOURCES]
    if src_rows:
        best = max(src_rows, key=lambda x: x["KGE"])
        print(f"\n单源最优: {best['model']} (KGE={best['KGE']:.3f}, RMSE={best['RMSE']:.3f})")

    csv = os.path.join(PROC, "contrast_results.csv")
    pd.DataFrame(results).to_csv(csv, index=False)
    print(f"\n结果已保存: {csv}")


if __name__ == "__main__":
    main()
