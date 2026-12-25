"""Full-grid inference with trained two-stage XGBoost models"""

import os, json, warnings, tempfile, numpy as np, pandas as pd, xarray as xr, rioxarray
from datetime import datetime
from scipy.spatial import cKDTree
from xgboost import XGBClassifier, XGBRegressor
from config import *
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. Load models
# ------------------------------------------------------------------

def load_models():
    clf = XGBClassifier()
    clf.load_model(os.path.join(OUT_DIR, "xgb_classifier.json"))
    reg = XGBRegressor()
    reg.load_model(os.path.join(OUT_DIR, "xgb_intensity.json"))
    return clf, reg

# ------------------------------------------------------------------
# 2. Load static features (terrain + lon/lat grid)
# ------------------------------------------------------------------

def load_static_features():
    """Return static_feat matrix (N_cells x 7), lon_grid, lat_grid"""
    files = {
        "elev": "elevation_aligned.tif",
        "slope": "slope_aligned.tif",
        "rough": "roughness_aligned.tif",
        "tpi": "tpi_aligned.tif",
        "tri": "tri_aligned.tif",
    }
    lon, lat = None, None
    feat_list = []
    for key, fname in files.items():
        da = rioxarray.open_rasterio(os.path.join(DEM_DIR, fname)).squeeze()
        if lon is None:
            lon, lat = da.x.values, da.y.values
        feat_list.append(np.nan_to_num(da.values.ravel(), 0))
        da.close()

    # lon/lat grid (flattened)
    xx, yy = np.meshgrid(lon, lat)
    feat_list.append(xx.ravel())
    feat_list.append(yy.ravel())

    static = np.column_stack(feat_list).astype(np.float32)
    return static, lon, lat, (len(lat), len(lon))


def _cyclic_hour_features(hour: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将小时编码为周期特征，避免 23 与 0 之间被当作相隔 23h。"""
    h = np.asarray(hour, dtype=np.float32)
    return np.sin(2.0 * np.pi * h / 24.0), np.cos(2.0 * np.pi * h / 24.0)

# ------------------------------------------------------------------
# 3. Load source NCs -> numpy arrays with time axes
# ------------------------------------------------------------------

def _open_nc_fallback(path):
    try:
        return xr.open_dataset(path, engine="h5netcdf")
    except Exception:
        return xr.open_dataset(path)


def load_sources():
    """Return dict: name -> (data: TxHxW, times: datetime64)"""
    sources = {}
    for name, cfg in DATA_SOURCES.items():
        path = os.path.join(CLIP, cfg["file"])
        if not os.path.exists(path):
            continue
        ds = _open_nc_fallback(path)
        da = ds[cfg["var"]]
        data = da.values  # (time, lat, lon) or (time, lon, lat)
        times = da.time.values.astype("datetime64[ns]")
        # Ensure (time, lat, lon) shape
        dims = list(da.dims)
        if dims.index("lat") > dims.index("lon"):
            data = np.transpose(data, (0, 2, 1))  # swap lat/lon
        sources[name] = (data, times)
        ds.close()
    return sources

# ------------------------------------------------------------------
# 4. Time alignment: radar reference timeline
# ------------------------------------------------------------------

def build_ref_timeline(sources):
    """Use radar time axis as reference, return sorted unique times"""
    radar = sources.get("radar")
    if radar is None:
        raise ValueError("No radar source for reference timeline")
    return radar[1]

# ------------------------------------------------------------------
# 5. Prediction matrix construction
# ------------------------------------------------------------------

def build_prediction_matrix(src_fields, acc_fields, trend_fields, static_feat, hour, n_cells):
    """Build the model input matrix for one timestep.

    Layout:
    [source values] + [accumulated windows] + [1h trend deltas] + [static features] + [hour_sin, hour_cos]
    """
    n_src = len(src_fields)
    n_acc = len(acc_fields) if acc_fields else 0
    n_trend = len(trend_fields) if trend_fields else 0
    n_static = static_feat.shape[1]
    hour_sin, hour_cos = _cyclic_hour_features(hour)
    feature_count = n_src + n_acc + n_trend + n_static + 2
    full_X = np.empty((n_cells, feature_count), dtype=np.float32)

    for col_idx, field in enumerate(src_fields):
        full_X[:, col_idx] = field

    offset = n_src
    for col_idx, field in enumerate(acc_fields or []):
        full_X[:, offset + col_idx] = field

    offset += n_acc
    for col_idx, field in enumerate(trend_fields or []):
        full_X[:, offset + col_idx] = field

    offset += n_trend
    full_X[:, offset:offset + n_static] = static_feat
    full_X[:, -2] = hour_sin
    full_X[:, -1] = hour_cos
    return full_X


def prepare_timestep_fields(sources, source_cumsum, reference_time):
    """Prepare source, windowed, and 1h-trend features for a single reference timestamp.

    修改说明：累计窗口严格对齐训练端 rolling_sum_exclusive 语义（仅累加 time_index 之前
    的 window 个历史时次，不含当前时次），修复推理端比训练端错位 1 小时的数据泄露问题。
    """
    src_fields = []
    acc_fields = []
    trend_fields = []
    ref_ns = int(np.asarray(reference_time, dtype="datetime64[ns]").astype("int64"))
    for name, (data, source_times) in sources.items():
        source_time_ns = source_times.astype("datetime64[ns]").astype("int64")
        time_index = int(np.argmin(np.abs(source_time_ns - ref_ns)))
        src_fields.append(data[time_index].ravel().astype(np.float32, copy=False))

        prev_index = max(0, time_index - 1)
        trend_fields.append((data[time_index] - data[prev_index]).ravel().astype(np.float32, copy=False))

        cumulative = source_cumsum[name]
        for window in ACC_WINDOWS:
            if window <= 0 or time_index == 0:
                acc_fields.append(np.zeros(data[time_index].size, dtype=np.float32))
            elif time_index <= window:
                acc_fields.append(cumulative[time_index - 1].ravel().astype(np.float32, copy=False))
            else:
                acc_fields.append(
                    (cumulative[time_index - 1] - cumulative[time_index - 1 - window]).ravel().astype(np.float32, copy=False)
                )
    return src_fields, acc_fields, trend_fields


def infer_timestep(clf, reg, static_feat, src_fields, acc_fields, trend_fields, hour, n_cells, grid_shape=None):
    """Run one timestep: returns (intensity_field, prob_field).

    修改说明：新增显式 grid_shape 参数以消除对模块全局 H/W 的隐式依赖（仍向下兼容旧调用）。
    """
    if grid_shape is None:
        if "H" not in globals() or "W" not in globals():
            raise ValueError("grid_shape 未传入且模块全局 H/W 未初始化")
        height, width = H, W
    else:
        height, width = grid_shape

    full_X = build_prediction_matrix(src_fields, acc_fields, trend_fields, static_feat, hour, n_cells)

    # Classifier
    prob = clf.predict_proba(full_X)[:, 1]  # (N_cells,)
    pred_bin = (prob >= 0.5).astype(int)

    # Regressor on rain cells only
    intensity = np.zeros(n_cells, dtype=np.float32)
    if pred_bin.sum() > 0:
        mask = pred_bin == 1
        pred = reg.predict(full_X[mask])
        pred = np.clip(pred, 0, None)
        intensity[mask] = pred

    return intensity.reshape(height, width), prob.reshape(height, width)

# ------------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------------

def main():
    global H, W
    print("[1] Loading models ...", flush=True)
    clf, reg = load_models()

    print("[2] Loading static features ...", flush=True)
    static_feat, lon_grid, lat_grid, (H, W) = load_static_features()
    n_cells = H * W
    print("     grid %d x %d = %d cells" % (H, W, n_cells), flush=True)

    print("[3] Loading source data ...", flush=True)
    sources = load_sources()
    print("     loaded: %s" % list(sources.keys()), flush=True)

    # Precompute cumulative sums for temporal features
    source_cumsum = {}
    for name, (data, times) in sources.items():
        source_cumsum[name] = np.nancumsum(np.nan_to_num(data, 0), axis=0)

    ref_times = build_ref_timeline(sources)
    n_t = len(ref_times)
    print("     reference timeline: %d steps" % n_t, flush=True)

    # Pre-allocate output
    intensity_out = np.zeros((n_t, H, W), dtype=np.float32)
    prob_out = np.zeros((n_t, H, W), dtype=np.float32)

    print("[4] Grid inference ...", flush=True)
    for ti, t_ns in enumerate(ref_times):
        t_dt = pd.Timestamp(t_ns)
        month, hour = t_dt.month, t_dt.hour

        src_fields, acc_fields, trend_fields = prepare_timestep_fields(sources, source_cumsum, t_ns)
        I, P = infer_timestep(
            clf, reg, static_feat, src_fields, acc_fields, trend_fields,
            hour, n_cells, grid_shape=(H, W),
        )
        intensity_out[ti] = I
        prob_out[ti] = P

        if (ti + 1) % 20 == 0:
            print("     step %d/%d (%.1f%%)" % (ti + 1, n_t, (ti+1)/n_t*100), flush=True)

    # Save NC
    print("[5] Saving ...", flush=True)
    ds_out = xr.Dataset(
        {
            "precip": (["time", "lat", "lon"], intensity_out),
            "probability": (["time", "lat", "lon"], prob_out),
        },
        coords={
            "time": ref_times,
            "lat": lat_grid,
            "lon": lon_grid,
        },
    )
    ds_out.attrs.update({
        "title": "ML Precipitation Estimation (XGBoost Two-Stage)",
        "project": PROJECT_NAME,
        "version": VERSION,
        "Conventions": "CF-1.8",
        "date_created": datetime.now().isoformat(timespec="seconds"),
        "processing_stage": "ml_predict",
    })
    ds_out.rio.write_crs(TARGET_CRS, inplace=True)
    out_path = os.path.join(OUT_DIR, "precip_ml.nc")
    fd, tmp_path = tempfile.mkstemp(dir=OUT_DIR, suffix=".nc")
    os.close(fd)
    try:
        ds_out.to_netcdf(tmp_path, engine="h5netcdf")
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    print("     precip_ml.nc saved (%d steps)" % n_t, flush=True)

    # Save feature names used
    with open(os.path.join(OUT_DIR, "predict_done.json"), "w") as f:
        json.dump({"n_timesteps": n_t, "grid": [H, W]}, f)

    print("[DONE] Inference complete.", flush=True)


if __name__ == "__main__":
    main()
