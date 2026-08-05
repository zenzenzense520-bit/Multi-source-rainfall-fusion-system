"""Full-grid inference with trained two-stage XGBoost models"""

import os, json, warnings, numpy as np, pandas as pd, xarray as xr, rioxarray
from datetime import datetime
from scipy.spatial import cKDTree
from xgboost import XGBClassifier, XGBRegressor
from config import *
from utils.shared_functions import rolling_sum_exclusive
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

# ------------------------------------------------------------------
# 3. Load source NCs -> numpy arrays with time axes
# ------------------------------------------------------------------

def load_sources():
    """Return dict: name -> (data: TxHxW, times: datetime64)"""
    sources = {}
    for name, cfg in DATA_SOURCES.items():
        path = os.path.join(CLIP, cfg["file"])
        if not os.path.exists(path):
            continue
        ds = xr.open_dataset(path)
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
# 5. Inference per timestep
# ------------------------------------------------------------------

def infer_timestep(clf, reg, static_feat, src_fields, acc_fields, hour, n_cells):
    """Run one timestep: returns (intensity_field, prob_field)"""
    src_mat = np.column_stack(src_fields)
    acc_mat = np.column_stack(acc_fields) if acc_fields else np.empty((n_cells, 0))

    hour_col = np.full((n_cells, 1), hour, dtype=np.float32)

    full_X = np.concatenate([src_mat, acc_mat, static_feat, hour_col], axis=1)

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

    return intensity.reshape(H, W), prob.reshape(H, W)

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
    for ti in range(n_t):
        t_ns = ref_times[ti]
        t_dt = pd.Timestamp(t_ns)
        month, hour = t_dt.month, t_dt.hour

        src_fields, acc_fields = [], []
        src_names = list(sources.keys())
        for name in src_names:
            data, src_times = sources[name]
            idx = np.argmin(np.abs(src_times.astype("int64") - int(t_ns)))
            src_fields.append(data[idx].ravel())

            cum = source_cumsum[name]
            for w in ACC_WINDOWS:
                if idx < w:
                    acc_vals = cum[idx].ravel()
                else:
                    acc_vals = (cum[idx] - cum[idx - w]).ravel()
                acc_fields.append(acc_vals)

        I, P = infer_timestep(clf, reg, static_feat, src_fields, acc_fields, hour, n_cells)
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
    ds_out.to_netcdf(os.path.join(OUT_DIR, "precip_ml.nc"))
    print("     precip_ml.nc saved (%d steps)" % n_t, flush=True)

    # Save feature names used
    with open(os.path.join(OUT_DIR, "predict_done.json"), "w") as f:
        json.dump({"n_timesteps": n_t, "grid": [H, W]}, f)

    print("[DONE] Inference complete.", flush=True)


if __name__ == "__main__":
    main()
