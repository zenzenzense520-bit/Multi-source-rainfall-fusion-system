"""Fast data loading: numpy-based extraction instead of xarray sel"""

import os, warnings, numpy as np, pandas as pd, xarray as xr, rioxarray
from scipy.spatial import cKDTree
from config import *
from utils.shared_functions import rolling_sum_exclusive, load_station_data
warnings.filterwarnings("ignore")


def load_terrain():
    """Return {name: flat_array_HW}, lon_grid, lat_grid"""
    files = {
        "elev": "elevation_aligned.tif",
        "slope": "slope_aligned.tif",
        "rough": "roughness_aligned.tif",
        "tpi": "tpi_aligned.tif",
        "tri": "tri_aligned.tif",
    }
    out, lon, lat = {}, None, None
    for key, fname in files.items():
        if not os.path.exists(os.path.join(DEM_DIR, fname)):
            os.makedirs(DEM_DIR, exist_ok=True)
            raise FileNotFoundError("Missing %s" % fname)
        da = rioxarray.open_rasterio(os.path.join(DEM_DIR, fname)).squeeze()
        if lon is None:
            lon, lat = da.x.values, da.y.values
        out[key] = np.nan_to_num(da.values.ravel(), 0)
        da.close()
    return out, lon, lat


def _open_nc_fallback(path):
    try:
        return xr.open_dataset(path, engine="h5netcdf")
    except Exception:
        return xr.open_dataset(path)


def _load_source_np(name):
    """Load a source NC, return (data: T x H x W, times: datetime64 array, H, W)"""
    cfg = DATA_SOURCES[name]
    path = os.path.join(CLIP, cfg["file"])
    if not os.path.exists(path):
        return None
    ds = _open_nc_fallback(path)
    da = ds[cfg["var"]]
    # Ensure 3D: (time, lat, lon) or (time, lon, lat)
    if len(da.dims) != 3:
        da = da.squeeze()
    # Determine axis order
    dims = list(da.dims)
    t_dim = dims.index("time")
    # The other two are spatial
    spatial = [d for d in dims if d != "time"]
    # Rename if needed for consistent order
    rename = {}
    for d in spatial:
        if d == "x":
            rename["x"] = "lon"
        elif d == "y":
            rename["y"] = "lat"
    if rename:
        da = da.rename(rename)
    # Get values ensuring (time, lat, lon) or (time, lon, lat)
    data = da.values
    times = da.time.values.astype("datetime64[ns]")
    H = len(da.lat) if "lat" in da.dims else 0
    W = len(da.lon) if "lon" in da.dims else 0
    ds.close()
    # Transpose to (time, H, W) where H=lat, W=lon
    if dims[t_dim] == "time" and len(dims) == 3:
        # Find lat index and lon index
        li = dims.index("lat") if "lat" in dims else -1
        loi = dims.index("lon") if "lon" in dims else -1
        if li >= 0 and loi >= 0:
            data = np.transpose(data, (t_dim, li, loi))
    return data, times, H, W


def build_dataset(stn_path=None, return_times=False):
    """Build X, y. Uses numpy+cKDTree for fast extraction."""
    if stn_path is None:
        stn_path = STATION_FILE

    print("[1] Loading stations ...", flush=True)
    df = load_station_data(stn_path)
    print("     %d records" % len(df), flush=True)

    print("[2] Loading terrain + grid ...", flush=True)
    terrain, lon_grid, lat_grid = load_terrain()
    n_lon, n_lat = len(lon_grid), len(lat_grid)
    print("     grid %d x %d" % (n_lon, n_lat), flush=True)

    # Build spatial index: map (lon, lat) -> (row_idx, col_idx) in HxW grid
    xx, yy = np.meshgrid(lon_grid, lat_grid)
    grid_tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]))
    # Map each station to nearest grid cell (once)
    stn_xy = np.column_stack([df["lon"].values, df["lat"].values])
    _, stn_flat_idx = grid_tree.query(stn_xy)
    stn_row = stn_flat_idx // n_lon  # lat index
    stn_col = stn_flat_idx % n_lon   # lon index

    # Terrain lookup per station
    for k, v in terrain.items():
        df[k] = v[stn_flat_idx]

    # Temporal features
    stn_times_ns = df["time"].values.astype("datetime64[ns]")
    hour = df["time"].dt.hour.astype(np.int32)
    df["hour"] = hour
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)

    print("[3] Extracting source values ...", flush=True)
    src_cols, acc_cols, trend_cols = [], [], []
    for name in DATA_SOURCES:
        result = _load_source_np(name)
        if result is None:
            print("     [SKIP] %s" % name, flush=True)
            continue
        data, src_times, H, W = result
        print("     %s: T=%d H=%d W=%d" % (name, data.shape[0], H, W), flush=True)

        t_idx = np.searchsorted(src_times.astype("int64"), stn_times_ns.astype("int64"))
        t_idx = np.clip(t_idx, 0, len(src_times) - 1)
        diff = np.abs(src_times[t_idx].astype("int64") - stn_times_ns.astype("int64"))
        t_idx[diff > 86400 * 1e9] = -1

        valid = t_idx >= 0

        vals = np.full(len(df), np.nan, dtype=np.float32)
        prev_vals = np.full(len(df), np.nan, dtype=np.float32)
        if valid.any():
            vals[valid] = data[t_idx[valid], stn_row[valid], stn_col[valid]]
            prev_t = np.clip(t_idx[valid] - 1, 0, len(src_times) - 1)
            prev_vals[valid] = data[prev_t, stn_row[valid], stn_col[valid]]
        col_name = "src_" + name
        df[col_name] = vals
        src_cols.append(col_name)

        delta_name = f"delta_1h_{name}"
        df[delta_name] = vals - prev_vals
        trend_cols.append(delta_name)

        for w in ACC_WINDOWS:
            acc = rolling_sum_exclusive(data, w)
            acc_vals = np.full(len(df), np.nan, dtype=np.float32)
            if valid.any():
                acc_vals[valid] = acc[t_idx[valid], stn_row[valid], stn_col[valid]]
            acc_name = f"acc_{w}h_{name}"
            df[acc_name] = acc_vals
            acc_cols.append(acc_name)

    df = df.dropna(subset=src_cols, how="any")
    print("     after source drop: %d records" % len(df), flush=True)

    print("[4] Assembling feature matrix ...", flush=True)
    t_cols = [k for k in terrain]
    feat_cols = src_cols + acc_cols + trend_cols + t_cols + ["lon", "lat", "hour_sin", "hour_cos"]
    X = df[feat_cols].values.astype(np.float32)
    y = df["obs"].values.astype(np.float32)
    times = df["time"].values.astype("datetime64[ns]")
    print("     X: %d x %d" % X.shape, flush=True)
    if return_times:
        return X, y, feat_cols, times
    return X, y, feat_cols
