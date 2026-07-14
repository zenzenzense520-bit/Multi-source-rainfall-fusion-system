"""Evaluate ML product vs observations, compare with BMA baseline"""

import os, warnings, json, numpy as np, pandas as pd, xarray as xr
from sklearn.metrics import mean_squared_error, r2_score
from config import *
warnings.filterwarnings("ignore")

OBS_FILE = STATION_FILE
ML_FILE = os.path.join(OUT_DIR, "precip_ml.nc")
BMA_FILE = os.path.join(PROC, "final_product", "precip_bma_final.nc")


def load_observations():
    """Load observations, return long DataFrame"""
    df = pd.read_excel(OBS_FILE)
    df.columns = [str(c).strip() for c in df.columns]
    meta = list(df.columns[:4])
    tc = list(df.columns[4:])
    long = df.melt(id_vars=meta, value_vars=tc, var_name="ts", value_name="obs")
    rename = {meta[0]: "sid", meta[2]: "lon", meta[3]: "lat"}
    long.rename(columns=rename, inplace=True)
    long["time"] = pd.to_datetime(long["ts"], errors="coerce")
    long["obs"] = pd.to_numeric(long["obs"], errors="coerce")
    long = long.dropna(subset=["time", "obs"])
    return long


def extract_at_stations_np(data, times, lon_grid, lat_grid, df_stn, label):
    """Numpy-based extraction: (pred, obs) at station locations"""
    from scipy.spatial import cKDTree
    # Spatial index
    xx, yy = np.meshgrid(lon_grid, lat_grid)
    tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]))
    stn_xy = np.column_stack([df_stn["lon"].values, df_stn["lat"].values])
    _, flat_idx = tree.query(stn_xy)
    stn_row = flat_idx // len(lon_grid)
    stn_col = flat_idx % len(lon_grid)

    # Temporal match
    stn_ns = df_stn["time"].values.astype("datetime64[ns]").astype("int64")
    src_ns = times.astype("int64")
    t_idx = np.searchsorted(src_ns, stn_ns)
    t_idx = np.clip(t_idx, 0, len(src_ns) - 1)
    diff = np.abs(src_ns[t_idx] - stn_ns)
    t_idx[diff > 86400 * 1e9] = -1

    pred = np.full(len(df_stn), np.nan, dtype=np.float32)
    valid = t_idx >= 0
    if valid.any():
        pred[valid] = data[t_idx[valid], stn_row[valid], stn_col[valid]]
    obs = df_stn["obs"].values.astype(np.float32)
    mask = np.isfinite(pred) & np.isfinite(obs) & (pred >= 0)
    return pred[mask], obs[mask]


def extract_nc_at_stations(nc_path, var, df_stn, label):
    """Load NC and extract at stations"""
    if not os.path.exists(nc_path):
        return None, None
    ds = xr.open_dataset(nc_path)
    da = ds[var]
    data = da.values
    # Ensure data is 3D: (time, lat, lon)
    if len(data.shape) != 3:
        data = np.squeeze(data)
        if len(data.shape) != 3:
            ds.close()
            return None, None
    # Get spatial coords
    dims = list(da.dims)
    if "lon" in da.coords:
        lon_grid = da.lon.values
    elif "x" in da.coords:
        lon_grid = da.x.values
    else:
        ds.close()
        return None, None
    if "lat" in da.coords:
        lat_grid = da.lat.values
    elif "y" in da.coords:
        lat_grid = da.y.values
    else:
        ds.close()
        return None, None

    times = da.time.values.astype("datetime64[ns]")

    # Transpose to (time, lat, lon) if needed
    if dims.index("lat") > dims.index("lon"):
        data = np.transpose(data, (0, 2, 1))

    ds.close()
    return extract_at_stations_np(data, times, lon_grid, lat_grid, df_stn, label)


def calc_metrics(pred, obs, label):
    """Print metrics table row"""
    mask = np.isfinite(pred) & np.isfinite(obs) & (pred >= 0)
    pred, obs = pred[mask], obs[mask]
    if len(pred) == 0: return None

    rmse = np.sqrt(mean_squared_error(obs, pred))
    mae = np.mean(np.abs(pred - obs))
    bias = np.mean(pred - obs)
    r2 = r2_score(obs, pred)
    n = len(pred)

    print("  %-12s RMSE=%.4f  MAE=%.4f  Bias=%.4f  R2=%.3f  n=%d" % (label, rmse, mae, bias, r2, n))
    return {"model": label, "RMSE": round(rmse, 4), "MAE": round(mae, 4),
            "Bias": round(bias, 4), "R2": round(r2, 3), "n": n}


def main():
    print("=" * 60)
    print("ML Product Evaluation")
    print("=" * 60)

    print("\n[1] Loading observations ...", flush=True)
    df_obs = load_observations()
    print("     %d records" % len(df_obs), flush=True)

    results = []

    # ML product
    if os.path.exists(ML_FILE):
        print("\n[2] ML product evaluation ...", flush=True)
        p, o = extract_nc_at_stations(ML_FILE, "precip", df_obs, "ML")
        if p is not None:
            r = calc_metrics(p, o, "XGBoost")
            if r: results.append(r)

    # Raw sources
    print("\n[3] Raw source evaluation ...", flush=True)
    for name, cfg in DATA_SOURCES.items():
        path = os.path.join(CLIP, cfg["file"])
        p, o = extract_nc_at_stations(path, cfg["var"], df_obs, name)
        if p is not None:
            r = calc_metrics(p, o, name)
            if r: results.append(r)

    # BMA product
    if os.path.exists(BMA_FILE):
        print("\n[4] BMA product evaluation ...", flush=True)
        ds = xr.open_dataset(BMA_FILE)
        vars = list(ds.data_vars)
        ds.close()
        target = [v for v in vars if v != "spatial_ref" and ("precip" in v or "rain" in v or "bma" in v.lower())]
        if target:
            p, o = extract_nc_at_stations(BMA_FILE, target[0], df_obs, "BMA")
            if p is not None:
                r = calc_metrics(p, o, "BMA")
                if r: results.append(r)

    # Summary table
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print("%-12s %8s %8s %8s %6s %8s" % ("Model", "RMSE", "MAE", "Bias", "R2", "n"))
    print("-" * 60)
    for r in results:
        print("%-12s %8.4f %8.4f %8.4f %6.3f %8d" %
              (r["model"], r["RMSE"], r["MAE"], r["Bias"], r["R2"], r["n"]))

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "eval_results.csv")
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print("\n     Saved: %s" % csv_path)

    # Scatter plot
    print("\n[5] Generating scatter plot ...", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        datasets = []
        p_ml, o_all = extract_nc_at_stations(ML_FILE, "precip", df_obs, "ML")
        if p_ml is not None: datasets.append(("XGBoost", p_ml, o_all))

        for name, cfg in DATA_SOURCES.items():
            path = os.path.join(CLIP, cfg["file"])
            p, o = extract_nc_at_stations(path, cfg["var"], df_obs, name)
            if p is not None: datasets.append((name, p, o))

        for idx, (label, pred, obs) in enumerate(datasets):
            if idx >= 3: break
            ax = axes[idx]
            valid = np.isfinite(pred) & np.isfinite(obs) & (pred >= 0) & (obs >= 0)
            pv, ov = pred[valid], obs[valid]
            h = ax.hist2d(ov, pv, bins=100, norm=LogNorm(), cmap="Blues", range=[[0, 30], [0, 30]])
            ax.plot([0, 30], [0, 30], "r--", lw=1)
            ax.set_xlabel("Observed (mm/h)")
            ax.set_ylabel("Predicted (mm/h)")
            ax.set_title("%s (n=%d)" % (label, len(pv)))
            ax.set_xlim(0, 20)
            ax.set_ylim(0, 20)
            plt.colorbar(h[3], ax=ax, label="Count")

        plt.tight_layout()
        plot_path = os.path.join(OUT_DIR, "eval_scatter.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print("     Saved: %s" % plot_path)
    except Exception as e:
        print("     Plot failed: %s" % e)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
