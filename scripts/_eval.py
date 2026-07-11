import os, numpy as np, pandas as pd, xarray as xr

base = r"D:\dachuang\processed1"
station_path = r"D:\dachuang\DATA\卢亚静-257气象.xlsx"

# Load station data
df = pd.read_excel(station_path)
df.columns = [str(c).strip() for c in df.columns]
id_vars = df.columns[:4]
time_cols = df.columns[4:]
df_long = df.melt(id_vars=id_vars, value_vars=time_cols, var_name="time_str", value_name="obs")
rename_map = {df.columns[0]: "sid", df.columns[2]: "lon", df.columns[3]: "lat"}
df_long.rename(columns=rename_map, inplace=True)
df_long["time"] = pd.to_datetime(df_long["time_str"], errors="coerce")
df_long["obs"] = pd.to_numeric(df_long["obs"], errors="coerce")
stn = df_long.dropna(subset=["time", "obs"])

def calc_metrics(da, df_stn):
    if "x" in da.dims: da = da.rename({"x": "lon", "y": "lat"})
    t_min = pd.Timestamp(da.time.values.min()); t_max = pd.Timestamp(da.time.values.max())
    df_sub = df_stn[(df_stn["time"] >= t_min) & (df_stn["time"] <= t_max)]
    if df_sub.empty: return None
    lons = xr.DataArray(df_sub["lon"].values, dims="p")
    lats = xr.DataArray(df_sub["lat"].values, dims="p")
    times = xr.DataArray(df_sub["time"].values, dims="p")
    try:
        m = da.sel(lon=lons, lat=lats, time=times, method="nearest").values
    except: return None
    o = df_sub["obs"].values
    mask = np.isfinite(m) & np.isfinite(o)
    m, o = m[mask], o[mask]
    if len(m) < 10: return None
    return {"RMSE": round(float(np.sqrt(np.mean((m-o)**2))),4),
            "Bias": round(float(np.mean(m-o)),4),
            "Corr": round(float(np.corrcoef(m,o)[0,1] if len(m)>1 else 0),4),
            "N": len(m)}

def open_nc(filepath, varname):
    if not os.path.exists(filepath): return None
    ds = xr.open_dataset(filepath)
    if varname in ds: da = ds[varname]
    else:
        real = [v for v in ds.data_vars if v not in ("spatial_ref",)]
        if not real: return None
        da = ds[real[0]]
    if "band" in da.dims: da = da.squeeze("band", drop=True)
    return da

# Define sources and stages with exact paths
entries = [
    # radar
    ("radar", "Raw",    os.path.join(base, "clipped_v2", "rr_forecast_1h_clipped.nc"), "rr_precip"),
    ("radar", "VGLM",   os.path.join(base, "VGLM", "corrected_nc", "radar_vglm.nc"), "rr_precip_vglm"),
    ("radar", "PDF",    os.path.join(base, "PDF", "final_nc", "radar_final.nc"), "radar_final"),
    # dl
    ("dl",    "Raw",    os.path.join(base, "clipped_v2", "dl_forecast_clipped.nc"), "dl_precip"),
    ("dl",    "VGLM",   os.path.join(base, "VGLM", "corrected_nc", "dl_vglm.nc"), "dl_precip_vglm"),
    ("dl",    "PDF",    os.path.join(base, "PDF", "final_nc", "dl_final.nc"), "dl_final"),
    # ec
    ("ec",    "Raw",    os.path.join(base, "clipped_v2", "ec_forecast_clipped.nc"), "ec_precip"),
    ("ec",    "VGLM",   os.path.join(base, "VGLM", "corrected_nc", "ec_vglm.nc"), "ec_precip_vglm"),
    ("ec",    "PDF",    os.path.join(base, "PDF", "final_nc", "ec_final.nc"), "ec_final"),
    # wg
    ("wg",    "Raw",    os.path.join(base, "clipped_v2", "wg_forecast_1h_clipped.nc"), "wg_precip"),
    ("wg",    "VGLM",   os.path.join(base, "VGLM", "corrected_nc", "wg_vglm.nc"), "wg_precip_vglm"),
    ("wg",    "PDF",    os.path.join(base, "PDF", "final_nc", "wg_final.nc"), "wg_final"),
    # BMA
    ("BMA",   "Product", os.path.join(base, "final_product", "precip_bma_final.nc"), "precip"),
]

results = []
for src, stage, filepath, varname in entries:
    da = open_nc(filepath, varname)
    if da is None:
        results.append({"Source": src, "Stage": stage, "File": os.path.basename(filepath),
                        "RMSE": "", "Corr": "", "Bias": "", "N": 0, "Status": "Missing"})
        continue
    m = calc_metrics(da, stn)
    if m:
        results.append({"Source": src, "Stage": stage, "File": os.path.basename(filepath),
                        **m, "Status": "OK"})
    else:
        results.append({"Source": src, "Stage": stage, "File": os.path.basename(filepath),
                        "RMSE": "", "Corr": "", "Bias": "", "N": 0, "Status": "NoOverlap"})

print(f"{'Source':<6} {'Stage':<8} {'RMSE':<10} {'Corr':<8} {'Bias':<10} {'N':<6} {'Status'}")
print("-"*65)
for r in results:
    print(f"{r['Source']:<6} {r['Stage']:<8} {str(r['RMSE']):<10} {str(r['Corr']):<8} {str(r['Bias']):<10} {r['N']:<6} {r['Status']}")

out_path = r"D:\dachuang\final_accuracy_report.csv"
pd.DataFrame(results).to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")
