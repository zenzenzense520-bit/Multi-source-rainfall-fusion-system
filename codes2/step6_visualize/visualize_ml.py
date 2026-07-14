#!/usr/bin/env python
# coding: utf-8
"""visualize_ml.py - Visualize XGBoost ML precipitation fusion results."""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "codes2"))
from utils.shared_functions import get_base_dir

warnings.filterwarnings("ignore")

BASE = get_base_dir()
NC_PATH = os.path.join(BASE, r"processed1\ml_model\precip_ml.nc")
SHP_PATH = os.path.join(BASE, r"DATA\shp\beijing_cgcs2000.shp")
OUT_DIR = os.path.join(BASE, r"processed1\vis_output")
ENGINE = "h5netcdf"
os.makedirs(OUT_DIR, exist_ok=True)

def load_data():
    ds = xr.open_dataset(NC_PATH, engine=ENGINE)
    gdf = gpd.read_file(SHP_PATH)
    return ds, gdf

def find_peaks(ds, n=6):
    max_per_t = ds["precip"].max(dim=["lat", "lon"]).values
    idx = np.argsort(max_per_t)[-n:][::-1]
    return [(int(i), str(ds.time.values[i])[:16], float(max_per_t[i])) for i in idx]

def precip_cmap():
    colors = ["#ffffff", "#d9f0d3", "#a6dba0", "#5aae61",
              "#1b7837", "#c2a5cf", "#9970ab", "#762a83",
              "#40004b", "#d73027", "#a50026", "#67001f"]
    return mcolors.ListedColormap(colors)

def precip_norm():
    bounds = [0, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 80, 100, 150]
    return mcolors.BoundaryNorm(bounds, precip_cmap().N)

def plot_spatial(ds, gdf, ti, outpath, title_suffix=""):
    fig, ax = plt.subplots(figsize=(10, 8))
    da = ds["precip"].isel(time=ti)
    lon, lat = ds.lon.values, ds.lat.values
    im = ax.pcolormesh(lon, lat, da.values, cmap=precip_cmap(), norm=precip_norm(), shading="auto")
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.8)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("ML Fusion Precipitation\n%s" % title_suffix)
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Precipitation (mm/h)")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()
    print("  Saved: %s" % outpath)

def plot_accumulated(ds, gdf, outpath):
    fig, ax = plt.subplots(figsize=(10, 8))
    acc = ds["precip"].sum(dim="time").values
    lon, lat = ds.lon.values, ds.lat.values
    im = ax.pcolormesh(lon, lat, acc, cmap="YlGnBu", shading="auto", vmin=0)
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.8)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Accumulated Precipitation (ML Fusion)\n2025-07-22 to 2025-08-02")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Accumulated (mm)")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()
    print("  Saved: %s" % outpath)

def plot_timeseries(ds, outpath):
    fig, ax = plt.subplots(figsize=(14, 5))
    times = pd.to_datetime(ds.time.values)
    mean_p = ds["precip"].mean(dim=["lat", "lon"]).values
    max_p = ds["precip"].max(dim=["lat", "lon"]).values
    ax.fill_between(times, mean_p, alpha=0.3, color="steelblue", label="Grid-mean")
    ax.plot(times, mean_p, color="steelblue", linewidth=1)
    ax.plot(times, max_p, color="crimson", linewidth=1, label="Grid-max")
    ax.set_xlabel("Time"); ax.set_ylabel("Precipitation (mm/h)")
    ax.set_title("ML Fusion: Temporal Evolution")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()
    print("  Saved: %s" % outpath)

def plot_probability(ds, gdf, ti, outpath, title_suffix=""):
    fig, ax = plt.subplots(figsize=(10, 8))
    da = ds["probability"].isel(time=ti)
    lon, lat = ds.lon.values, ds.lat.values
    im = ax.pcolormesh(lon, lat, da.values, cmap="RdYlGn_r", vmin=0, vmax=1, shading="auto")
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.8)
    ax.set_xlim(lon.min(), lon.max()); ax.set_ylim(lat.min(), lat.max())
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Rain Probability\n%s" % title_suffix)
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Probability")
    plt.tight_layout(); plt.savefig(outpath, dpi=150); plt.close()
    print("  Saved: %s" % outpath)

def main():
    print("[START] ML Visualization")
    ds, gdf = load_data()
    print("\n[1] Finding peak precipitation timesteps...")
    peaks = find_peaks(ds, n=6)
    for idx, tstr, val in peaks:
        print("  %s: max=%.2f mm/h" % (tstr, val))
        tfile = tstr.replace(":", "-")
        plot_spatial(ds, gdf, idx, os.path.join(OUT_DIR, "spatial_peak_%s.png" % tfile), tstr)
        plot_probability(ds, gdf, idx, os.path.join(OUT_DIR, "prob_peak_%s.png" % tfile), tstr)
    print("\n[2] Plotting accumulated precipitation...")
    plot_accumulated(ds, gdf, os.path.join(OUT_DIR, "accumulated_precip.png"))
    print("\n[3] Plotting time series...")
    plot_timeseries(ds, os.path.join(OUT_DIR, "timeseries.png"))
    print("\n[4] Generating animation frames (every 6h)...")
    n_t = len(ds.time)
    for ti in range(0, n_t, 6):
        tstr = str(ds.time.values[ti])[:16].replace(":", "-")
        plot_spatial(ds, gdf, ti, os.path.join(OUT_DIR, "frame_%s.png" % tstr), str(ds.time.values[ti])[:16])
    ds.close()
    print("\n[DONE] All outputs in: %s" % OUT_DIR)

if __name__ == "__main__":
    main()
