import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "codes2"))
from utils.shared_functions import get_base_dir

BASE = get_base_dir()

DATA = os.path.join(BASE, "DATA")
PROC = os.path.join(BASE, "processed1")
CLIP = os.path.join(PROC, "clipped_v2")
DEM_DIR = os.path.join(DATA, "DEM_related")
SHP = os.path.join(DATA, "shp", "beijing_cgcs2000.shp")

DATA_SOURCES = {
    "radar": {"file": "rr_forecast_1h_clipped.nc", "var": "rr_precip"},
    "dl": {"file": "dl_forecast_clipped.nc", "var": "dl_precip"},
    "ec": {"file": "ec_forecast_clipped.nc", "var": "ec_precip"},
    "wg": {"file": "wg_forecast_1h_clipped.nc", "var": "wg_precip"},
    # caiyun skipped — 2023 only, no overlap with observations
}

TERRAIN_FILES = [
    "elevation_aligned.tif",
    "slope_aligned.tif",
    "aspect_aligned.tif",
    "roughness_aligned.tif",
    "tpi_aligned.tif",
    "tri_aligned.tif",
]

TERRAIN_NAMES = ["elev", "slope", "rough", "tpi", "tri"]

STATION_FILE = os.path.join(DATA, "卢亚静-257气象.xlsx")
EVENT_DIR = os.path.join(DATA, "2025年多场次")

OUT_DIR = os.path.join(PROC, "ml_model")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_CRS = "EPSG:4490"
GRID_SHAPE = (358, 465)
RAIN_THRESHOLD = 0.1

XGB_PARAMS_CLF = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}

XGB_PARAMS_REG = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}
