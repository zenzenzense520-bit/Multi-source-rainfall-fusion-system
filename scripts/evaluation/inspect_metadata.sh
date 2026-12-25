#!/usr/bin/env bash
set -euo pipefail
# 修改：只读核对评估输入的时间、单位、维度与雷达原始影像元数据。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python - <<'PY'
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

root = Path.cwd()
station = root / "DATA/卢亚静-257气象.xlsx"
wide = pd.read_excel(station, nrows=3)
print("STATION", len(wide.columns), repr(wide.columns[4]), repr(wide.columns[-1]))
print("STATION_COORDS", wide.iloc[:3, 2:4].to_numpy().tolist())

sources = (
    ("radar", "rr_forecast_1h_clipped.nc", "rr_precip"),
    ("dl", "dl_forecast_clipped.nc", "dl_precip"),
    ("ec", "ec_forecast_clipped.nc", "ec_precip"),
    ("wg", "wg_forecast_1h_clipped.nc", "wg_precip"),
)
for name, filename, variable in sources:
    path = root / "processed1/clipped_v2" / filename
    with xr.open_dataset(path, engine="h5netcdf") as dataset:
        field = dataset[variable]
        times = pd.DatetimeIndex(field.time.values)
        gaps = Counter(str(gap) for gap in times[1:] - times[:-1])
        print("SOURCE", name, "dims", field.dims, "shape", field.shape)
        print("ATTRS", name, "dataset", dataset.attrs, "variable", field.attrs)
        print("TIME", name, times[0], times[-1], "count", len(times),
              "unique", times.is_unique, "monotonic", times.is_monotonic_increasing,
              "gaps", gaps.most_common(6), "attrs", field.time.attrs)
        for axis in ("x", "y", "lon", "lat"):
            if axis in field.coords:
                coord = field.coords[axis]
                print("COORD", name, axis, "range", float(coord.min()),
                      float(coord.max()), "attrs", coord.attrs)
        frame = np.asarray(field.isel(time=0).values, dtype=float)
        valid = frame[np.isfinite(frame)]
        if valid.size:
            print("FRAME0", name, "finite", valid.size, "wet", int((valid > 0.1).sum()),
                  "mean", float(valid.mean()), "p99", float(np.quantile(valid, 0.99)),
                  "max", float(valid.max()))

raw_dir = root / "DATA/compressed/测雨雷达2025-07-22 08_00_00-2025-08-01 23_59_00/weather"
raw = next(raw_dir.rglob("*RR_FOR_BJ*.tif"), None)
if raw is not None:
    with rasterio.open(raw) as raster:
        print("RAW_RADAR", raw.name, "descriptions", raster.descriptions,
              "units", raster.units, "tags", raster.tags(), "band_tags", raster.tags(1))
        tile = raster.read(1, out_shape=(min(256, raster.height), min(256, raster.width)),
                           masked=True)
        valid = np.asarray(tile.compressed(), dtype=float)
        if valid.size:
            print("RAW_RADAR_STATS", "mean", float(valid.mean()),
                  "p99", float(np.quantile(valid, 0.99)), "max", float(valid.max()))

# 修改：核对雷达同一有效时刻的多起报重复，以及评估样本中的数值量级。
validTimes = Counter()
hourFiles = Counter()
hourValidTimes = Counter()
for file in raw_dir.rglob("*RR_FOR_BJ*.tif"):
    stamps = re.findall(r"\d{12}", file.name)
    if len(stamps) != 2:
        continue
    timestamp = pd.to_datetime(stamps[-1], format="%Y%m%d%H%M")
    validTimes[timestamp] += 1
    hourFiles[timestamp.ceil("h")] += 1
for timestamp in validTimes:
    hourValidTimes[timestamp.ceil("h")] += 1
print("RAW_COUNTS", "files", sum(validTimes.values()), "uniqueValidTimes", len(validTimes),
      "duplicateValidTimes", sum(value > 1 for value in validTimes.values()),
      "maxRepeats", max(validTimes.values()))
print("RAW_HOUR_COUNTS", "mostFiles", hourFiles.most_common(5),
      "uniqueForThose", [(str(hour), hourValidTimes[hour]) for hour, _ in hourFiles.most_common(5)])

# 修改：从文件名检查各源的起报至有效时刻间隔，避免把 valid time 当成固定 lead。
rawSources = (
    ("radar", raw_dir, "*RR_FOR_BJ*.tif"),
    ("dl", root / "DATA/compressed/水利部短期预报2025-07-22 08_00_00-2025-08-01 23_59_00/weather", "*DL_FOR_BJ*.tif"),
    ("ec", root / "DATA/compressed/欧洲 EC2025-07-22 08_00_00-2025-08-01 23_59_00/weather", "*EC_FOR_BJ*.tif"),
    ("wg", root / "DATA/compressed/智能网格2025-07-22 08_00_00-2025-08-01 23_59_00/weather", "WG_FOR_BJ_SPVT_*.tif"),
)
for name, directory, pattern in rawSources:
    bestBase = {}
    total, futureBase = 0, 0
    for file in directory.rglob(pattern):
        stamps = re.findall(r"\d{12}", file.name)
        if len(stamps) != 2:
            continue
        base = pd.to_datetime(stamps[0], format="%Y%m%d%H%M")
        valid = pd.to_datetime(stamps[1], format="%Y%m%d%H%M")
        if base > valid:
            futureBase += 1
        if valid < wide.columns[4] or valid > wide.columns[-1]:
            continue
        total += 1
        if valid not in bestBase or base > bestBase[valid]:
            bestBase[valid] = base
    leads = [(valid - base).total_seconds() / 3600 for valid, base in bestBase.items()]
    print("LEAD", name, "inputFilesInStationWindow", total,
          "selectedTimes", len(leads), "futureBaseAllFiles", futureBase,
          "minMedianMaxHours", (min(leads), median(leads), max(leads)) if leads else None)

evalDir = root / "processed1/evaluation"
timeRuns = []
for item in evalDir.iterdir():
    runFile = item / "run.json"
    if runFile.exists() and json.loads(runFile.read_text(encoding="utf-8"))["protocol"] == "time":
        timeRuns.append(item)
if timeRuns:
    runDir = max(timeRuns, key=lambda item: item.stat().st_mtime_ns)
    frames = [pd.read_csv(file) for file in sorted(runDir.glob("predictions_fold_*.csv.gz"))]
    rows = pd.concat(frames, ignore_index=True)
    print("EVAL_RUN", runDir.name, "rows", len(rows))
    for column in ("obs", "radar", "dl", "ec", "wg", "mean", "NNLS", "XGBoost"):
        series = rows[column]
        print("EVAL_SCALE", column, "mean", float(series.mean()),
              "p95", float(series.quantile(.95)), "p99", float(series.quantile(.99)),
              "max", float(series.max()))
    print("RADAR_TOP", rows.nlargest(5, "radar")[["sid", "time", "obs", "radar", "dl", "ec", "wg"]].to_string(index=False))
PY
