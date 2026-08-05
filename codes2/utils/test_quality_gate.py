import os
import sys
import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.quality_gate import gate_check, QualityViolation
from utils.quality_config import GATE_MODE, PRECIP_MIN, PRECIP_MAX


def make_dataset(values):
    times = pd.date_range("2025-07-22", periods=3, freq="h")
    arr = np.asarray(values, dtype=float).reshape((3, 1, 1))
    da = xr.DataArray(arr, dims=["time", "lat", "lon"], coords={
        "time": times,
        "lat": [40.0],
        "lon": [116.4],
    })
    return xr.Dataset({"precip": da})


def test_gate_check_warn_mode():
    ds = make_dataset(np.array([[0.0], [10.0], [20.0]]))
    gate_check(ds, mode="warn")


def test_gate_check_reject_mode_value_range():
    ds = make_dataset(np.array([[0.0], [PRECIP_MAX + 1.0], [5.0]]))
    with pytest.raises(QualityViolation):
        gate_check(ds, mode="reject")


def test_gate_check_reject_mode_time_duplicate():
    times = [
        "2025-07-22T00:00:00",
        "2025-07-22T00:00:00",
        "2025-07-22T00:00:00",
        "2025-07-22T00:00:00",
    ]
    # 4 个重复时次，重复比例 0.75 > 0.5
    arr = np.array([[[0.0]], [[1.0]], [[2.0]], [[3.0]]], dtype=float)
    da = xr.DataArray(arr, dims=["time", "lat", "lon"], coords={
        "time": pd.to_datetime(times),
        "lat": [40.0],
        "lon": [116.4],
    })
    ds = xr.Dataset({"precip": da})
    with pytest.raises(QualityViolation):
        gate_check(ds, mode="reject")
