"""test_kriging.py — 克里金模块单元测试（纯合成数据，不依赖 DATA/）

覆盖：
1. 变异函数模型边界性质与拟合
2. 普通克里金的常数场保持、精确插值与 global/local 一致性
3. 投影换算与留一验证指标
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODES2 = os.path.dirname(_HERE)
for _p in (_HERE, _CODES2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gridding import GridSpec, build_dataset, lonlat_to_km  # noqa: E402
from kriging_core import KrigingError, KrigingParams, OrdinaryKriging  # noqa: E402
from validate import evaluate, leave_one_out  # noqa: E402
from variogram import (  # noqa: E402
    VariogramError,
    VariogramModel,
    empirical_variogram,
    fit_best_variogram,
    fit_variogram,
)


def _sample_field(coords: np.ndarray) -> np.ndarray:
    """平滑合成场：用于验证插值精度"""
    x, y = coords[:, 0], coords[:, 1]
    return 10.0 + 3.0 * np.sin(x / 25.0) + 2.0 * np.cos(y / 20.0)


@pytest.fixture
def sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    coords = rng.uniform(0.0, 100.0, size=(60, 2))
    return coords, _sample_field(coords)


class TestVariogram:
    def test_gamma_at_zero_is_zero_and_approaches_nugget(self):
        model = VariogramModel("spherical", nugget=0.5, sill=2.0, range_=30.0)
        values = model.gamma(np.array([0.0, 1e-9]))
        assert values[0] == 0.0
        assert values[1] == pytest.approx(0.5, abs=1e-6)

    def test_fit_keeps_nugget_not_above_sill(self):
        rng = np.random.default_rng(0)
        coords = rng.uniform(0.0, 100.0, size=(80, 2))
        values = np.where(
            (np.floor(coords[:, 0] / 10) + np.floor(coords[:, 1] / 10)) % 2 == 0,
            1.0,
            0.0,
        )
        emp = empirical_variogram(coords, values, n_lags=8, max_lag=60.0)
        for name in ("spherical", "exponential", "gaussian", "linear"):
            model = fit_variogram(emp, model=name)
            assert 0.0 <= model.nugget <= model.sill

    def test_spherical_reaches_sill_beyond_range(self):
        model = VariogramModel("spherical", nugget=0.0, sill=2.0, range_=30.0)
        assert model.gamma(np.array([30.0, 60.0])).tolist() == pytest.approx([2.0, 2.0])

    def test_linear_variogram_is_unbounded(self):
        model = VariogramModel("linear", nugget=0.5, sill=2.0, range_=30.0)
        assert model.gamma(np.array([0.0, 30.0, 60.0])).tolist() == pytest.approx(
            [0.0, 2.0, 3.5]
        )

    def test_monotonic_increase(self):
        h = np.linspace(0.0, 100.0, 50)
        for name in ("spherical", "exponential", "gaussian", "linear"):
            model = VariogramModel(name, nugget=0.1, sill=1.5, range_=40.0)
            gamma = model.gamma(h)
            assert np.all(np.diff(gamma) >= -1e-12)

    def test_unknown_model_raises(self):
        with pytest.raises(VariogramError):
            VariogramModel("cubic", 0.0, 1.0, 10.0).gamma(np.array([1.0]))

    def test_empirical_variogram_shapes(self, sample):
        coords, values = sample
        emp = empirical_variogram(coords, values, n_lags=8, max_lag=50.0)
        assert emp.lags.shape == (8,)
        assert emp.counts.sum() > 0
        assert np.all(np.diff(emp.lags) > 0)

    def test_fit_returns_positive_parameters(self, sample):
        coords, values = sample
        emp = empirical_variogram(coords, values, n_lags=8, max_lag=50.0)
        model = fit_variogram(emp, model="spherical")
        assert model.sill > 0
        assert model.range_ > 0
        assert 0.0 <= model.nugget <= model.sill

    def test_fit_best_selects_valid_model(self, sample):
        coords, values = sample
        emp = empirical_variogram(coords, values, n_lags=8, max_lag=50.0)
        best = fit_best_variogram(emp)
        assert best.model in ("spherical", "exponential", "gaussian", "linear")

    def test_too_few_points_raises(self):
        with pytest.raises(VariogramError):
            empirical_variogram(np.zeros((2, 2)), np.zeros(2))


class TestOrdinaryKriging:
    def _model(self) -> VariogramModel:
        return VariogramModel("spherical", nugget=0.0, sill=4.0, range_=60.0)

    def test_constant_field_is_preserved(self, sample):
        coords, _ = sample
        values = np.full(len(coords), 3.5)
        ok = OrdinaryKriging(coords, values, self._model())
        res = ok.predict(np.array([[10.0, 10.0], [50.0, 80.0]]))
        assert res.values.tolist() == pytest.approx([3.5, 3.5])
        assert np.all(res.variance == 0.0)

    def test_exact_interpolation_at_stations(self, sample):
        coords, values = sample
        ok = OrdinaryKriging(coords, values, self._model())
        res = ok.predict(coords[:10])
        assert res.values == pytest.approx(values[:10], rel=1e-4, abs=1e-4)

    def test_global_and_local_agree(self, sample):
        coords, values = sample
        targets = np.array([[20.0, 30.0], [60.0, 60.0], [90.0, 10.0]])
        model = self._model()
        g = OrdinaryKriging(coords, values, model, KrigingParams(mode="global"))
        full = OrdinaryKriging(
            coords, values, model, KrigingParams(mode="local", n_neighbors=len(coords))
        )
        assert g.predict(targets).values == pytest.approx(
            full.predict(targets).values, abs=1e-4
        )

    def test_local_subset_is_close_to_global(self, sample):
        coords, values = sample
        targets = np.array([[20.0, 30.0], [60.0, 60.0], [90.0, 10.0]])
        model = self._model()
        g = OrdinaryKriging(coords, values, model, KrigingParams(mode="global"))
        part = OrdinaryKriging(
            coords, values, model, KrigingParams(mode="local", n_neighbors=40)
        )
        assert g.predict(targets).values == pytest.approx(
            part.predict(targets).values, rel=0.05
        )

    def test_variance_non_negative(self, sample):
        coords, values = sample
        ok = OrdinaryKriging(coords, values, self._model())
        res = ok.predict(np.random.default_rng(0).uniform(0, 100, size=(20, 2)))
        assert np.all(res.variance >= 0.0)

    def test_shape_mismatch_raises(self, sample):
        coords, values = sample
        with pytest.raises(KrigingError):
            OrdinaryKriging(coords, values[:-1], self._model())

    def test_nan_values_raise(self, sample):
        coords, values = sample
        bad = values.copy()
        bad[0] = np.nan
        with pytest.raises(KrigingError):
            OrdinaryKriging(coords, bad, self._model())


class TestProjectionAndValidation:
    def test_origin_maps_to_zero(self):
        km = lonlat_to_km(np.array([116.0]), np.array([40.0]), 116.0, 40.0)
        assert km.ravel().tolist() == pytest.approx([0.0, 0.0])

    def test_targets_shape(self):
        grid = GridSpec(
            lon=np.linspace(115.0, 117.0, 5),
            lat=np.linspace(41.0, 39.0, 4),
            lon0=116.0,
            lat0=40.0,
        )
        assert grid.shape == (4, 5)
        assert grid.targets_km().shape == (20, 2)

    def test_evaluate_metrics(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([1.1, 1.9, 3.2, 3.8])
        m = evaluate(pred, obs)
        assert m.n == 4
        assert m.rmse > 0
        assert m.corr > 0.9

    def test_loo_reproduces_smooth_field(self, sample):
        coords, values = sample
        model = VariogramModel("spherical", nugget=0.0, sill=4.0, range_=60.0)
        preds = leave_one_out(coords, values, model, KrigingParams(mode="global"))
        m = evaluate(preds, values)
        assert m.rmse < 1.0
        assert m.corr > 0.8

    def test_loo_global_matches_bruteforce(self, sample):
        coords, values = sample
        model = VariogramModel("exponential", nugget=0.2, sill=4.0, range_=60.0)
        params = KrigingParams(mode="global")
        fast = leave_one_out(coords, values, model, params)
        naive = np.empty(len(values))
        for i in range(len(values)):
            keep = np.arange(len(values)) != i
            naive[i] = (
                OrdinaryKriging(coords[keep], values[keep], model, params)
                .predict(coords[i : i + 1])
                .values[0]
            )
        assert fast == pytest.approx(naive, abs=1e-8)

    def test_loo_local_mode_still_works(self, sample):
        coords, values = sample
        model = VariogramModel("spherical", nugget=0.0, sill=4.0, range_=60.0)
        params = KrigingParams(mode="local", n_neighbors=12)
        preds = leave_one_out(coords, values, model, params)
        assert np.all(np.isfinite(preds))
        m = evaluate(preds, values)
        assert m.corr > 0.7


class TestSummaryMerge:
    def test_save_summary_keeps_earlier_times(self, tmp_path):
        from main import save_summary

        path = tmp_path / "variogram_params.csv"
        first = pd.DataFrame(
            {
                "time": pd.to_datetime(["2025-07-23 09:00", "2025-07-23 10:00"]),
                "model": ["exponential", "constant"],
            }
        )
        save_summary(first, path)
        second = pd.DataFrame(
            {
                "time": pd.to_datetime(["2025-07-23 10:00", "2025-07-23 11:00"]),
                "model": ["constant", "spherical"],
            }
        )
        merged = save_summary(second, path)
        assert list(merged["model"]) == ["exponential", "constant", "spherical"]
        reloaded = pd.read_csv(path, parse_dates=["time"])
        assert len(reloaded) == 3
        assert reloaded["time"].is_monotonic_increasing

    def test_interpolation_resume_restores_summary_for_existing_output(
        self, tmp_path, monkeypatch
    ):
        from types import SimpleNamespace

        import kriging_config as cfg
        from main import run_interpolation

        timestamp = pd.Timestamp("2025-07-23 09:00")
        grid = GridSpec(
            lon=np.array([0.0, 1.0]),
            lat=np.array([0.0, 1.0]),
            lon0=0.5,
            lat0=0.5,
        )
        output_path = tmp_path / "precip_kriging.nc"
        field = np.array([[1.0, 2.0], [3.0, 4.0]])
        existing = build_dataset(timestamp, grid, field, np.zeros_like(field))
        existing = xr.concat([existing], dim="time", data_vars="all")
        existing.to_netcdf(output_path, engine="h5netcdf")
        monkeypatch.setattr(cfg, "OUT_NC", output_path)
        rng = np.random.default_rng(42)
        stations = pd.DataFrame(
            {
                "lon": rng.uniform(0.0, 1.0, size=30),
                "lat": rng.uniform(0.0, 1.0, size=30),
                "obs": rng.uniform(0.0, 2.0, size=30),
                "time": timestamp,
            }
        )
        args = SimpleNamespace(times=None, model="auto", no_write=False)

        summary = run_interpolation(stations, grid, KrigingParams(), args)

        assert len(summary) == 1
        assert summary.iloc[0]["model"] in ("spherical", "exponential", "gaussian", "linear")
        assert summary.iloc[0]["mean"] == pytest.approx(2.5)
        assert summary.iloc[0]["max"] == pytest.approx(4.0)
