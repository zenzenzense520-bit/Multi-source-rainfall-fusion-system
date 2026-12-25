"""ML 训练与推理一致性回归测试。

修改说明：新增回归测试，覆盖：
1. predict.prepare_timestep_fields 累计窗口与训练端 rolling_sum_exclusive 逐元素完全一致；
2. predict.infer_timestep 使用显式 grid_shape，不依赖全局 H/W；
3. train._split_internal_val 与 _resolve_final_rounds 严格无时间泄露与轮数计算边界。
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from step4_ml import predict, train
from utils.shared_functions import rolling_sum_exclusive


class _DummyClf:
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        prob = np.where(x[:, 0] > 0.5, 0.8, 0.2).astype(np.float32)
        return np.column_stack([1.0 - prob, prob])


class _DummyReg:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x[:, 0] * 2.0 - 0.5).astype(np.float32)


def test_prepare_timestep_fields_matches_rolling_sum_exclusive():
    rng = np.random.default_rng(2026)
    data = rng.uniform(0.0, 10.0, size=(20, 3, 4)).astype(np.float32)
    data[2, 1, 1] = np.nan
    data[7, 0, 2] = np.nan

    times = pd.date_range("2025-07-23 00:00", periods=20, freq="1h").values.astype("datetime64[ns]")
    sources = {"radar": (data, times)}
    source_cumsum = {"radar": np.nancumsum(np.nan_to_num(data, 0), axis=0)}
    expected_by_win = {w: rolling_sum_exclusive(data, w) for w in predict.ACC_WINDOWS}

    for t_idx in (0, 1, 2, 3, 6, 11, 12, 13, 19):
        src_fields, acc_fields, trend_fields = predict.prepare_timestep_fields(
            sources, source_cumsum, times[t_idx],
        )
        np.testing.assert_allclose(src_fields[0], data[t_idx].ravel(), equal_nan=True)
        prev_idx = max(0, t_idx - 1)
        np.testing.assert_allclose(
            trend_fields[0], (data[t_idx] - data[prev_idx]).ravel(), equal_nan=True,
        )
        for win_pos, window in enumerate(predict.ACC_WINDOWS):
            expected = expected_by_win[window][t_idx].ravel()
            np.testing.assert_allclose(acc_fields[win_pos], expected, rtol=1e-5, atol=1e-5)


def test_infer_timestep_uses_explicit_grid_shape_without_globals():
    had_h = hasattr(predict, "H")
    had_w = hasattr(predict, "W")
    old_h = getattr(predict, "H", None)
    old_w = getattr(predict, "W", None)
    try:
        if had_h:
            delattr(predict, "H")
        if had_w:
            delattr(predict, "W")

        height, width = 2, 3
        n_cells = height * width
        src_fields = [np.array([0.0, 1.0, 2.0, 0.2, 3.0, 0.0], dtype=np.float32)]
        acc_fields = [np.zeros(n_cells, dtype=np.float32)]
        trend_fields = [np.zeros(n_cells, dtype=np.float32)]
        static_feat = np.zeros((n_cells, 7), dtype=np.float32)

        intensity, prob = predict.infer_timestep(
            _DummyClf(),
            _DummyReg(),
            static_feat,
            src_fields,
            acc_fields,
            trend_fields,
            hour=12,
            n_cells=n_cells,
            grid_shape=(height, width),
        )
        assert intensity.shape == (height, width)
        assert prob.shape == (height, width)
        expected_intensity = np.array([[0.0, 1.5, 3.5], [0.0, 5.5, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(intensity, expected_intensity)
        assert np.all(intensity >= 0.0)
    finally:
        if had_h:
            predict.H = old_h
        if had_w:
            predict.W = old_w


def test_split_internal_val_strictly_chronological_and_no_overlap():
    times = np.repeat(
        pd.date_range("2025-07-23 00:00", periods=20, freq="1h").values.astype("datetime64[ns]"),
        5,
    )
    split = train._split_internal_val(times, val_frac=0.15)
    assert split is not None
    fit_mask, es_mask = split
    assert fit_mask.sum() + es_mask.sum() == len(times)
    assert not np.any(fit_mask & es_mask)
    assert times[fit_mask].max() < times[es_mask].min()

    short_times = pd.date_range("2025-07-23 00:00", periods=3, freq="1h").values.astype("datetime64[ns]")
    assert train._split_internal_val(short_times) is None


def test_resolve_final_rounds_bounds():
    assert train._resolve_final_rounds([120, 180, 140, 200], default_max=1000) == 160
    assert train._resolve_final_rounds([10, 20], default_max=1000) == train.MIN_FINAL_ROUNDS
    assert train._resolve_final_rounds([], default_max=400) == 400
    assert train._resolve_final_rounds([1500, 2000], default_max=1000) == 1000
