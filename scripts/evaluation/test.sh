#!/usr/bin/env bash
set -euo pipefail
# 修改：内置回归检查，避免引用尚不存在的 test_evaluation.py。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash -n scripts/evaluation/run.sh scripts/evaluation/test.sh
bash scripts/run_with_log.sh uv run --no-sync python -m compileall -q codes2/evaluation
bash scripts/run_with_log.sh uv run --no-sync python - <<'PY'
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from codes2.evaluation.data import extractSource
from codes2.evaluation.metrics import continuousScore, thresholdScore
from codes2.evaluation.protocol import assignEvents, makeFolds


class EvaluationTests(unittest.TestCase):
    def testThresholdCounts(self):
        score = thresholdScore(np.array([0., 1., 2., 0.]), np.array([1., 1., 0., 0.]), 1.)
        self.assertEqual((score.hits, score.misses, score.falseAlarms, score.correctNegatives), (1, 1, 1, 1))
        self.assertAlmostEqual(score.ts, 1 / 3)
        self.assertEqual(score.pod, 0.5)
        self.assertEqual(score.far, 0.5)

    def testUndefinedScoresAndInvalidInput(self):
        zeros = np.zeros(3)
        self.assertTrue(np.isnan(thresholdScore(zeros, zeros, 1.).pod))
        self.assertTrue(np.isnan(continuousScore(zeros, zeros).r2))
        with self.assertRaises(ValueError):
            continuousScore(np.array([1., np.nan]), np.array([1., 2.]))

    def testTimeFoldsKeepSameHourTogether(self):
        times = pd.date_range("2025-07-01", periods=6, freq="h").repeat(3)
        samples = pd.DataFrame(times, columns=["time"])
        for fold in makeFolds(samples, "time", 3):
            train, test = samples.iloc[fold.train], samples.iloc[fold.test]
            self.assertLess(train.time.max(), test.time.min())
            self.assertTrue(set(train.time).isdisjoint(test.time))

    def testCrossMidnightEventHoldout(self):
        times = pd.to_datetime(["2025-07-01 23:00", "2025-07-02 00:00", "2025-07-05 12:00"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            pd.DataFrame([
                ("A", "2025-07-01 23:00", "2025-07-02 01:00"),
                ("B", "2025-07-05 12:00", "2025-07-05 13:00"),
            ], columns=["eventId", "start", "end"]).to_csv(path, index=False)
            samples = assignEvents(pd.DataFrame(times, columns=["time"]), path)
        fold = makeFolds(samples, "holdout", holdoutEvent="A")[0]
        self.assertEqual(set(samples.iloc[fold.test].eventId), {"A"})
        self.assertEqual(set(samples.iloc[fold.train].eventId), {"B"})
        with self.assertRaises(ValueError):
            makeFolds(samples, "event", 3)

    def testExactTimeAndSpatialBounds(self):
        times = pd.date_range("2025-07-01", periods=2, freq="h")
        field = xr.DataArray(np.arange(8.).reshape(2, 2, 2), dims=("time", "y", "x"))
        field = field.assign_coords(time=times, y=[40., 41.], x=[116., 117.])
        samples = pd.DataFrame([
            (times[0], 116., 40.),
            (times[0] + pd.Timedelta(minutes=30), 116., 40.),
            (times[0], 120., 40.),
        ], columns=["time", "lon", "lat"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.nc"
            field.to_dataset(name="precip").to_netcdf(path, engine="h5netcdf")
            predicted = extractSource(path, "precip", samples)
        self.assertEqual(predicted[0], 0.)
        self.assertTrue(np.isnan(predicted[1:]).all())


unittest.main(verbosity=2)
PY
