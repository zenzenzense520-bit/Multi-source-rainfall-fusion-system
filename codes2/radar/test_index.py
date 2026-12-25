"""修改：验证文件名提前量、可用起报筛选和两种小时覆盖定义。"""

from datetime import datetime, timedelta
from pathlib import Path
import unittest

from .index import RadarFile, makeHourCoverage, parseRadarFile, selectLatestAvailable
from .rebuild import aggregateHour

import numpy as np


def radarFile(issue: str, valid: str, suffix: str) -> RadarFile:
    name = f"RR_FOR_BJ_FMP_{issue}_{valid}_5M_{suffix}.tif"
    return parseRadarFile(Path(name))


class RadarIndexTests(unittest.TestCase):
    def testLeadSuffixAndInvalidName(self) -> None:
        valid = "202507230920"
        self.assertEqual(radarFile("202507230910", valid, "010").leadMinutes, 10)
        self.assertEqual(radarFile(valid, valid, "000").leadMinutes, 0)
        self.assertEqual(radarFile("202507230930", valid, "-10").leadMinutes, -10)
        with self.assertRaisesRegex(ValueError, "不一致"):
            radarFile("202507230910", valid, "005")
        with self.assertRaisesRegex(ValueError, "不符合"):
            parseRadarFile(Path("unknown.tif"))

    def testNewestNonfutureAndTie(self) -> None:
        valid = "202507230920"
        old = radarFile("202507230850", valid, "030")
        recent = radarFile("202507230910", valid, "010")
        future = radarFile("202507230930", valid, "-10")
        selected, decisions = selectLatestAvailable([future, old, recent])
        self.assertEqual(selected, [recent])
        self.assertEqual({item.status for item in decisions},
                         {"selected", "superseded", "future_issue"})
        duplicate = RadarFile(Path("elsewhere") / recent.path, recent.issueTime,
                              recent.validTime, recent.leadMinutes)
        selected, decisions = selectLatestAvailable([old, recent, duplicate])
        self.assertEqual(selected, [])
        self.assertEqual(sum(item.status == "ambiguous_tie" for item in decisions), 2)

    def testMissingFiveMinuteSlotIsIncomplete(self) -> None:
        end = datetime(2025, 7, 23, 10)
        files = [
            RadarFile(Path(str(index)), end - timedelta(minutes=5 * index + 10),
                      end - timedelta(minutes=5 * index), 10)
            for index in range(12)
        ]
        complete = makeHourCoverage(files, "end")
        self.assertTrue(next(item for item in complete if item.hourEnd == end).complete)
        incomplete = makeHourCoverage(files[:-1], "end")
        hour = next(item for item in incomplete if item.hourEnd == end)
        self.assertFalse(hour.complete)
        self.assertEqual(len(hour.missingTimes), 1)

    def testStartAndEndRolesProduceDifferentHourLabels(self) -> None:
        file = radarFile("202507230940", "202507230950", "010")
        endHour = makeHourCoverage([file], "end")[0].hourEnd
        startHour = makeHourCoverage([file], "start")[0].hourEnd
        self.assertEqual(endHour, datetime(2025, 7, 23, 10))
        self.assertEqual(startHour, datetime(2025, 7, 23, 10))
        boundary = radarFile("202507230950", "202507231000", "010")
        self.assertEqual(makeHourCoverage([boundary], "end")[0].hourEnd,
                         datetime(2025, 7, 23, 10))
        self.assertEqual(makeHourCoverage([boundary], "start")[0].hourEnd,
                         datetime(2025, 7, 23, 11))

    def testAggregationKeepsMissingPixelsAndExplicitRateConversion(self) -> None:
        stack = np.full((12, 1, 2), 2.0, dtype=np.float32)
        stack[3, 0, 1] = np.nan
        amount = aggregateHour(stack, "interval_total_mm")
        rate = aggregateHour(stack, "rate_mm_per_hour")
        self.assertAlmostEqual(float(amount[0, 0]), 24.0)
        # 修改：float32 对 1/12 的累积存在正常舍入误差，用物理量级容差检验。
        self.assertAlmostEqual(float(rate[0, 0]), 2.0, delta=1e-6)
        self.assertTrue(np.isnan(amount[0, 1]))
        self.assertTrue(np.isnan(rate[0, 1]))
        with self.assertRaises(ValueError):
            aggregateHour(stack, "unknown")


if __name__ == "__main__":
    unittest.main()
