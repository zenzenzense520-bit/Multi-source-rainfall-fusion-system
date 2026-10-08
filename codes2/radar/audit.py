"""修改：输出雷达逐文件去重决策及两种时间戳口径的小时覆盖审计。"""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path

from codes2.config import DIR_RADAR
from codes2.utils.logger import get_logger
from .index import FileDecision, HourCoverage, RadarFile, makeHourCoverage, scanRadarFiles, selectLatestAvailable


logger = get_logger(__name__)


def writeCsv(path: Path, header: tuple[str, ...], rows: list[tuple[str | int, ...]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def candidateRow(item: RadarFile) -> tuple[str, str, str, int]:
    return (str(item.path), item.issueTime.isoformat(sep=" "),
            item.validTime.isoformat(sep=" "), item.leadMinutes)


def decisionRow(item: FileDecision) -> tuple[str, str, str]:
    return (str(item.path), item.status, item.detail)


def coverageRow(item: HourCoverage) -> tuple[str, str, int, int, str]:
    missing = ";".join(time.isoformat(sep=" ") for time in item.missingTimes)
    return (item.hourEnd.isoformat(sep=" "), item.timestampRole,
            item.presentCount, int(item.complete), missing)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="只读索引雷达多起报影像")
    parser.add_argument("--source", type=Path, default=DIR_RADAR)
    parser.add_argument("--output", type=Path, default=root / "processed1/radar_audit"
                        / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"输出目录已存在，拒绝覆盖：{args.output}")
    candidates, invalid = scanRadarFiles(args.source)
    selected, decisions = selectLatestAvailable(candidates)
    coverages = [
        item for role in ("end", "start")
        for item in makeHourCoverage(selected, role)
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    writeCsv(args.output / "selected.csv", ("path", "issueTime", "validTime", "leadMinutes"),
             [candidateRow(item) for item in selected])
    writeCsv(args.output / "file_decisions.csv", ("path", "status", "detail"),
             [decisionRow(item) for item in invalid + decisions])
    writeCsv(args.output / "hour_coverage.csv",
             ("hourEnd", "timestampRole", "presentCount", "complete", "missingTimes"),
             [coverageRow(item) for item in coverages])
    counts = Counter(item.status for item in invalid + decisions)
    summary = {
        "source": str(args.source.resolve()),
        "rawFiles": len(candidates) + len(invalid),
        "uniqueValidTimes": len({item.validTime for item in candidates}),
        "selectedTimes": len(selected),
        "decisionCounts": dict(sorted(counts.items())),
        "completeHoursIfEnd": sum(item.complete for item in coverages if item.timestampRole == "end"),
        "completeHoursIfStart": sum(item.complete for item in coverages if item.timestampRole == "start"),
        "limitation": "只核验文件名；未确认时区、物理单位和时间戳区间起止，不生成降水 NC。",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    logger.info("雷达文件审计完成：%s", args.output)
    logger.info("原始 %d；有效时刻 %d；选中 %d；文件状态 %s",
                summary["rawFiles"], summary["uniqueValidTimes"], len(selected), summary["decisionCounts"])


if __name__ == "__main__":
    main()
