"""修改：仅依据文件名建立雷达起报索引，不读取或改写栅格。"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re


NAME_PATTERN = re.compile(
    r"RR_FOR_BJ_FMP_(\d{12})_(\d{12})_5M_([+-]?\d+)\.tif",
    flags=re.IGNORECASE,
)
STEP = timedelta(minutes=5)


@dataclass(frozen=True)
class RadarFile:
    path: Path
    issueTime: datetime
    validTime: datetime
    leadMinutes: int


@dataclass(frozen=True)
class FileDecision:
    path: Path
    status: str
    detail: str


@dataclass(frozen=True)
class HourCoverage:
    hourEnd: datetime
    timestampRole: str
    presentCount: int
    missingTimes: tuple[datetime, ...]

    @property
    def complete(self) -> bool:
        return self.presentCount == 12 and not self.missingTimes


def parseRadarFile(path: Path) -> RadarFile:
    match = NAME_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError("文件名不符合 RR_FOR_BJ_FMP_<起报>_<有效>_5M_<lead>.tif")
    issueTime = datetime.strptime(match.group(1), "%Y%m%d%H%M")
    validTime = datetime.strptime(match.group(2), "%Y%m%d%H%M")
    leadMinutes = int(match.group(3))
    actualMinutes = int((validTime - issueTime).total_seconds() / 60)
    if actualMinutes != leadMinutes:
        raise ValueError(f"文件名 lead={leadMinutes} 与两个时间戳之差 {actualMinutes} 不一致")
    if validTime.minute % 5 or validTime.second:
        raise ValueError("有效时间不是 5 分钟整点")
    return RadarFile(path, issueTime, validTime, leadMinutes)


def scanRadarFiles(source: Path) -> tuple[list[RadarFile], list[FileDecision]]:
    if not source.is_dir():
        raise FileNotFoundError(f"雷达原始目录不存在：{source}")
    files = sorted(source.rglob("*RR_FOR_BJ*.tif"))
    if not files:
        raise ValueError(f"目录中没有雷达原始影像：{source}")
    parsed: list[RadarFile] = []
    rejected: list[FileDecision] = []
    for path in files:
        try:
            parsed.append(parseRadarFile(path))
        except ValueError as error:
            rejected.append(FileDecision(path, "invalid_name", str(error)))
    return parsed, rejected


def selectLatestAvailable(
    candidates: list[RadarFile],
) -> tuple[list[RadarFile], list[FileDecision]]:
    """同一有效时刻只选最近的非未来起报；并列最大起报保持未选。"""
    grouped: dict[datetime, list[RadarFile]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.validTime].append(candidate)
    selected: list[RadarFile] = []
    decisions: list[FileDecision] = []
    for validTime, group in sorted(grouped.items()):
        usable = [item for item in group if item.issueTime <= validTime]
        if usable:
            latest = max(item.issueTime for item in usable)
            tied = [item for item in usable if item.issueTime == latest]
        else:
            latest, tied = None, []
        if len(tied) == 1:
            selected.append(tied[0])
        for item in sorted(group, key=lambda value: str(value.path)):
            if item.issueTime > validTime:
                status, detail = "future_issue", "起报晚于有效时间"
            elif latest is not None and item.issueTime < latest:
                status, detail = "superseded", "同有效时间已有更新的可用起报"
            elif len(tied) > 1:
                status, detail = "ambiguous_tie", "相同有效时间和起报时间存在多个文件"
            else:
                status, detail = "selected", "最近的非未来起报"
            decisions.append(FileDecision(item.path, status, detail))
    return selected, decisions


def hourEndFor(validTime: datetime, timestampRole: str) -> datetime:
    if timestampRole not in ("start", "end"):
        raise ValueError("timestampRole 必须是 start 或 end")
    instant = validTime + STEP if timestampRole == "start" else validTime
    hour = instant.replace(minute=0, second=0, microsecond=0)
    return hour if instant == hour else hour + timedelta(hours=1)


def makeHourCoverage(
    selected: list[RadarFile], timestampRole: str,
) -> list[HourCoverage]:
    """分别审计时间戳代表区间起点/终点的两种候选口径。"""
    grouped: dict[datetime, set[datetime]] = defaultdict(set)
    for item in selected:
        grouped[hourEndFor(item.validTime, timestampRole)].add(item.validTime)
    if not grouped:
        return []
    result: list[HourCoverage] = []
    hour = min(grouped)
    while hour <= max(grouped):
        expectedEnd = hour - STEP if timestampRole == "start" else hour
        expected = {expectedEnd - index * STEP for index in range(12)}
        present = grouped.get(hour, set())
        result.append(HourCoverage(
            hour, timestampRole, len(present), tuple(sorted(expected - present)),
        ))
        hour += timedelta(hours=1)
    return result
