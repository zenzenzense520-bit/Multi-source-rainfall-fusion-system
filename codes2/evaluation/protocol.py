"""已写入：按唯一时次或经人工确认的整场事件划分验证集。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold, KFold


@dataclass(frozen=True)
class Fold:
    train: NDArray[np.int64]
    test: NDArray[np.int64]


def assignEvents(samples: pd.DataFrame, manifest: Path) -> pd.DataFrame:
    """事件清单字段为 eventId/start/end，闭区间且不允许重叠。"""
    events = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {"eventId", "start", "end"}.issubset(events.columns) or events.empty:
        raise ValueError("事件清单必须包含 eventId,start,end，且至少一场")
    if events.eventId.str.strip().eq("").any() or events.eventId.duplicated().any():
        raise ValueError("事件编号不能为空或重复")
    starts = pd.DatetimeIndex(pd.to_datetime(events.start, errors="raise"))
    ends = pd.DatetimeIndex(pd.to_datetime(events.end, errors="raise"))
    times = pd.DatetimeIndex(samples.time)
    if starts.tz != times.tz or ends.tz != times.tz:
        raise ValueError("事件清单与样本时区必须一致，禁止直接剥离时区")
    if starts.hasnans or ends.hasnans or (starts > ends).any():
        raise ValueError("事件起止时间缺失或倒置")
    order = np.argsort(starts)
    if (starts[order][1:] <= ends[order][:-1]).any():
        raise ValueError("事件闭区间不能重叠；同一过程应使用同一编号")
    result = samples.copy()
    result["eventId"] = ""
    for eventId, start, end in zip(events.eventId, starts, ends):
        result.loc[(times >= start) & (times <= end), "eventId"] = eventId
    if result.eventId.eq("").any():
        raise ValueError("事件清单未覆盖全部有效样本，请先核对事件边界")
    return result


def makeFolds(
    samples: pd.DataFrame, protocol: str, count: int = 5,
    seed: int = 42, holdoutEvent: str | None = None,
) -> list[Fold]:
    if samples.empty or samples.time.isna().any():
        raise ValueError("样本为空或存在无效时间")
    if protocol == "holdout":
        if "eventId" not in samples or not holdoutEvent:
            raise ValueError("整场留出需要事件清单与 --holdout-event")
        testMask = samples.eventId.eq(holdoutEvent).to_numpy()
        if not testMask.any() or testMask.all():
            raise ValueError("留出事件不存在，或没有剩余事件用于训练")
        return [Fold(np.flatnonzero(~testMask), np.flatnonzero(testMask))]
    if count < 2:
        raise ValueError("折数至少为 2")
    if protocol == "random":
        if len(samples) < count:
            raise ValueError("样本数不足以支持指定折数")
        return [Fold(tr, te) for tr, te in KFold(
            count, shuffle=True, random_state=seed,
        ).split(samples)]
    if protocol == "event":
        if "eventId" not in samples or samples.eventId.eq("").any():
            raise ValueError("事件验证需要完整的显式事件编号")
        if samples.eventId.nunique() < count:
            raise ValueError("事件数不足以支持指定折数，不能退化为随机切分")
        return [Fold(tr, te) for tr, te in GroupKFold(count).split(
            samples, groups=samples.eventId,
        )]
    if protocol != "time":
        raise ValueError(f"未知验证协议：{protocol}")
    uniqueTimes = np.sort(samples.time.unique())
    if len(uniqueTimes) < count:
        raise ValueError("唯一时次数不足以支持指定折数")
    blocks = np.array_split(uniqueTimes, count)
    return [Fold(
        np.flatnonzero((samples.time <= blocks[index - 1][-1]).to_numpy()),
        np.flatnonzero(samples.time.isin(blocks[index]).to_numpy()),
    ) for index in range(1, count)]
