"""已写入：连续雨量误差与阈值事件检验；未定义分数保留 NaN。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ContinuousScore:
    n: int
    rmse: float
    mae: float
    meanBias: float
    r2: float


@dataclass(frozen=True)
class ThresholdScore:
    threshold: float
    n: int
    hits: int
    misses: int
    falseAlarms: int
    correctNegatives: int
    ts: float
    pod: float
    far: float
    frequencyBias: float


def validatePair(observed: FloatArray, predicted: FloatArray) -> None:
    if observed.ndim != 1 or observed.shape != predicted.shape or not observed.size:
        raise ValueError("观测和预测必须是相同长度的非空一维数组")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("评估必须先统一有限值样本，不能逐模型自行删行")
    if (observed < 0).any() or (predicted < 0).any():
        raise ValueError("降水评估不接受负值")


def continuousScore(observed: FloatArray, predicted: FloatArray) -> ContinuousScore:
    validatePair(observed, predicted)
    residual = predicted - observed
    total = float(np.sum((observed - observed.mean()) ** 2))
    r2 = 1 - float(np.sum(residual ** 2)) / total if total > 0 else float("nan")
    return ContinuousScore(
        len(observed), float(np.sqrt(np.mean(residual ** 2))),
        float(np.mean(np.abs(residual))), float(residual.mean()), r2,
    )


def thresholdScore(
    observed: FloatArray, predicted: FloatArray, threshold: float,
) -> ThresholdScore:
    validatePair(observed, predicted)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("雨量阈值必须为有限正数")
    # 等于阈值归为有雨；所有观测都参与，保留干区虚警。
    obsWet, predWet = observed >= threshold, predicted >= threshold
    hits = int(np.sum(obsWet & predWet))
    misses = int(np.sum(obsWet & ~predWet))
    falseAlarms = int(np.sum(~obsWet & predWet))
    correctNegatives = int(np.sum(~obsWet & ~predWet))

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else float("nan")

    return ThresholdScore(
        threshold, len(observed), hits, misses, falseAlarms, correctNegatives,
        ratio(hits, hits + misses + falseAlarms), ratio(hits, hits + misses),
        ratio(falseAlarms, hits + falseAlarms),
        ratio(hits + falseAlarms, hits + misses),
    )
