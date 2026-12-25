"""去重雷达配对数据上的严格无泄露折内订正与融合对照实验。

修改说明：新增独立评估实验模块，解决两项核心问题：
1. 消除上游全量拟合 VGLM/PDF 导致的跨折信息泄露，所有订正与融合均严格在训练折内拟合；
2. 隔离检验“时空坐标记忆（lon/lat/hour）过拟合”与“模型复杂度/WG 源”对去重后融合精度的真实影响。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from xgboost import XGBClassifier, XGBRegressor

from codes2.evaluation.benchmark import predictXgb
from codes2.evaluation.metrics import FloatArray, continuousScore, thresholdScore
from codes2.evaluation.protocol import Fold, makeFolds
from codes2.utils.logger import get_logger

logger = get_logger(__name__)

RAIN_THRESHOLD = 0.1
SCENARIOS = ("end_sum", "start_sum", "end_rate", "start_rate")
ALL_SOURCES = ("radar", "dl", "ec", "wg")
THREE_SOURCES = ("radar", "dl", "ec")


@dataclass(frozen=True)
class FusionScore:
    scenario: str
    model: str
    fold: int
    n: int
    rmse: float
    deltaVsRadar: float
    mae: float
    bias: float
    r2: float
    kge: float
    ts01: float
    ts10: float
    pod10: float
    far10: float


@dataclass(frozen=True)
class LinearWeightRow:
    scenario: str
    model: str
    fold: int
    wRadar: float
    wDl: float
    wEc: float
    wWg: float
    intercept: float


def computeKge(observed: FloatArray, predicted: FloatArray) -> float:
    obsStd = float(np.std(observed))
    predStd = float(np.std(predicted))
    obsMean = float(np.mean(observed))
    if obsStd <= 1e-12 or predStd <= 1e-12 or abs(obsMean) <= 1e-12:
        return float("nan")
    corr = float(np.corrcoef(predicted, observed)[0, 1])
    alpha = predStd / obsStd
    beta = float(np.mean(predicted)) / obsMean
    return float(1.0 - np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def fitApplyQmInfold(
    trainSrc: FloatArray, trainObs: FloatArray, testSrc: FloatArray,
    threshold: float = RAIN_THRESHOLD,
) -> tuple[FloatArray, FloatArray]:
    """仅用训练折有雨配对拟合经验分位数映射，并分别变换训练折与测试折。"""
    mask = (
        np.isfinite(trainSrc) & np.isfinite(trainObs)
        & (trainSrc > threshold) & (trainObs > threshold)
    )
    if int(mask.sum()) < 50:
        return np.clip(trainSrc.copy(), 0.0, None), np.clip(testSrc.copy(), 0.0, None)
    mSorted = np.sort(trainSrc[mask])
    oSorted = np.sort(trainObs[mask])
    quantiles = (np.arange(len(mSorted), dtype=float) + 0.5) / len(mSorted)

    def _transform(values: FloatArray) -> FloatArray:
        out = np.clip(values.astype(float, copy=True), 0.0, None)
        wet = np.isfinite(out) & (out >= threshold)
        if wet.any():
            qVal = np.interp(out[wet], mSorted, quantiles, left=0.0, right=1.0)
            out[wet] = np.interp(qVal, quantiles, oSorted, left=oSorted[0], right=oSorted[-1])
        return np.clip(out, 0.0, None)

    return _transform(trainSrc), _transform(testSrc)


def buildPhysicsFeatures(sourceMatrix: FloatArray) -> FloatArray:
    """仅从多源降水物理值构造低维统计特征，严禁引入 lon/lat/hour 时空记忆坐标。"""
    srcMax = np.max(sourceMatrix, axis=1, keepdims=True)
    srcMean = np.mean(sourceMatrix, axis=1, keepdims=True)
    srcStd = np.std(sourceMatrix, axis=1, keepdims=True)
    wetCount = np.sum(sourceMatrix >= RAIN_THRESHOLD, axis=1, keepdims=True).astype(float)
    radarVal = sourceMatrix[:, 0:1]
    otherMean = np.mean(sourceMatrix[:, 1:], axis=1, keepdims=True)
    radarDiff = radarVal - otherMean
    return np.hstack([sourceMatrix, srcMax, srcMean, srcStd, wetCount, radarDiff])


def fitPredictNnls(
    trainX: FloatArray, trainY: FloatArray, testX: FloatArray, normalize: bool,
) -> tuple[FloatArray, NDArray[np.float64]]:
    weights, _ = nnls(trainX, trainY)
    if normalize:
        total = float(weights.sum())
        weights = weights / total if total > 0 else np.full(trainX.shape[1], 1.0 / trainX.shape[1])
    pred = np.clip(testX @ weights, 0.0, None)
    return pred, weights


def fitPredictRidge(
    trainX: FloatArray, trainY: FloatArray, testX: FloatArray, alpha: float = 100.0,
) -> tuple[FloatArray, NDArray[np.float64], float]:
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(trainX, trainY)
    pred = np.clip(model.predict(testX), 0.0, None)
    return pred, np.asarray(model.coef_, dtype=float), float(model.intercept_)


def predictRegularizedXgb(
    trainX: FloatArray, trainY: FloatArray, testX: FloatArray,
    twoStage: bool, seed: int = 42,
) -> FloatArray:
    """强正则浅树 XGBoost（无时空坐标），抑制跨时段过拟合。"""
    regParams = dict(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=15.0,
        n_jobs=2,
        random_state=seed,
        objective="reg:squarederror",
    )
    if not twoStage:
        reg = XGBRegressor(**regParams)
        reg.fit(trainX, trainY)
        return np.clip(reg.predict(testX), 0.0, None).astype(float)

    wet = trainY >= RAIN_THRESHOLD
    if not wet.any():
        return np.zeros(len(testX), dtype=float)
    gate = np.ones(len(testX), dtype=bool)
    if not wet.all():
        clf = XGBClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=30,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=15.0,
            n_jobs=2, random_state=seed, objective="binary:logistic",
            scale_pos_weight=float((~wet).sum() / wet.sum()),
        )
        clf.fit(trainX, wet.astype(int))
        gate = clf.predict(testX) == 1
    if int(wet.sum()) < 10:
        intensity = np.full(len(testX), float(trainY[wet].mean()))
    else:
        reg = XGBRegressor(**regParams)
        reg.fit(trainX[wet], trainY[wet])
        intensity = reg.predict(testX)
    return np.where(gate, np.clip(intensity, 0.0, None), 0.0).astype(float)


def runFoldModels(
    frame: pd.DataFrame, folds: list[Fold], scenario: str,
) -> tuple[dict[str, FloatArray], list[LinearWeightRow]]:
    """对单一雷达假设执行严格折内拟合并拼接各测试折预测。"""
    yAll = frame["obs"].to_numpy(dtype=float)
    x4All = frame[list(ALL_SOURCES)].to_numpy(dtype=float)
    x3All = frame[list(THREE_SOURCES)].to_numpy(dtype=float)
    x7All = frame[list(ALL_SOURCES) + ["lon", "lat", "hour"]].to_numpy(dtype=float)
    phys4All = buildPhysicsFeatures(x4All)
    phys3All = buildPhysicsFeatures(x3All)

    modelPreds: dict[str, list[FloatArray]] = {
        "radar_raw": [],
        "radar_scale_infold": [],
        "radar_qm_infold": [],
        "mean_4src": [],
        "nnls_norm_4src": [],
        "nnls_free_4src": [],
        "nnls_free_3src_nowg": [],
        "ridge_4src": [],
        "ridge_3src_nowg": [],
        "infold_qm_radar_nnls_4src": [],
        "xgb_orig_7feat": [],
        "xgb_no_spacetime_4src": [],
        "xgb_reg_1stage_4src": [],
        "xgb_reg_1stage_3src_nowg": [],
        "xgb_reg_2stage_3src_nowg": [],
    }
    weightRows: list[LinearWeightRow] = []

    for foldIdx, fold in enumerate(folds, 1):
        tr, te = fold.train, fold.test
        yTr = yAll[tr]

        modelPreds["radar_raw"].append(np.clip(x4All[te, 0], 0.0, None))
        modelPreds["mean_4src"].append(np.clip(np.mean(x4All[te], axis=1), 0.0, None))

        # 单源折内缩放与折内分位数映射
        scalePred, scaleW = fitPredictNnls(x4All[tr, 0:1], yTr, x4All[te, 0:1], normalize=False)
        modelPreds["radar_scale_infold"].append(scalePred)
        weightRows.append(LinearWeightRow(scenario, "radar_scale_infold", foldIdx, float(scaleW[0]), 0.0, 0.0, 0.0, 0.0))

        trRadarQm, teRadarQm = fitApplyQmInfold(x4All[tr, 0], yTr, x4All[te, 0])
        modelPreds["radar_qm_infold"].append(teRadarQm)

        # 折内线性融合（经验 BMA / 自由缩放 NNLS / 岭回归）
        pNorm4, wNorm4 = fitPredictNnls(x4All[tr], yTr, x4All[te], normalize=True)
        modelPreds["nnls_norm_4src"].append(pNorm4)
        weightRows.append(LinearWeightRow(scenario, "nnls_norm_4src", foldIdx, *map(float, wNorm4), 0.0))

        pFree4, wFree4 = fitPredictNnls(x4All[tr], yTr, x4All[te], normalize=False)
        modelPreds["nnls_free_4src"].append(pFree4)
        weightRows.append(LinearWeightRow(scenario, "nnls_free_4src", foldIdx, *map(float, wFree4), 0.0))

        pFree3, wFree3 = fitPredictNnls(x3All[tr], yTr, x3All[te], normalize=False)
        modelPreds["nnls_free_3src_nowg"].append(pFree3)
        weightRows.append(LinearWeightRow(scenario, "nnls_free_3src_nowg", foldIdx, float(wFree3[0]), float(wFree3[1]), float(wFree3[2]), 0.0, 0.0))

        pRidge4, wRidge4, bRidge4 = fitPredictRidge(x4All[tr], yTr, x4All[te])
        modelPreds["ridge_4src"].append(pRidge4)
        weightRows.append(LinearWeightRow(scenario, "ridge_4src", foldIdx, *map(float, wRidge4), bRidge4))

        pRidge3, wRidge3, bRidge3 = fitPredictRidge(x3All[tr], yTr, x3All[te])
        modelPreds["ridge_3src_nowg"].append(pRidge3)
        weightRows.append(LinearWeightRow(scenario, "ridge_3src_nowg", foldIdx, float(wRidge3[0]), float(wRidge3[1]), float(wRidge3[2]), 0.0, bRidge3))

        # 折内零泄露版 PDF(仅雷达) + NNLS 融合
        x4QmTr = x4All[tr].copy()
        x4QmTe = x4All[te].copy()
        x4QmTr[:, 0] = trRadarQm
        x4QmTe[:, 0] = teRadarQm
        pQmNnls, wQmNnls = fitPredictNnls(x4QmTr, yTr, x4QmTe, normalize=False)
        modelPreds["infold_qm_radar_nnls_4src"].append(pQmNnls)
        weightRows.append(LinearWeightRow(scenario, "infold_qm_radar_nnls_4src", foldIdx, *map(float, wQmNnls), 0.0))

        # 机器学习对照与防过拟合组
        modelPreds["xgb_orig_7feat"].append(predictXgb(x7All[tr], yTr, x7All[te], 400, 42))
        modelPreds["xgb_no_spacetime_4src"].append(predictXgb(x4All[tr], yTr, x4All[te], 400, 42))
        modelPreds["xgb_reg_1stage_4src"].append(predictRegularizedXgb(phys4All[tr], yTr, phys4All[te], twoStage=False))
        modelPreds["xgb_reg_1stage_3src_nowg"].append(predictRegularizedXgb(phys3All[tr], yTr, phys3All[te], twoStage=False))
        modelPreds["xgb_reg_2stage_3src_nowg"].append(predictRegularizedXgb(phys3All[tr], yTr, phys3All[te], twoStage=True))

    return {name: np.concatenate(chunks) for name, chunks in modelPreds.items()}, weightRows


def runExperiment(root: Path) -> Path:
    data = pd.read_csv(root / "samples.csv.gz", parse_dates=["time"], float_precision="round_trip")
    prior = pd.read_csv(root / "predictions.csv.gz", parse_dates=["time"], float_precision="round_trip")
    folds = makeFolds(data, "time", 5)
    testIdx = np.concatenate([f.test for f in folds])
    foldLabels = np.repeat(np.arange(1, len(folds) + 1), [len(f.test) for f in folds])

    keys = ["sid", "time", "obs"]
    predTable = data.iloc[testIdx][keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(predTable, prior[keys], check_exact=True)
    if any(data.time.iloc[f.train].max() >= data.time.iloc[f.test].min() for f in folds):
        raise ValueError("时间折发生重叠，终止实验")
    predTable["fold"] = foldLabels
    truthAll = data.obs.to_numpy(dtype=float)[testIdx]

    scoreRows: list[FusionScore] = []
    allWeights: list[LinearWeightRow] = []

    for scenario in SCENARIOS:
        role, kind = scenario.split("_")
        frame = data.copy()
        frame["radar"] = data[role].to_numpy(dtype=float) / (12.0 if kind == "rate" else 1.0)
        np.testing.assert_allclose(frame["radar"].to_numpy()[testIdx], prior[scenario + "_radar"])

        preds, weights = runFoldModels(frame, folds, scenario)
        allWeights.extend(weights)

        # 验证原 7 维 XGBoost 与上轮 compare.py 结果逐条一致
        np.testing.assert_allclose(preds["xgb_orig_7feat"], prior[scenario + "_XGBoost"], atol=1e-6, rtol=1e-6)

        radarPred = preds["radar_raw"]
        for modelName, predicted in preds.items():
            predTable[f"{scenario}_{modelName}"] = predicted
            for foldNum in range(len(folds) + 1):
                mask = (foldLabels == foldNum) if foldNum > 0 else np.ones(len(testIdx), dtype=bool)
                obsSub = truthAll[mask]
                predSub = predicted[mask]
                radarSub = radarPred[mask]
                cont = continuousScore(obsSub, predSub)
                radarCont = continuousScore(obsSub, radarSub)
                ev01 = thresholdScore(obsSub, predSub, 0.1)
                ev10 = thresholdScore(obsSub, predSub, 10.0)
                scoreRows.append(FusionScore(
                    scenario=scenario,
                    model=modelName,
                    fold=foldNum,
                    n=cont.n,
                    rmse=cont.rmse,
                    deltaVsRadar=cont.rmse - radarCont.rmse,
                    mae=cont.mae,
                    bias=cont.meanBias,
                    r2=cont.r2,
                    kge=computeKge(obsSub, predSub),
                    ts01=ev01.ts,
                    ts10=ev10.ts,
                    pod10=ev10.pod,
                    far10=ev10.far,
                ))
        logger.info("场景 %s 无泄露折内融合实验完成", scenario)

    dest = root / datetime.now().strftime("fusion_exp_%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=False, exist_ok=False)
    scoresDf = pd.DataFrame([asdict(r) for r in scoreRows])
    weightsDf = pd.DataFrame([asdict(r) for r in allWeights])
    scoresDf.to_csv(dest / "scores.csv", index=False)
    weightsDf.to_csv(dest / "weights.csv", index=False)
    predTable.to_csv(dest / "predictions.csv.gz", index=False)

    summary = scoresDf.loc[scoresDf.fold == 0, [
        "scenario", "model", "rmse", "deltaVsRadar", "mae", "bias", "r2", "kge", "ts10",
    ]].sort_values(["scenario", "rmse"])
    logger.info("实验输出目录：%s\n%s", dest, summary.round(4).to_string(index=False))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="去重雷达严格无泄露折内融合对比实验")
    parser.add_argument("root", type=Path, help="配对样本目录（含 samples.csv.gz 与 predictions.csv.gz）")
    try:
        runExperiment(parser.parse_args().root)
    except Exception:
        logger.exception("无泄露融合实验运行失败")
        raise SystemExit(1)
