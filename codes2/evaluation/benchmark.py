"""已写入：原始四源同样本评估入口；结果写入独立目录。"""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from xgboost import XGBClassifier, XGBRegressor

from codes2.utils.logger import get_logger
from .data import RAW_SOURCES, loadSamples
from .metrics import ContinuousScore, FloatArray, ThresholdScore, continuousScore, thresholdScore
from .protocol import assignEvents, makeFolds

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelScore(ContinuousScore):
    model: str
    fold: int


@dataclass(frozen=True)
class ModelThreshold(ThresholdScore):
    model: str
    fold: int


@dataclass(frozen=True)
class FoldRecord:
    fold: int
    trainCount: int
    testCount: int
    trainStart: str
    trainEnd: str
    testStart: str
    testEnd: str
    trainEvents: tuple[str, ...]
    testEvents: tuple[str, ...]


@dataclass(frozen=True)
class InputRecord:
    path: str
    size: int
    modifiedNs: int


@dataclass(frozen=True)
class RunRecord:
    protocol: str
    seed: int
    trees: int
    folds: int
    inputRows: int
    commonRows: int
    uniqueHours: int
    sampleFingerprint: str
    features: tuple[str, ...]
    thresholds: tuple[float, ...]
    inputs: tuple[InputRecord, ...]
    gitCommit: str
    gitStatus: str
    xgboostVersion: str
    sklearnVersion: str
    limitation: str


def predictXgb(
    trainX: FloatArray, trainY: FloatArray, testX: FloatArray,
    trees: int, seed: int,
) -> FloatArray:
    wet = trainY >= 0.1
    if not wet.any():
        logger.warning("训练折全为干样本，XGBoost 明确退化为零降水")
        return np.zeros(len(testX), dtype=float)
    gate = np.ones(len(testX), dtype=bool)
    if not wet.all():
        classifier = XGBClassifier(
            n_estimators=trees, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=seed,
            objective="binary:logistic", scale_pos_weight=float((~wet).sum() / wet.sum()),
        )
        classifier.fit(trainX, wet.astype(int))
        gate = classifier.predict(testX) == 1
    else:
        logger.warning("训练折全为湿样本，跳过无法训练的二分类器")
    if wet.sum() < 10:
        logger.warning("训练折湿样本不足 10，强度退化为训练湿样本均值")
        intensity = np.full(len(testX), trainY[wet].mean())
    else:
        regressor = XGBRegressor(
            n_estimators=trees, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=seed,
            objective="reg:squarederror",
        )
        # 固定轮数；测试折不参与早停、调参、阈值选择。
        regressor.fit(trainX[wet], trainY[wet])
        intensity = regressor.predict(testX)
    return np.where(gate, np.maximum(intensity, 0), 0).astype(float)


def gitInfo(root: Path, *arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *arguments], text=True,
            encoding="utf-8", stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        logger.warning("Git 运行记录不可用：%s", error)
        return "unavailable"


def main() -> None:
    root = Path(os.environ.get("DACHUANG_ROOT", Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description="严格同小时原始四源评估")
    parser.add_argument("--cv", choices=("time", "random", "event", "holdout"), default="time")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=400)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--holdout-event")
    parser.add_argument("--station-file", type=Path, default=root / "DATA/卢亚静-257气象.xlsx")
    parser.add_argument("--source-dir", type=Path, default=root / "processed1/clipped_v2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trees < 1:
        parser.error("--trees 必须大于零")
    if args.cv in ("event", "holdout") and args.events is None:
        parser.error("事件验证需要 --events 清单；不自动把自然日当作事件")
    if args.holdout_event and args.cv != "holdout":
        parser.error("--holdout-event 只能与 --cv holdout 一起使用")
    if args.cv == "holdout" and not args.holdout_event:
        parser.error("--cv holdout 需要 --holdout-event")
    output = args.output or root / "processed1/evaluation" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output}")
    samples, inputRows = loadSamples(args.station_file, args.source_dir)
    if args.events:
        samples = assignEvents(samples, args.events)
    folds = makeFolds(samples, args.cv, args.k, args.seed, args.holdout_event)
    logger.info("原始观测 %d；共同有效样本 %d；时次 %d；验证折 %d",
                inputRows, len(samples), samples.time.nunique(), len(folds))
    logger.warning("该入口评估原始源融合；不代表完整 VGLM/PDF 管线或严格业务预报验证")
    if args.cv == "random":
        logger.warning("随机行切分仅用于诊断，不代表跨事件泛化")
    output.mkdir(parents=True, exist_ok=False)
    names = [source.name for source in RAW_SOURCES]
    features = names + ["lon", "lat", "hour"]
    thresholds = (0.1, 1.0, 5.0, 10.0)
    scores: list[ModelScore] = []
    categorical: list[ModelThreshold] = []
    foldRecords: list[FoldRecord] = []
    for number, fold in enumerate(folds, 1):
        train, test = samples.iloc[fold.train], samples.iloc[fold.test]
        trainY, testY = train.obs.to_numpy(dtype=float), test.obs.to_numpy(dtype=float)
        predictions: dict[str, FloatArray] = {
            name: test[name].to_numpy(dtype=float) for name in names
        }
        predictions["mean"] = test[names].mean(axis=1).to_numpy(dtype=float)
        weights, _ = nnls(train[names].to_numpy(dtype=float), trainY)
        if weights.sum() == 0:
            logger.warning("折 %d 的 NNLS 权重全零，回退至等权平均", number)
            weights = np.ones(len(names))
        predictions["NNLS"] = test[names].to_numpy(dtype=float) @ (weights / weights.sum())
        predictions["XGBoost"] = predictXgb(
            train[features].to_numpy(dtype=float), trainY,
            test[features].to_numpy(dtype=float), args.trees, args.seed,
        )
        predictionRows = test[["sid", "time", "obs"]].copy()
        if "eventId" in test:
            predictionRows["eventId"] = test.eventId
        for name, predicted in predictions.items():
            scores.append(ModelScore(**asdict(continuousScore(testY, predicted)), model=name, fold=number))
            categorical.extend(ModelThreshold(
                **asdict(thresholdScore(testY, predicted, threshold)), model=name, fold=number,
            ) for threshold in thresholds)
            predictionRows[name] = predicted
        predictionRows.to_csv(output / f"predictions_fold_{number}.csv.gz", index=False)
        foldRecords.append(FoldRecord(
            number, len(train), len(test), str(train.time.min()), str(train.time.max()),
            str(test.time.min()), str(test.time.max()),
            tuple(sorted(train.eventId.unique())) if "eventId" in train else (),
            tuple(sorted(test.eventId.unique())) if "eventId" in test else (),
        ))
        logger.info("折 %d 完成：训练 %d，测试 %d", number, len(train), len(test))
    pd.DataFrame([asdict(row) for row in scores]).to_csv(output / "continuous.csv", index=False)
    pd.DataFrame([asdict(row) for row in categorical]).to_csv(output / "thresholds.csv", index=False)
    pd.DataFrame([asdict(row) for row in foldRecords]).to_csv(output / "folds.csv", index=False)
    paths = [args.station_file] + [args.source_dir / source.file for source in RAW_SOURCES]
    if args.events:
        paths.append(args.events)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(samples, index=False).values.tobytes()).hexdigest()
    record = RunRecord(
        args.cv, args.seed, args.trees, len(folds), inputRows, len(samples), samples.time.nunique(),
        fingerprint, tuple(features), thresholds,
        tuple(InputRecord(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths),
        gitInfo(root, "rev-parse", "HEAD"), gitInfo(root, "status", "--short"),
        version("xgboost"), version("scikit-learn"),
        "输入须已统一时区、单位和小时累积口径；未核验起报时刻/lead与业务可用性；"
        "time 不等于整场留出；event/holdout 不保证训练事件均早于测试事件；"
        "缺测按四源公共样本排除；当前七维特征模型不同于生产 ML；未评估上游监督订正。",
    )
    (output / "run.json").write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("评估完成，结果目录：%s", output)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger(__name__).exception("评估失败，未完成的目录不得视为有效结果")
        raise SystemExit(1)
