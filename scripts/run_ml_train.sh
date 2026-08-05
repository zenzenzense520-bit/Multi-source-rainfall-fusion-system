#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 两阶段 XGBoost 训练（含时序特征 3/6/12h 累计）
# 用法: bash scripts/run_ml_train.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step4_ml.train
