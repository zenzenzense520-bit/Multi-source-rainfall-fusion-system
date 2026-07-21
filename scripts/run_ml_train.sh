#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
export DACHUANG_ROOT="D:\dachuang"
# 两阶段 XGBoost 训练（含时序特征 3/6/12h 累计）
# 用法: bash scripts/run_ml_train.sh

cd "$(dirname "$0")/../codes2"
uv run python -m step4_ml.train
