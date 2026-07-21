#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# XGBoost 全网格推理生成 precip_ml.nc
# 用法: bash scripts/run_ml_predict.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step4_ml.predict
