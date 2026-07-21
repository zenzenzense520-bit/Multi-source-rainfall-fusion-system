#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# ML 产品评估（与观测和 BMA 对比）
# 用法: bash scripts/run_ml_evaluate.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step4_ml.evaluate
