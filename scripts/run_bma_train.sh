#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# BMA 组合权重训练（NNLS 替代 MCMC）
# 用法: bash scripts/run_bma_train.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step4_BMA.01_bma_train_combinatorial
