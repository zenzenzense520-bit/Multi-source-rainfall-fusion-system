#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# VGLM 校正 + Tweedie 回归
# 用法: bash scripts/run_vglm.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step2_VGLM.VGLM
