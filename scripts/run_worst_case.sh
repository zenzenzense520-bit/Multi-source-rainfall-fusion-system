#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 最不利原则极值场景 + 来源追踪
# 用法: bash scripts/run_worst_case.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.step5_worst_data_calculation.calculate
