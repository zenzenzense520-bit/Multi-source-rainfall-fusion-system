#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
exec uv run python -m codes2.step4_BMA.02_bma_predict_best
