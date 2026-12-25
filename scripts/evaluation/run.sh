#!/usr/bin/env bash
set -euo pipefail
# 修改：写入独立评估运行入口，统一写入 logs/。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m codes2.evaluation.benchmark "$@"
