#!/usr/bin/env bash
set -euo pipefail
# 新增：全量 pytest 回归测试脚本，统一通过 run_with_log.sh 输出日志至 logs/。
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m pytest codes2 -q
