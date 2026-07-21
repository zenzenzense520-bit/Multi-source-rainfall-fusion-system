#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 增量预处理（增量调度）：自动检测新增时次并追加
# 用法: bash scripts/run_preprocess.sh

cd "$(dirname "$0")/.."
uv run python -m codes2.utils.dispatch auto
