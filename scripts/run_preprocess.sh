#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 增量预处理（默认模式）：只处理新增时次，追加到已有 NC
# 用法: bash scripts/run_preprocess.sh

cd "$(dirname "$0")/../codes2/step1_preprocessor"
uv run python main.py
