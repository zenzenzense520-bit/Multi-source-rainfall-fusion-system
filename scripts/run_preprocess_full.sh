#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 全量重建：删除所有输出 NC，从头处理所有文件
# 用法: bash scripts/run_preprocess_full.sh

cd "$(dirname "$0")/../codes2/step1_preprocessor"
uv run python main.py --full
