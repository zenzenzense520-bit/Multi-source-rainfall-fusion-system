#!/usr/bin/env bash
set -euo pipefail
# 新增：去重雷达严格无泄露折内融合对比实验入口，日志输出至 logs/。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m codes2.radar.fusion_experiment "$@"
