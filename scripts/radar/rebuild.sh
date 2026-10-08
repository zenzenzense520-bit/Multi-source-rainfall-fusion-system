#!/usr/bin/env bash
set -euo pipefail
# 修改：雷达候选重建只通过项目脚本启动，输出写入 logs/。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m codes2.radar.rebuild "$@"
