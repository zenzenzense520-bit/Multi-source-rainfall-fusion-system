#!/usr/bin/env bash
set -euo pipefail
# 修改：雷达审计统一通过项目脚本启动，并写入 logs/。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m codes2.radar.audit "$@"
