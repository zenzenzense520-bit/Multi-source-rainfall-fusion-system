#!/usr/bin/env bash
set -euo pipefail
# 修改：只读检查雷达原始 nodata 掩膜，日志归入 logs/。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash scripts/run_with_log.sh uv run --no-sync python -m codes2.radar.mask_audit "$@"
