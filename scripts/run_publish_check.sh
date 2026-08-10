#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 发布前自检：对 nc 产品运行全量检查并输出结构化报告
# 用法: bash scripts/run_publish_check.sh processed1/final_product/precip_bma_final.nc

cd "$(dirname "$0")/.."
uv run python -m codes2.utils.publish_check "$@"
