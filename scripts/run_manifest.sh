#!/usr/bin/env bash
set -euo pipefail
export PYTHONIOENCODING=utf-8
# 为 nc 产品生成 manifest 证据链
# 用法: bash scripts/run_manifest.sh processed1/final_product/precip_bma_final.nc

cd "$(dirname "$0")/.."
uv run python -m codes2.utils.manifest "$@"
