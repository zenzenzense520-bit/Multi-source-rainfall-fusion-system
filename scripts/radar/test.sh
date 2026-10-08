#!/usr/bin/env bash
set -euo pipefail
# 修改：雷达索引回归测试与语法检查统一从 scripts/ 运行。
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
bash -n scripts/radar/audit.sh scripts/radar/inspect_mask.sh scripts/radar/rebuild.sh scripts/radar/test.sh
bash scripts/run_with_log.sh uv run --no-sync python -m compileall -q codes2/radar
bash scripts/run_with_log.sh uv run --no-sync python -m unittest codes2.radar.test_index -v
