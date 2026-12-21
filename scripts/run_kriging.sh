#!/usr/bin/env bash
# scripts/run_kriging.sh — 普通克里金站点插值（全量增量，可附加 --validate 做留一验证）
set -euo pipefail
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
echo "[run_kriging] Working dir: $(pwd)"
exec uv run python -m codes2.step_kriging.main "$@"
