#!/usr/bin/env bash
# scripts/run_pdf.sh
# Run PDF correction (QM enabled only for radar, skipped for DL/WG/EC)
set -euo pipefail
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
echo "[run_pdf] Working dir: $(pwd)"
uv run python -m codes2.step3_PDF.PDF
