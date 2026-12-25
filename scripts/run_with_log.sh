#!/usr/bin/env bash
set -euo pipefail

# 统一为运行脚本提供 logs/ 文件输出，命令退出码原样返回。
projectRoot="$(cd "$(dirname "$0")/.." && pwd)"
logDirectory="$projectRoot/logs"
mkdir -p "$logDirectory"

if [[ "$#" -eq 0 ]]; then
  echo "用法: bash scripts/run_with_log.sh <command> [args...]" >&2
  exit 2
fi

logFile="$logDirectory/$(date +%Y%m%d_%H%M%S)_run.log"
"$@" 2>&1 | tee "$logFile"
exit "${PIPESTATUS[0]}"