#!/bin/sh
# scripts/estimate_tokens.sh
# 估算 DeepSeek token 数量、费用及查询余额
# 用法:
#   echo "文本" | sh scripts/estimate_tokens.sh
#   sh scripts/estimate_tokens.sh --balance

PYTHON="C:/Users/wangyi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

exec "$PYTHON" "$SCRIPT_DIR/estimate_tokens.py" "$@"
