#!/usr/bin/env bash
set -euo pipefail
# 语法检查所有 Python 文件
# 用法: bash scripts/check_syntax.sh

cd "$(dirname "$0")/.."
echo "========== 检查 codes2/ 语法 =========="
find codes2 -name "*.py" -exec uv run python -m py_compile {} \;
echo "全部通过"
