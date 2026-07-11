#!/usr/bin/env bash
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"

if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN=$(command -v python3 || true)
fi

if [ -z "$PYTHON_BIN" ]; then
    echo "未找到 Python 3，请先安装 Python 或创建项目 .venv。" >&2
    exit 1
fi

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" -u launcher.py "$@"
