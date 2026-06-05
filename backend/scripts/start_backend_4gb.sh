#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
export LENTICULAR_MEMORY_LIMIT_GB=4
unset LENTICULAR_SHARP_INTERNAL_RES
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
