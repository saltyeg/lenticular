#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3.11"
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -e ".[model,test]"

# Apple SHARP's package depends on gsplat for its CUDA video renderer. This app
# uses SHARP prediction plus a local CPU point-splat renderer, so install SHARP
# without pulling the CUDA-only renderer dependency on macOS.
"$PYTHON_BIN" -m pip install --no-deps "sharp @ git+https://github.com/apple/ml-sharp.git"
