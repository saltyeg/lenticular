#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
elif [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
else
  PYTHON_BIN="python"
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3.11"
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

if [ ! -d "external/3d-photo-inpainting/.git" ]; then
  mkdir -p external
  git clone --depth 1 https://github.com/vt-vl-lab/3d-photo-inpainting.git external/3d-photo-inpainting
fi

"$PYTHON_BIN" -m pip install -e ".[model,test]"

repo="external/3d-photo-inpainting"
mkdir -p "$repo/checkpoints"

download_if_missing() {
  local output="$1"
  shift
  if [ ! -f "$output" ]; then
    local tmp="${output}.part"
    rm -f "$tmp"
    for url in "$@"; do
      echo "Downloading $(basename "$output") from $url"
      if curl --fail --location --connect-timeout 20 --speed-limit 1024 --speed-time 30 --max-time 900 "$url" -o "$tmp"; then
        mv "$tmp" "$output"
        return 0
      fi
      rm -f "$tmp"
    done
    echo "Failed to download $(basename "$output")" >&2
    return 1
  fi
}

download_if_missing "$repo/checkpoints/color-model.pth" \
  "https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/color-model.pth" \
  "https://huggingface.co/camenduru/3d-photo-inpainting/resolve/main/color-model.pth"
download_if_missing "$repo/checkpoints/depth-model.pth" \
  "https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/depth-model.pth" \
  "https://huggingface.co/camenduru/3d-photo-inpainting/resolve/main/depth-model.pth"
download_if_missing "$repo/checkpoints/edge-model.pth" \
  "https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/edge-model.pth" \
  "https://huggingface.co/camenduru/3d-photo-inpainting/resolve/main/edge-model.pth"

echo "3D Photo Inpainting worker dependencies and weights are ready."
