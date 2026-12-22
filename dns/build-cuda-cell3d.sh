#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd)"
include="${NODE_INCLUDE_DIR:-$(dirname "$(node -p 'process.execPath')")/../include/node}"
[[ -f "$include/node_api.h" ]] || { echo "Set NODE_INCLUDE_DIR to the matching Node headers" >&2; exit 1; }
nvcc -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false \
  -arch="${CUDA_ARCH:-native}" --shared --cudart=static -Xcompiler=-fPIC \
  -I"$include" "$source_dir/cell3d-cuda.cu" -o "${1:-$source_dir/cell3d-cuda.node}"
