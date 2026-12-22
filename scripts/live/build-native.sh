#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
include="${NODE_INCLUDE_DIR:-$(dirname "$(node -p 'process.execPath')")/../include/node}"
[[ -f "$include/node_api.h" ]] || { echo "Matching Node headers required" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
compiler="${CXX:-g++}"
"$compiler" -std=c++17 -O3 -march=native -ffp-contract=off -fPIC -fvisibility=hidden \
  -I"$include" -c "$here/native.cpp" -o "$work/native.o"
nvcc -ccbin "$compiler" -std=c++17 -O3 --fmad=false --prec-div=true --prec-sqrt=true --ftz=false \
  -arch="${CUDA_ARCH:-native}" --shared --cudart=static -Xcompiler=-fPIC \
  "$here/viscosity.cu" "$work/native.o" -o "${1:-$here/native.node}"
