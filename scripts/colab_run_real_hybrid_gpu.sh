#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export NS_ENGINE="${NS_ENGINE:-cuda}"
export PYTHONUNBUFFERED=1
case "$NS_ENGINE" in
  cuda|js|cpp) ;;
  *) echo "NS_ENGINE must be cuda, cpp or js." >&2; exit 2 ;;
esac
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
  echo "The cloud launcher targets x86_64 Linux." >&2
  exit 2
fi
mode="${1:-run}"
case "$mode" in
  --prepare-l4-image|--run-l4-image) cache=/opt/faraday/runtime ;;
  run) cache="${XDG_CACHE_HOME:-$HOME/.cache}/faraday-ns" ;;
  *) echo "Invalid cloud launch mode." >&2; exit 2 ;;
esac
if [[ "$mode" != --prepare-l4-image ]]; then
  command -v nvidia-smi >/dev/null || { echo "Select an NVIDIA GPU runtime." >&2; exit 97; }
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
read -r cuda_major arch python_version < <(python3 - "$mode" <<'PY'
import sys
import torch
if not (3, 11) <= sys.version_info[:2] <= (3, 14):
    raise SystemExit("Use Python 3.11 through 3.14.")
if not torch.version.cuda:
    raise SystemExit("A CUDA-enabled PyTorch runtime is required.")
major = torch.version.cuda.split(".")[0]
if sys.argv[1] == "--prepare-l4-image":
    capability = (8, 9)
else:
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot access the GPU.")
    capability = torch.cuda.get_device_capability(0)
    if sys.argv[1] == "--run-l4-image" and capability != (8, 9):
        raise SystemExit("The L4 image requires an sm_89 GPU.")
if major not in ("12", "13") or capability < (7, 5):
    raise SystemExit(f"Unsupported CUDA {major} or GPU capability {capability}.")
print(major, "sm_%d%d" % capability, "%d.%d" % sys.version_info[:2])
PY
)
node_release=node-v26.15.1-linux-x64
node_sha=382e7f8a496c242fcfa2063d23d7904cb5b0629a6cb059e26548f047511e41ae
export PATH="$cache/$node_release/bin:$PATH"
export NODE_INCLUDE_DIR="$cache/$node_release/include/node"
export CUDA_ARCH="$arch"
export FARADAY_CUDA_ADDON="$cache/cell3d-cuda-$arch.node"
env_dir="$cache/python$python_version-cu$cuda_major-q0.17.0"
python="$env_dir/bin/python"
if [[ "$mode" != --run-l4-image ]]; then
  mkdir -p "$cache"
  work="$(mktemp -d "$cache/build.XXXXXXXX")"
  trap 'rm -rf "$work"' EXIT
  if [[ ! -x "$cache/$node_release/bin/node" ]]; then
    curl --fail --location --silent --show-error --retry 3 \
      "https://nodejs.org/dist/v26.15.1/$node_release.tar.xz" -o "$work/node.tar.xz"
    printf '%s  %s\n' "$node_sha" "$work/node.tar.xz" | sha256sum --check -
    tar -xJf "$work/node.tar.xz" -C "$work"
    mv -nT "$work/$node_release" "$cache/$node_release"
  fi
  if [[ "$NS_ENGINE" == cuda || "$mode" == --prepare-l4-image ]]; then
    command -v nvcc >/dev/null || { echo "CUDA advection requires nvcc in PATH." >&2; exit 97; }
    bash dns/build-cuda-cell3d.sh "$work/cell3d-cuda.node"
    if [[ "$mode" == --prepare-l4-image ]]; then
      mv "$work/cell3d-cuda.node" "$FARADAY_CUDA_ADDON"
    else
      export FARADAY_CUDA_ADDON="$work/cell3d-cuda.node"
    fi
  fi
  python3 -m venv --without-pip --system-site-packages "$env_dir"
  "$python" -m pip install --disable-pip-version-check --quiet \
    "cuda-quantum-cu${cuda_major}==0.17.0" "sympy==1.14.0" numpy scipy pandas matplotlib cirq-core
fi
[[ -x "$cache/$node_release/bin/node" && -x "$python" ]]
if [[ "$NS_ENGINE" == cuda ]]; then
  [[ -s "$FARADAY_CUDA_ADDON" ]]
fi
if [[ "$mode" == --prepare-l4-image ]]; then
  exit 0
fi
"$python" scripts/verify_heavy_dependencies.py
echo "Faraday engine $NS_ENGINE on $arch with Node $(node --version)"
"$python" scripts/run_hybrid_gpu_real.py
