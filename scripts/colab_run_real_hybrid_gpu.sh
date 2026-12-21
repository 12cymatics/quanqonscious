#!/usr/bin/env bash
set -euo pipefail

STEPS="${STEPS:-256}"
SHOTS="${SHOTS:-4096}"
OUTPUT="${OUTPUT:-runs/hybrid_real_gpu_report.json}"
NS_PERIODS="${NS_PERIODS:-1}"
NS_ENGINE="${NS_ENGINE:-cpp}"
NS_MODE="${NS_MODE:-4}"
NS_REL="${NS_REL:-0.15}"
NS_FREQ="${NS_FREQ:-0}"
NS_ACCEL="${NS_ACCEL:-0}"
NS_NR="${NS_NR:-12}"
NS_NTH="${NS_NTH:-24}"
NS_NZ="${NS_NZ:-8}"
NS_FRAMES="${NS_FRAMES:-6}"
NS_RADIUS_M="${NS_RADIUS_M:-0.012125}"
NS_DEPTH_M="${NS_DEPTH_M:-0.003}"
NS_DENSITY="${NS_DENSITY:-998.2041322005837}"
NS_NU="${NS_NU:-1.0035510043427237e-6}"
NS_GAMMA="${NS_GAMMA:-0.07273614042160757}"
NS_GRAVITY="${NS_GRAVITY:-9.80665}"
NS_R_STRETCH="${NS_R_STRETCH:-2.2}"
NS_Z_STRETCH="${NS_Z_STRETCH:-2.2}"
if [ -z "${NS_THREADS:-}" ]; then
  NS_THREADS="$(nproc)"
  if [ "$NS_THREADS" -gt 8 ]; then NS_THREADS=8; fi
  if [ "$NS_THREADS" -gt "$NS_NR" ]; then NS_THREADS="$NS_NR"; fi
fi
if [ "$NS_THREADS" -lt 1 ] || [ "$NS_THREADS" -gt "$NS_NR" ]; then
  echo "NS_THREADS must be between 1 and NS_NR (radial cells); got $NS_THREADS threads and NS_NR=$NS_NR." >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU runtime required: nvidia-smi is not available." >&2
  exit 97
fi

NODE_MAJOR=0
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -p 'Number(process.versions.node.split(".")[0])')"
fi
if [ "$NODE_MAJOR" -lt 18 ]; then
  echo "Installing Node.js 20 for the committed Faraday NS solver..."
  apt-get update
  apt-get install -y ca-certificates curl gnupg
  mkdir -p /etc/apt/keyrings
  curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg
  echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_20.x nodistro main" > /etc/apt/sources.list.d/nodesource.list
  apt-get update
  apt-get install -y nodejs
fi

NODE_MAJOR="$(node -p 'Number(process.versions.node.split(".")[0])')"
if [ "$NODE_MAJOR" -lt 18 ]; then
  echo "Node.js 18 or newer is required for the Faraday solver; found $(node --version)." >&2
  exit 98
fi

echo "NVIDIA cloud GPU:"
nvidia-smi
echo "Faraday NS: engine=${NS_ENGINE}, threads=${NS_THREADS}, periods=${NS_PERIODS}, grid=${NS_NR}x${NS_NTH}x${NS_NZ}"

python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install --upgrade numpy pandas sympy matplotlib scipy cirq qiskit qiskit-aer cuda-quantum

python3 - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('GPU runtime required: torch.cuda.is_available() is false.')
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'device', torch.cuda.get_device_name(0))
PY

python3 scripts/verify_heavy_dependencies.py
python3 scripts/run_hybrid_gpu_real.py \
  --steps "${STEPS}" \
  --shots "${SHOTS}" \
  --output "${OUTPUT}" \
  --ns-engine "${NS_ENGINE}" \
  --ns-threads "${NS_THREADS}" \
  --ns-periods "${NS_PERIODS}" \
  --ns-mode "${NS_MODE}" \
  --ns-relative-amplitude "${NS_REL}" \
  --ns-frequency "${NS_FREQ}" \
  --ns-acceleration "${NS_ACCEL}" \
  --ns-radial-cells "${NS_NR}" \
  --ns-azimuthal-cells "${NS_NTH}" \
  --ns-depth-cells "${NS_NZ}" \
  --ns-frames "${NS_FRAMES}" \
  --ns-radius-m "${NS_RADIUS_M}" \
  --ns-depth-m "${NS_DEPTH_M}" \
  --ns-density "${NS_DENSITY}" \
  --ns-kinematic-viscosity "${NS_NU}" \
  --ns-surface-tension "${NS_GAMMA}" \
  --ns-gravity "${NS_GRAVITY}" \
  --ns-radial-stretch "${NS_R_STRETCH}" \
  --ns-depth-stretch "${NS_Z_STRETCH}"
