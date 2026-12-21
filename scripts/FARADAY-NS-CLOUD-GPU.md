# Faraday Navier–Stokes in the cloud GPU workflow

Open the ready-to-run [Google Colab notebook](https://colab.research.google.com/github/12cymatics/quanqonscious/blob/feature/faraday-ns-cloud-gpu-integration/notebooks/faraday_ns_cloud_gpu.ipynb) with an NVIDIA GPU runtime selected.

The cloud entrypoint now runs two real workloads in one report:

1. The existing 29-method CUDA/CUDA-Q hybrid workload, which requires an NVIDIA CUDA GPU.
2. The repository's full 3-D nonlinear incompressible free-surface Navier–Stokes solver, invoked through dns/run-cell3d.mjs.

From the repository root on a Colab GPU runtime:

    bash scripts/colab_run_real_hybrid_gpu.sh

The run fails closed if the NVIDIA GPU or Node.js runtime is missing, if the NS solver refuses its requested state, or if the solver does not emit its final physical-time and divergence diagnostics.

## Controls

The Colab launcher accepts these environment variables:

| Variable | Default | Meaning |
|---|---:|---|
| STEPS | 256 | CUDA Vedic evolution steps |
| SHOTS | 4096 | CUDA-Q samples per quantum phase probe |
| NS_ENGINE | cpp | Existing C++ solver compiled to WebAssembly (js is the reference) |
| NS_THREADS | min(8, available CPU cores, radial cells) | Node worker threads for the solver's explicit viscous/advection terms |
| NS_PERIODS | 1 | Initial-mode periods to evolve |
| NS_FRAMES | 6 | Observation frames |
| NS_RADIUS_M | 0.012125 | Cell radius in metres |
| NS_DEPTH_M | 0.003 | Liquid depth in metres |
| NS_DENSITY | 998.2041322005837 | Fluid density in kg/m³ |
| NS_NU | 1.0035510043427237e-6 | Kinematic viscosity in m²/s |
| NS_GAMMA | 0.07273614042160757 | Surface tension in N/m |
| NS_GRAVITY | 9.80665 | Gravity in m/s² |
| NS_MODE | 4 | Initial radial/azimuthal mode index |
| NS_REL | 0.15 | Initial displacement as a fraction of liquid depth |
| NS_FREQ | 0 | Drive frequency in Hz; zero selects the solver's twice-initial-mode default |
| NS_ACCEL | 0 | Peak drive acceleration in m/s² |
| NS_NR | 12 | Radial cells |
| NS_NTH | 24 | Azimuthal cells |
| NS_NZ | 8 | Depth cells |

Example:

    NS_THREADS=16 NS_PERIODS=2 NS_MODE=6 NS_ACCEL=18 NS_FREQ=240 NS_NR=24 NS_NTH=64 NS_NZ=12 bash scripts/colab_run_real_hybrid_gpu.sh

## Reports

The parent report is written to runs/hybrid_real_gpu_report.json. A second report,
runs/hybrid_real_gpu_report_faraday_ns.json, contains the exact solver command,
configuration, parsed diagnostics and full solver transcript.

The report identifies execution backends separately. The CUDA/CUDA-Q workload uses
the NVIDIA GPU while the committed Faraday C++/WebAssembly solver advances concurrently
using Float64 arithmetic on the cloud host CPU, with Node worker threads for explicit terms. The NS result is
not labelled as GPU-computed. The existing dns/faraday_cell3d.cpp and
dns/faraday-cell3d.js implementations, boundary conditions, adaptive time-step
logic, pressure projection, energy accounting and divergence diagnostics remain the
solver being run; no replacement model is introduced.
