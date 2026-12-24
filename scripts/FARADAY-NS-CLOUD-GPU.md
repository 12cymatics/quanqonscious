# Faraday waves on Google Colab and Cloud Batch

## When the repository is private

Both notebooks download the simulator from this repository. Once it is private they need a key that may read it. This is done once:

1. Open [a new fine-grained token on GitHub](https://github.com/settings/personal-access-tokens/new?name=Colab&contents=read). Under **Repository access** choose **Only select repositories** and pick `quanqonscious`. Under **Permissions**, **Contents** must be **Read-only**. Press **Generate token** and copy it.
2. In the Colab notebook, open **Secrets** (the key icon on the left). Add a secret named `GITHUB_KEY`, paste the token as its value and switch on **Notebook access**.
3. Colab asks to see your GitHub account when a link on this page opens a notebook. Let it include private repositories.

The key stays in your Colab account. The notebook passes it to Git for the download and writes it to no file. When it expires, make a new one and replace the value.

## Interactive Stone Basin Studio

[Open the interactive Faraday GPU simulator](https://colab.research.google.com/github/12cymatics/quanqonscious/blob/2ec6d1e88b188bc183e03dbf2a5486add9da0718/notebooks/faraday_ns_cloud_gpu.ipynb). Choose **Runtime → Change runtime type → T4 GPU** and press **▶** on the single cell. The first launch downloads [the pinned solver](https://github.com/12cymatics/quanqonscious/commit/eaac11af98eb889c6c976a184f8037678aa9bd33) and compiles the CUDA modules for the assigned device. When the worker loads its CUDA kernel, the notebook prints the GPU name and opens the studio below the build output.

Keep the notebook connected. Running the cell again starts a new basin and reuses the compiled modules in the same runtime. Save any exports first.

Use the same drive, depth, vessel, grid and viewing controls as in the standalone HTML. The top bar shows the assigned GPU. Pause preserves the state in the runtime. A restart or a new physical configuration replaces that state. Playback uses the received observations. Save exports before choosing **Runtime → Disconnect and delete runtime**.

The original starting grid and 4,392 Hz drive are preserved. Check the wavelength warning and grid convergence before interpreting the pattern. The solver retains the physical time step constraints when changing the display rate.

CUDA computes momentum advection, cylindrical curvature, viscous fluxes and the adaptive trajectories of 4,096 passive tracers. Native C++ computes the surface stresses, pressure projection and free-surface update. The pressure solver requires a true relative residual below 1e-11. The exact polynomial compiler supplies the binary64 coefficients. A CUDA error stops the run. The C++/WebAssembly and JavaScript settings select the local browser engines explicitly.

The status strip shows milliseconds per computed step and the number of steps received per active second, including transfer time. The session keeps advancing while observations travel to the browser. When multiple updates are waiting it sends the newest complete observation with the accumulated step count and computation time. The solver suspends further advances after ten seconds without a request. The Colab runtime stays allocated until disconnected.

## Recorded runs

[Open the batch GPU notebook](https://colab.research.google.com/github/12cymatics/quanqonscious/blob/2ec6d1e88b188bc183e03dbf2a5486add9da0718/notebooks/faraday_ns_batch_gpu.ipynb) for a fixed-duration run with downloadable fields and reports. Choose **Runtime → Change runtime type → GPU** and **Run all**. The batch notebook loads [solver revision 35a8ea9d](https://github.com/12cymatics/quanqonscious/commit/35a8ea9db876f53df9057899266f5184abade8bf) and verifies the checkout before launch. Change `SOURCE_REF` to another full Git commit to select a different revision.

The example drives a 3 mm layer of water at 18 m/s² peak acceleration. It records 24 observations over one initial-mode period, plus the initial surface. Drag the frame slider to compare surface height at a fixed colour scale with energy and divergence. Save the ZIP before the runtime disconnects. The example grid and duration are starting values for exploring the response. Establish spatial and time convergence for any physical comparison.

## Batch execution

The pinned circular cell evolves the nonlinear incompressible free-surface Navier–Stokes equations. CUDA computes all three components of momentum advection and the cylindrical curvature terms on every step. In parallel, CPU workers evaluate the viscous stresses. The host applies the combined momentum increment, solves the pressure projection and advances the surface. A failed CUDA update stops the run. The report counts completed CUDA updates and records their kernel time separately from the end-to-end elapsed time.

The CUDA and WebAssembly versions share [the same transport formulas](../dns/cell3d-transport.hpp). The [stencil compiler](../dns/vedic-fluid.js) retains the raw cubic coefficients and the applied coefficients. On radial lines it enforces the affine volume flux moments across the full radius, including the first rings where the volume contains a factor of r. Depth lines use a correction factor of `1 − 16σ²(1 − σ)²`. Both corrections preserve the original quadratic and cubic flux moments about each face. Periodic angular rows use their full projected coefficients. Coefficient construction uses rational arithmetic. The evolving fields, time integration and projection use Float64.

A separate PyTorch workload runs the serial, concurrent and parallel schedules for the 29 operations. CUDA-Q samples four-qubit circuits on its NVIDIA simulator. Those samples affect the tensor schedules only. The fluid pressure, forcing and surface calculations use the cell parameters and state.

## Run from a GPU host

Use x86-64 Linux with an NVIDIA GPU of compute capability 7.5 or newer, a compatible driver and toolkit with `nvcc`, CUDA 12 or 13 PyTorch, Python 3.11–3.14, pip, venv, curl, xz and a C++ compiler. The launcher installs a checksum-verified Node 26.15.1 release and a Python environment with CUDA-Q 0.17.0 matched to the PyTorch CUDA major version.

```bash
NS_ACCEL=18 NS_FRAMES=24 bash scripts/colab_run_real_hybrid_gpu.sh
```

For a fluid-only run, use Python with NumPy and Node 22 or newer. The second command below compares all three advection components against the analytic refinement case on flat and deformed surfaces. It then compares the driven and unforced trajectories on the host engines and checks the driven fields against the GPU. It requires the compiled module from the first command.

```bash
bash dns/build-cuda-cell3d.sh
python3 scripts/check_faraday_ns_cloud.py --cuda
python3 scripts/run_faraday_ns_cloud.py --ns-engine cuda --ns-acceleration 18 --ns-frames 24
```

For a CPU reference, use `python3 scripts/run_faraday_ns_cloud.py --ns-engine cpp` or select `js`. The combined launcher always requires the GPU for the separate workloads.

## Google Cloud Batch

Use a clean Git checkout, Python 3.12 and authenticated gcloud. Choose an existing project with billing, the Cloud Build, Artifact Registry, Batch, Compute Engine, Cloud Logging and Cloud Storage APIs enabled, an existing regional Docker repository, an output bucket and regional quota for one G2 VM with an L4. The builder needs permission to push the image. The submitting identity needs build and job submission rights and permission to act as the Batch service account. Give the worker account Batch Agent Reporter, Logs Writer, read access to the image and create access to the results bucket. See [Batch setup](https://cloud.google.com/batch/docs/get-started) and [GPU jobs](https://cloud.google.com/batch/docs/create-run-job-gpus).

Set the five shell variables below to the project ID, region, repository name, service account email and Cloud Storage prefix (such as `gs://your-bucket/faraday`). Preview locally with no Cloud API calls.

```bash
export NS_ACCEL=18 NS_FRAMES=24
batch=(python3 scripts/gcp/batch.py
  --project "$PROJECT_ID" --region "$REGION"
  --repository "$ARTIFACT_REPO" --service-account "$BATCH_SERVICE_ACCOUNT"
  --results "$RESULTS_URI")
"${batch[@]}"
```

**The next command incurs charges.** It builds the container from committed files, pins its digest and submits one `g2-standard-4` task with a 100 GB boot disk, no automatic retries and a one-hour task limit. Cloud Build, registry storage and output storage are billed independently. Set `--timeout` in seconds to change the task limit.

```bash
"${batch[@]}" --submit
```

The launcher prints the image digest, the command to inspect the job and a unique results path. Reuse the same image and revision by supplying `--digest "$IMAGE_DIGEST"` with the full `sha256:…` digest. The worker checks the revision before starting. It uploads files with create-only preconditions and writes `_SUCCESS.json` last. Only a prefix containing that manifest represents a complete upload.

## Controls

The table gives the shell and Batch defaults. The batch notebook overrides acceleration and frame count. Radius and depth in the notebook are in millimetres.

| Variable | Default | Meaning |
|---|---:|---|
| NS_ENGINE | cuda | CUDA advection with C++ host, or explicit cpp and js references |
| NS_THREADS | Up to 8 | Total host threads limited by CPU affinity and radial count |
| NS_RADIUS_M | 0.012125 | Radius in metres |
| NS_DEPTH_M | 0.003 | Rest depth in metres |
| NS_DENSITY | 998.2041322005837 | Density in kg/m³ |
| NS_NU | 1.0035510043427237e-6 | Kinematic viscosity in m²/s |
| NS_GAMMA | 0.07273614042160757 | Surface tension in N/m |
| NS_GRAVITY | 9.80665 | Gravity in m/s² |
| NS_MODE | 4 | Azimuthal order m, below half the angular cell count |
| NS_RADIAL_INDEX | 1 | Index n of the positive zero of Jₘ, starting at one |
| NS_REL | 0.15 | Scale of the initial Bessel profile relative to rest depth |
| NS_FREQ | 0 | Drive in Hz, with zero selecting twice the seed mode frequency |
| NS_ACCEL | 0 | Peak acceleration in m/s², with zero selecting unforced decay |
| NS_PERIODS | 1 | Simulated time in initial-mode periods |
| NS_FRAMES | 6 | Equally spaced observations after the initial state |
| NS_NR / NS_NTH / NS_NZ | 12 / 24 / 8 | Radial, angular and depth counts, at least 4 / 8 / 4 with even angular count |
| NS_R_STRETCH / NS_Z_STRETCH | 2.2 / 2.2 | Radial and depth grading, zero for uniform spacing |
| STEPS / SHOTS / SEED | 256 / 4096 / 290435 | Tensor schedule steps, shots per quantum probe and seed |
| OUTPUT | runs/hybrid_real_gpu_report.json | Combined report path on a local host |

The seed uses `k = jₘ,ₙ / R` and `ω² = (gk + γk³/ρ) tanh(kh)`. Elevation starts at `NS_REL × h × Jₘ(kr) × cos(mθ)`. The measured peak depends on this profile. The solver limits each step by the evolving stability conditions and the time to the next observation. Changing the observation count can change the time-step sequence.

## Results

The combined report links the revision, hardware, CUDA-Q measurements, tensor traces and fluid run. The separate `*_faraday_ns.json` includes the requested inputs, resolved drive frequency, time series, projection residuals, divergence, energies, timings and the SHA-256 digest of `*_faraday_fields.npz`. A successful run confirms that the requested trajectory completed and passed data checks. Physical validation requires independent measurements.

Load the archive with `numpy.load(path, allow_pickle=False)`. For R radial, A angular and Z depth cells, T includes time zero.

| Array | Shape | Quantity |
|---|---|---|
| radius_faces_m, theta_faces_rad, sigma_faces | R+1, A+1, Z+1 respectively | Staggered grid edges |
| time_s | T | Physical observation times |
| eta_m, eta_rate_m_s | T × R × A | Elevation and rate of change |
| u_m_s | (R+1) × A × Z | Final radial velocity |
| v_m_s | R × A × Z | Final azimuthal velocity |
| w_m_s, omega_m_s | R × A × (Z+1) | Final vertical and transformed vertical velocities |
| pressure_pa | R × A × Z | Final projection pressure |
