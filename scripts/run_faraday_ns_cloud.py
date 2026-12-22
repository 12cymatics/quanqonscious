#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = (
    ("engine", "engine", "NS_ENGINE", str, "cuda"),
    ("threads", "threads", "NS_THREADS", int, None),
    ("periods", "periods", "NS_PERIODS", float, 1.0),
    ("frames", "frames", "NS_FRAMES", int, 6),
    ("mode", "m", "NS_MODE", int, 4),
    ("radial-index", "radialIndex", "NS_RADIAL_INDEX", int, 1),
    ("relative-amplitude", "rel", "NS_REL", float, 0.15),
    ("frequency", "freq", "NS_FREQ", float, 0.0),
    ("acceleration", "accel", "NS_ACCEL", float, 0.0),
    ("radius-m", "R", "NS_RADIUS_M", float, 0.012125),
    ("depth-m", "h", "NS_DEPTH_M", float, 0.003),
    ("density", "rho", "NS_DENSITY", float, 998.2041322005837),
    ("kinematic-viscosity", "nu", "NS_NU", float, 1.0035510043427237e-6),
    ("surface-tension", "gamma", "NS_GAMMA", float, 0.07273614042160757),
    ("gravity", "g", "NS_GRAVITY", float, 9.80665),
    ("radial-cells", "nr", "NS_NR", int, 12),
    ("azimuthal-cells", "nth", "NS_NTH", int, 24),
    ("depth-cells", "nz", "NS_NZ", int, 8),
    ("radial-stretch", "rStretch", "NS_R_STRETCH", float, 2.2),
    ("depth-stretch", "zStretch", "NS_Z_STRETCH", float, 2.2),
)
ENGINES = {
    "cuda": (
        "CUDA Float64 advection and C++/WebAssembly",
        "dns/cell3d-cuda.cu + dns/faraday_cell3d.cpp",
    ),
    "cpp": ("C++/WebAssembly Float64", "dns/faraday_cell3d.cpp via dns/faraday-cell3d-wasm.js"),
    "js": ("JavaScript Float64", "dns/faraday-cell3d.js"),
}


def add_ns_options(parser):
    for flag, _, env, convert, default in OPTIONS:
        parser.add_argument(
            "--ns-" + flag,
            type=convert,
            default=os.environ.get(env, default),
            choices=tuple(ENGINES) if flag == "engine" else None,
            help=env,
        )
    parser.add_argument(
        "--output", type=Path, default=os.environ.get("OUTPUT", "runs/hybrid_real_gpu_report.json")
    )


def ns_parameters(args):
    if args.ns_threads is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        if not cpus:
            raise ValueError("Specify NS_THREADS when CPU affinity is unavailable")
        args.ns_threads = min(8, cpus, args.ns_radial_cells)
    params = {key: getattr(args, "ns_" + flag.replace("-", "_")) for flag, key, *_ in OPTIONS}
    params["contact"] = "pinned"
    for key, value in params.items():
        if isinstance(value, str):
            continue
        if not math.isfinite(value) or (isinstance(value, int) and abs(value) > 2**53 - 1):
            raise ValueError(f"Unrepresentable Faraday input {key}={value}")
    for key in ("R", "h", "rho", "nu", "gamma", "periods", "frames"):
        if params[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("freq", "accel", "g", "rStretch", "zStretch", "m"):
        if params[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    nr, nth, nz = (params[k] for k in ("nr", "nth", "nz"))
    if nr < 4 or nth < 8 or nth % 2 or nz < 4:
        raise ValueError("Require nr >= 4, even nth >= 8, nz >= 4")
    if (
        not 1 <= params["threads"] <= nr
        or not 1 <= params["radialIndex"] <= nr
        or 2 * params["m"] >= nth
    ):
        raise ValueError("Threads and radial index must lie in [1,nr], azimuthal mode below nth/2")
    if params["engine"] not in ENGINES:
        raise ValueError(f"Unsupported NS engine {params['engine']}")
    if params["engine"] != "js" and nr * nz * (nz + 1) * (nth // 2 + 1) > 12_000_000:
        raise ValueError("The pressure preconditioner alone exceeds the C++ arena for this grid")
    return params


def build_ns_command(args, root, node):
    command = [node, str(root / "dns" / "run-cell3d.mjs")]
    for key, value in ns_parameters(args).items():
        command.extend(["--" + key, str(value)])
    return command


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder, path.name)
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def source_revision():
    if os.environ.get("FARADAY_REVISION"):
        return os.environ["FARADAY_REVISION"]
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return None


def read_records(path, params):
    with path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    json.dumps(records, allow_nan=False)
    if len(records) != params["frames"] + 2:
        raise RuntimeError("Incomplete Faraday observation stream")
    start, *frames, end = records
    if start["kind"] != "initial" or end["kind"] != "complete" or start["time_s"] != 0:
        raise RuntimeError("Missing Faraday initial or final record")
    for key, expected in params.items():
        if start["parameters"][key] != expected:
            raise RuntimeError(f"Solver altered {key} from {expected!r}")
    if start["grid"] != [params["nr"], params["nth"], params["nz"]]:
        raise RuntimeError("Solver grid differs from request")
    t, step = 0.0, 0
    for index, row in enumerate(frames, 1):
        target = start["target_time_s"] * (index / len(frames))
        if (
            row["kind"] != "frame"
            or row["frame"] != index
            or row["step"] <= step
            or not t < row["time_s"]
            or abs(row["time_s"] - target) > math.ulp(target)
            or not 0 < row["dt_s"]
            or row["max_divergence_s_inv"] < 0
            or not 0 <= row["pressure_relative_residual"] < 1e-11
        ):
            raise RuntimeError(f"Inconsistent Faraday frame {index}")
        t, step = row["time_s"], row["step"]
    if (
        end["steps"] != step
        or end["time_s"] != t
        or end["frames"] != len(frames)
        or not 0 < end["min_dt_s"] <= end["max_dt_s"]
        or not end["wall_s"] > 0
        or not 0 <= end["worst_pressure_relative_residual"] < 1e-11
    ):
        raise RuntimeError("Final Faraday diagnostics disagree with the trajectory")
    gpu = params["engine"] == "cuda"
    if end["cuda_steps"] != (step if gpu else 0) or bool(start["device"]) != gpu:
        raise RuntimeError("Requested and completed CUDA momentum updates differ")
    if gpu and not end["cuda_kernel_ms"] >= 0:
        raise RuntimeError("Invalid CUDA timing")
    return start, frames, end


def save_fields(path, output, start, frames):
    import numpy as np

    r, a, z = start["grid"]
    snapshots = len(frames) + 1
    size = (
        (r + 1) + (z + 1) + 2 * snapshots * r * a + (r + 1) * a * z + 2 * r * a * z + 2 * r * a * (z + 1)
    )
    if path.stat().st_size != 8 * size:
        raise RuntimeError("Truncated or oversized Faraday field stream")
    raw = np.memmap(path, mode="r", dtype="<f8")
    for offset in range(0, size, 1_048_576):
        if not np.isfinite(raw[offset : offset + 1_048_576]).all():
            raise RuntimeError("Nonfinite Faraday field value")
    cursor = 0

    def take(*shape):
        nonlocal cursor
        cursor += math.prod(shape)
        return raw[cursor - math.prod(shape) : cursor].reshape(shape)

    radii, sigma = take(r + 1), take(z + 1)
    surface = take(snapshots, 2, r, a)
    for index, frame in enumerate(frames, 1):
        if float(np.abs(surface[index, 0]).max()) != frame["peak_surface_m"]:
            raise RuntimeError(f"Elevation data and peak disagree at frame {index}")
    np.savez_compressed(
        output,
        radius_faces_m=radii,
        sigma_faces=sigma,
        theta_faces_rad=np.arange(a + 1) * (2 * math.pi / a),
        time_s=np.array([0.0] + [f["time_s"] for f in frames]),
        eta_m=surface[:, 0],
        eta_rate_m_s=surface[:, 1],
        u_m_s=take(r + 1, a, z),
        v_m_s=take(r, a, z),
        w_m_s=take(r, a, z + 1),
        omega_m_s=take(r, a, z + 1),
        pressure_pa=take(r, a, z),
    )
    if cursor != size:
        raise RuntimeError("Faraday field layout mismatch")
    with output.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_solver(command, cancel):
    with subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8"
    ) as proc:
        try:
            while True:
                try:
                    text, _ = proc.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        raise RuntimeError("Faraday execution cancelled after companion failure")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f"Faraday solver exited {proc.returncode}\n{text[-12000:]}")
    return text


def run_faraday_ns_cloud(args, cancel: threading.Event | None = None):
    params = ns_parameters(args)
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js 22 or newer is required")
    version = subprocess.check_output([node, "--version"], text=True).strip()
    if int(version.lstrip("v").split(".")[0]) < 22:
        raise RuntimeError(f"Node.js 22 or newer is required, found {version}")
    out = args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path = out.with_name(out.stem + "_faraday_ns.json")
    fields = out.with_name(out.stem + "_faraday_fields.npz")
    command = build_ns_command(args, ROOT, node)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".faraday-") as folder:
        records = Path(folder, "trajectory.jsonl")
        started = time.perf_counter()
        transcript = run_solver(command + ["--records", str(records)], cancel)
        elapsed = time.perf_counter() - started
        initial, frames, end = read_records(records, params)
        temp_fields = Path(folder, fields.name)
        digest = save_fields(records.with_suffix(".jsonl.f64"), temp_fields, initial, frames)
        temp_fields.replace(fields)
    engine, source = ENGINES[params["engine"]]
    last = frames[-1]
    device = initial["device"]
    report = {
        "schema_version": "faraday.navier_stokes.cloud_run.v2",
        "status": "PASS",
        "model": "nonlinear-incompressible-free-surface-navier-stokes",
        "source": source,
        "revision": source_revision(),
        "solver_engine": engine,
        "solver_execution_device": f"{device} + host CPU" if device else "host CPU",
        "execution": {
            "momentum_advection": device or "host CPU",
            "viscosity": "host CPU",
            "surface_pressure_and_projection": "host CPU",
            "cpu_threads": params["threads"],
            "cuda_momentum_steps": end["cuda_steps"],
            "cuda_momentum_kernel_ms": end["cuda_kernel_ms"],
        },
        "node_version": version,
        "command": command,
        "wall_seconds_including_node_startup": elapsed,
        "configuration": {
            "engine": params["engine"],
            "threads": params["threads"],
            "periods": params["periods"],
            "frames": params["frames"],
            "mode_m": params["m"],
            "radial_index_n": params["radialIndex"],
            "relative_initial_amplitude": params["rel"],
            "drive_frequency_hz": initial["drive_frequency_hz"],
            "requested_frequency_hz": params["freq"],
            "peak_acceleration_m_s2": params["accel"],
            "radius_m": params["R"],
            "depth_m": params["h"],
            "density_kg_m3": params["rho"],
            "kinematic_viscosity_m2_s": params["nu"],
            "surface_tension_n_m": params["gamma"],
            "gravity_m_s2": params["g"],
            "grid": initial["grid"],
            "contact_line": params["contact"],
            "radial_stretch": params["rStretch"],
            "depth_stretch": params["zStretch"],
        },
        "metrics": {
            "grid": initial["grid"],
            "step_count": end["steps"],
            "frame_count": end["frames"],
            "initial_total_energy_j": initial["energy_j"]["total"],
            "final_total_energy_j": last["energy_j"]["total"],
            "final_max_divergence": last["max_divergence_s_inv"],
            "final_physics_time_s": end["time_s"],
            "final_wall_time_s": end["wall_s"],
            "final_wall_to_physics_ratio": end["wall_s"] / end["time_s"],
            "min_dt_s": end["min_dt_s"],
            "max_dt_s": end["max_dt_s"],
            "max_pressure_relative_residual": end["worst_pressure_relative_residual"],
            "pressure_iterations": end["total_pressure_iterations"],
        },
        "initial": initial,
        "frames": frames,
        "fields": {"file": fields.name, "sha256": digest, "precision": "binary64"},
        "transcript": transcript,
        "report_path": str(report_path),
    }
    save_json(report_path, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evolve a pinned Faraday cell and save the trajectory.")
    add_ns_options(parser)
    result = run_faraday_ns_cloud(parser.parse_args())
    print(
        json.dumps(
            {"report": result["report_path"], "fields": result["fields"], "metrics": result["metrics"]},
            indent=2,
        )
    )
