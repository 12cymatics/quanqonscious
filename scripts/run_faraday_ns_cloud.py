#!/usr/bin/env python3
"""Run the repository's full Faraday 3-D Navier–Stokes solver in the cloud job.

The NS implementation is the existing dns/run-cell3d.mjs + C++ WebAssembly
engine. It runs on the cloud host CPU using Node worker_threads; the parent
hard-GPU job separately runs its CUDA/CUDA-Q Vedic workload on the NVIDIA GPU.
The report identifies these execution backends separately and never labels
the CPU solver as CUDA.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def build_ns_command(args: Any, root: Path, node: str) -> list[str]:
    """Build the command for the committed Faraday solver, without shell parsing."""
    command = [
        node,
        str(root / "dns" / "run-cell3d.mjs"),
        "--engine", str(args.ns_engine),
        "--threads", str(args.ns_threads),
        "--periods", str(args.ns_periods),
        "--frames", str(args.ns_frames),
        "--m", str(args.ns_mode),
        "--rel", str(args.ns_relative_amplitude),
        "--freq", str(args.ns_frequency),
        "--accel", str(args.ns_acceleration),
        "--R", str(args.ns_radius_m),
        "--h", str(args.ns_depth_m),
        "--rho", str(args.ns_density),
        "--nu", str(args.ns_kinematic_viscosity),
        "--gamma", str(args.ns_surface_tension),
        "--g", str(args.ns_gravity),
        "--nr", str(args.ns_radial_cells),
        "--nth", str(args.ns_azimuthal_cells),
        "--nz", str(args.ns_depth_cells),
        "--rStretch", str(args.ns_radial_stretch),
        "--zStretch", str(args.ns_depth_stretch),
        "--contact", "pinned",
    ]
    return command


def parse_ns_summary(output: str) -> dict[str, Any]:
    """Extract independently reported physical and wall-clock metrics from CLI output."""
    result: dict[str, Any] = {}
    patterns = {
        "grid": r"(?m)^grid\s+(.+)$",
        "engine": r"(?m)^engine\s+(.+)$",
        "mode": r"(?m)^mode\s+(.+)$",
        "drive": r"(?m)^drive\s+(.+)$",
        "step_count": r"(?m)^done\s+(\d+)\s+steps?",
        "step_range": r"(?m)^step range\s+(.+)$",
        "wall_clock": r"(?m)^wall clock\s+(.+)$",
        "per_step": r"(?m)^per step\s+(.+)$",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            raw = match.group(1).strip()
            result[key] = int(raw) if key == "step_count" else raw

    clock_rows = re.findall(
        r"(?m)^   energy\s+total\s+([^\s]+)\s+J.*?max \|div u\|\s*=\s*([^\s]+)",
        output,
    )
    if clock_rows:
        result["final_total_energy_j"] = clock_rows[-1][0]
        result["final_max_divergence"] = clock_rows[-1][1]

    time_rows = re.findall(
        r"(?m)^   clocks\s+physics\s+([^\s]+)\s+s\s+wall\s+([^\s]+)\s+s\s+([^\s]+)x slower than real time",
        output,
    )
    if time_rows:
        result["final_physics_time_s"] = time_rows[-1][0]
        result["final_wall_time_s"] = time_rows[-1][1]
        result["final_wall_to_physics_ratio"] = time_rows[-1][2]

    if "step_count" not in result:
        raise RuntimeError("Faraday NS runner exited without its final step-count record.")
    if "final_physics_time_s" not in result:
        raise RuntimeError("Faraday NS runner exited without its final physical/wall-clock record.")
    if "final_max_divergence" not in result:
        raise RuntimeError("Faraday NS runner exited without its final divergence diagnostic.")
    return result


def run_faraday_ns_cloud(args: Any) -> dict[str, Any]:
    """Run the real Faraday NS solver and return a report section for the GPU run."""
    root = Path(__file__).resolve().parents[1]
    solver_file = root / "dns" / "run-cell3d.mjs"
    wasm_file = root / "dns" / "faraday_cell3d.wasm"
    if not solver_file.is_file() or not wasm_file.is_file():
        raise FileNotFoundError(
            "The Faraday NS source/compiled C++ solver is missing. "
            "Run this cloud entrypoint from a complete quanqonscious checkout."
        )

    node = shutil.which("node")
    if not node:
        raise RuntimeError(
            "Node.js is required to execute the committed Faraday NS solver. "
            "Install Node.js 18 or newer in the cloud runtime."
        )
    version = subprocess.run(
        [node, "--version"], text=True, capture_output=True, check=True
    ).stdout.strip()
    major_match = re.match(r"v?(\d+)", version)
    if not major_match or int(major_match.group(1)) < 18:
        raise RuntimeError(f"Node.js 18+ is required for the Faraday solver; found {version!r}.")

    command = build_ns_command(args, root, node)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
        env=os.environ.copy(),
    )
    wall_seconds = time.perf_counter() - started
    transcript = (completed.stdout or "") + (("\n" + completed.stderr) if completed.stderr else "")
    if completed.returncode != 0:
        raise RuntimeError(
            "The Faraday NS solver failed in the cloud job "
            f"(exit {completed.returncode}). Last output:\n{transcript[-12000:]}"
        )

    metrics = parse_ns_summary(transcript)
    report: dict[str, Any] = {
        "schema_version": "faraday.navier_stokes.cloud_run.v1",
        "status": "PASS",
        "model": "nonlinear-incompressible-free-surface-navier-stokes",
        "source": "dns/faraday_cell3d.cpp via dns/faraday-cell3d-wasm.js",
        "reference_implementation": "dns/faraday-cell3d.js",
        "solver_engine": "C++ compiled to WebAssembly (Float64)",
        "solver_execution_device": "cloud host CPU",
        "parallel_execution": f"Node.js worker_threads ({args.ns_threads} requested thread(s))",
        "concurrent_with_gpu": "CUDA/CUDA-Q tensor schedules in the parent cloud workflow",
        "gpu_execution_note": (
            "This is the actual Faraday NS solver running inside the same cloud GPU job. "
            "The existing CUDA/CUDA-Q workload uses the NVIDIA GPU; the Faraday C++/WASM "
            "solver uses the host CPU worker pool. No CPU solver result is mislabeled as CUDA."
        ),
        "node_version": version,
        "command": command,
        "wall_seconds_including_node_startup": wall_seconds,
        "configuration": {
            "engine": args.ns_engine,
            "threads": args.ns_threads,
            "periods": args.ns_periods,
            "frames": args.ns_frames,
            "mode_m": args.ns_mode,
            "relative_initial_amplitude": args.ns_relative_amplitude,
            "drive_frequency_hz": args.ns_frequency,
            "peak_acceleration_m_s2": args.ns_acceleration,
            "radius_m": args.ns_radius_m,
            "depth_m": args.ns_depth_m,
            "density_kg_m3": args.ns_density,
            "kinematic_viscosity_m2_s": args.ns_kinematic_viscosity,
            "surface_tension_n_m": args.ns_surface_tension,
            "gravity_m_s2": args.ns_gravity,
            "grid": [args.ns_radial_cells, args.ns_azimuthal_cells, args.ns_depth_cells],
            "contact_line": "pinned",
            "radial_stretch": args.ns_radial_stretch,
            "depth_stretch": args.ns_depth_stretch,
        },
        "metrics": metrics,
        "transcript": transcript,
    }
    out = Path(args.output).expanduser().resolve()
    report_path = out.with_name(out.stem + "_faraday_ns.json")
    report["report_path"] = str(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
