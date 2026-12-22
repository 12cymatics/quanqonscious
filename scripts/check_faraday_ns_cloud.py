#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from run_faraday_ns_cloud import (
    ROOT,
    add_ns_options,
    ns_parameters,
    run_faraday_ns_cloud,
)


def calculate(directory, engine, acceleration=18, threads=2):
    parser = argparse.ArgumentParser()
    add_ns_options(parser)
    args = parser.parse_args(
        [
            "--ns-engine",
            engine,
            "--ns-threads",
            str(threads),
            "--ns-periods",
            "0.08",
            "--ns-frames",
            "4",
            "--ns-mode",
            "2",
            "--ns-radial-index",
            "2",
            "--ns-relative-amplitude",
            "0.08",
            "--ns-frequency",
            "130",
            "--ns-acceleration",
            str(acceleration),
            "--ns-radius-m",
            "0.015",
            "--ns-depth-m",
            "0.004",
            "--ns-radial-cells",
            "8",
            "--ns-azimuthal-cells",
            "12",
            "--ns-depth-cells",
            "5",
            "--ns-radial-stretch",
            "1.5",
            "--ns-depth-stretch",
            "1.1",
            "--output",
            str(directory / f"{engine}-{threads}-{acceleration}.json"),
        ]
    )
    report = run_faraday_ns_cloud(args)
    assert report == json.loads(Path(report["report_path"]).read_text())
    command = report["command"]
    assert command[1] == str(ROOT / "dns" / "run-cell3d.mjs")
    assert dict(zip(command[2::2], command[3::2], strict=True)) == {
        "--" + k: str(v) for k, v in ns_parameters(args).items()
    }
    cfg = report["configuration"]
    assert cfg["grid"] == [8, 12, 5] and cfg["contact_line"] == "pinned"
    assert cfg["engine"] == engine and cfg["threads"] == threads
    assert cfg["mode_m"] == 2 and cfg["radial_index_n"] == 2
    assert math.isclose(cfg["drive_frequency_hz"], 130, rel_tol=1e-15)
    assert cfg["peak_acceleration_m_s2"] == acceleration
    start = report["initial"]
    assert math.isclose(start["wavenumber_m_inv"] * cfg["radius_m"], 8.417244140399864, rel_tol=1e-13)
    metrics = report["metrics"]
    assert metrics["frame_count"] == 4 and metrics["step_count"] >= 4
    assert metrics["pressure_iterations"] > 0
    assert 0 <= metrics["max_pressure_relative_residual"] < 1e-11
    assert metrics["final_total_energy_j"] == report["frames"][-1]["energy_j"]["total"]
    assert metrics["final_max_divergence"] == report["frames"][-1]["max_divergence_s_inv"]
    assert (
        metrics["final_wall_to_physics_ratio"]
        == metrics["final_wall_time_s"] / metrics["final_physics_time_s"]
    )
    assert report["execution"]["cuda_momentum_steps"] == (
        metrics["step_count"] if engine == "cuda" else 0
    )
    path = directory / report["fields"]["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["fields"]["sha256"]
    with np.load(path, allow_pickle=False) as fields:
        arrays = dict(fields)
    shapes = {
        "radius_faces_m": (9,),
        "sigma_faces": (6,),
        "theta_faces_rad": (13,),
        "time_s": (5,),
        "eta_m": (5, 8, 12),
        "eta_rate_m_s": (5, 8, 12),
        "u_m_s": (9, 12, 5),
        "v_m_s": (8, 12, 5),
        "w_m_s": (8, 12, 6),
        "omega_m_s": (8, 12, 6),
        "pressure_pa": (8, 12, 5),
    }
    assert {k: a.shape for k, a in arrays.items()} == shapes
    assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values())
    for key in ("radius_faces_m", "sigma_faces", "theta_faces_rad", "time_s"):
        assert np.all(np.diff(arrays[key]) > 0)
    np.testing.assert_allclose(
        arrays["time_s"] * start["mode_frequency_hz"], np.arange(5) * 0.02, atol=0, rtol=1e-15
    )
    assert arrays["time_s"][-1] == metrics["final_physics_time_s"]
    assert not np.array_equal(arrays["eta_m"][0], arrays["eta_m"][-1])
    for field in ("u_m_s", "v_m_s", "w_m_s", "omega_m_s", "pressure_pa", "eta_rate_m_s"):
        assert np.any(arrays[field])
    return arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", action="store_true", help="Require the compiled CUDA module and a physical GPU"
    )
    args = parser.parse_args()
    command = ["node", str(ROOT / "scripts" / "check_faraday_advection.mjs")]
    if args.cuda:
        command.append("--cuda")
    subprocess.run(command, check=True, cwd=ROOT)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        reference = calculate(root, "cpp")
        free = calculate(root, "cpp", acceleration=0)
        np.testing.assert_array_equal(free["eta_m"][0], reference["eta_m"][0])
        assert not np.array_equal(free["eta_m"][-1], reference["eta_m"][-1])
        for engine in ["js", "cuda"] if args.cuda else ["js"]:
            for threads in (1, 2):
                candidate = calculate(root, engine, threads=threads)
                for field, values in reference.items():
                    np.testing.assert_array_equal(
                        candidate[field], values, err_msg=f"{engine} {threads} {field}"
                    )
                print(f"{engine}, {threads} threads, all trajectory and final field arrays equal C++")


if __name__ == "__main__":
    main()
