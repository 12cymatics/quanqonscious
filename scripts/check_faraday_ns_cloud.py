#!/usr/bin/env python3
"""Fast structural checks for the Faraday-to-cloud-runner integration."""
from pathlib import Path
from types import SimpleNamespace

from run_faraday_ns_cloud import build_ns_command, parse_ns_summary

ROOT = Path(__file__).resolve().parents[1]
ARGS = SimpleNamespace(
    ns_engine="cpp", ns_threads=8, ns_periods=1.25, ns_frames=6, ns_mode=4,
    ns_relative_amplitude=0.15, ns_frequency=180.0, ns_acceleration=9.8,
    ns_radius_m=0.012125, ns_depth_m=0.003, ns_density=998.2,
    ns_kinematic_viscosity=1.0e-6, ns_surface_tension=0.0727, ns_gravity=9.80665,
    ns_radial_cells=24, ns_azimuthal_cells=64, ns_depth_cells=12,
    ns_radial_stretch=2.2, ns_depth_stretch=2.2,
)

command = build_ns_command(ARGS, ROOT, "/usr/bin/node")
assert command[0] == "/usr/bin/node"
assert command[1] == str(ROOT / "dns" / "run-cell3d.mjs")
for expected in ("--engine", "cpp", "--threads", "8", "--periods", "1.25",
                 "--contact", "pinned", "--nr", "24", "--nth", "64", "--nz", "12"):
    assert expected in command, expected

sample = """\
grid            24 x 64 x 12  (graded r 2.2, sigma 2.2)
engine          dns/faraday_cell3d.wasm, the C++ transcription on 8 threads
mode            m = 4
drive           a = 9.8 m/s^2 at 180 Hz
step 250   t = 1.25e-2 / 1.25e-2 s   peak |eta| = 0.4512 mm (15.04% of h)
   energy  total 1.2345e-6 J  (k 1.0e-7 + h 4.0e-7 + c 7.0e-7)   max |div u| = 2.2e-11
   clocks  physics 0.012500 s   wall 2.500 s   200.0x slower than real time

done            250 steps, 6 frames shown
step range      1.0e-6 to 5.0e-5 s, from the evolving state
wall clock      2.500 s for 0.012500 s of physics = 200.0x slower than real time
per step        10.000 ms
"""
summary = parse_ns_summary(sample)
assert summary["step_count"] == 250
assert summary["final_physics_time_s"] == "0.012500"
assert summary["final_max_divergence"] == "2.2e-11"
assert summary["final_wall_to_physics_ratio"] == "200.0"
assert summary["final_total_energy_j"] == "1.2345e-6"
print("Faraday cloud runner wiring: command construction and solver diagnostics passed.")
