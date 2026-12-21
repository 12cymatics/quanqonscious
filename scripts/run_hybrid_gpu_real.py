#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent import futures
from typing import Any

import cudaq
import torch
from run_faraday_ns_cloud import (
    add_ns_options,
    ns_parameters,
    run_faraday_ns_cloud,
    save_json,
    source_revision,
)

SCHEMA_VERSION = "quanqonscious.real_gpu_hybrid.v2"
VERTEX_COUNT = 16
DIMENSION = 4
FULL_MASK = 0b1111
DEFAULT_STEPS = 256
DEFAULT_SEED = 290435

SUTRA_NAMES: tuple[str, ...] = (
    "S01_EkadhikenaPurvena",
    "S02_NikhilamNavatashcaramamDashatah",
    "S03_UrdhvaTiryagbhyam",
    "S04_ParavartyaYojayet",
    "S05_ShunyamSamyasamuccaye",
    "S06_Anurupyena",
    "S07_SankalanaVyavakalanabhyam",
    "S08_PurnaApurnaBhyam",
    "S09_ChalanaKalana",
    "S10_Yavadunam",
    "S11_Vyashtisamanstih",
    "S12_SesanyankenaCaramena",
    "S13_Sopantyadvayamantyam",
    "S14_EkanyunenaPurvena",
    "S15_Gunitasamuccayah",
    "S16_Gunakasamuccayah",
    "S17_AnurupyeSunyamanyat",
    "S18_SisyateSesasamjnah",
    "S19_Adyamadyenantyamantyena",
    "S20_Antyayordasakepi",
    "S21_Antyayoreva",
    "S22_YavadunamTavadunikrtya",
    "S23_Samuccayagunitah",
    "S24_Ekadhikena",
    "S25_Paravartya",
    "S26_SankalanaSamanantara",
    "S27_Puranapuranabhyam",
    "S28_Vargamula",
    "S29_GunitaSamuccaya",
)

SERIAL_IDS = frozenset({1, 3, 6, 10, 14, 15, 25})
PARALLEL_IDS = frozenset({2, 4, 8, 9, 11, 12, 13, 16, 17, 18, 19, 20, 21, 24, 27, 28})
CONCURRENT_IDS = frozenset({5, 7, 22, 23, 26, 29})

HARD_GPU_FAILURE = 97
RUNTIME_FAILURE = 98
ASSERTION_FAILURE = 99


def die(message: str, code: int = HARD_GPU_FAILURE) -> None:
    print(f"FATAL: {message}", file=sys.stderr)
    raise SystemExit(code)


def command_text(command: Sequence[str]) -> str:
    return " ".join(command)


def run_command(command: Sequence[str]) -> str:
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    payload = result.stdout.strip()
    if result.stderr.strip():
        payload = (payload + "\n" + result.stderr.strip()).strip()
    return payload


def require_real_gpu() -> torch.device:
    if not torch.cuda.is_available():
        die(
            "torch.cuda.is_available() is false. This runner forbids CPU-only execution. "
            "Use Colab Runtime -> Change runtime type -> GPU, a local CUDA machine, or a self-hosted GPU runner."
        )
    device_count = torch.cuda.device_count()
    if device_count < 1:
        die("PyTorch reports CUDA available but zero CUDA devices.")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    if props.total_memory <= 0:
        die("CUDA device has no reported memory; refusing ambiguous GPU execution.")
    torch.zeros(1, device=device).square().sum().item()
    return device


def configure_cudaq_gpu_target() -> str:
    if not cudaq.has_target("nvidia"):
        die("The CUDA-Q NVIDIA target is unavailable on this host.")
    cudaq.set_target("nvidia", option="fp64")
    target = cudaq.get_target()
    if not target.name.startswith("nvidia"):
        die(f"Expected NVIDIA target, got {target.name!r}")
    return target.name


@cudaq.kernel
def _phase_probe_kernel(theta: float):
    q = cudaq.qvector(4)
    h(q[0])
    h(q[1])
    h(q[2])
    h(q[3])
    rz(theta, q[0])
    rx(theta * 0.5, q[1])
    ry(theta * 0.25, q[2])
    cx(q[0], q[3])
    cx(q[1], q[2])
    mz(q)


def quantum_phase_gain(theta: float, shots: int) -> float:
    counts = cudaq.sample(_phase_probe_kernel, float(theta), shots_count=int(shots))
    raw = dict(counts.items())
    total = sum(raw.values())
    if total != shots or any(len(k) != 4 or set(k) - {"0", "1"} for k in raw):
        die("Invalid four-qubit sample or shot count.", RUNTIME_FAILURE)
    parity_sum = 0
    for bitstring, count in raw.items():
        parity = bitstring.count("1") & 1
        parity_sum += (-1 if parity else 1) * int(count)
    gain = parity_sum / total
    if not math.isfinite(gain):
        die("Non-finite CUDA-Q phase gain.", RUNTIME_FAILURE)
    return float(gain)


def vertices(device: torch.device) -> torch.Tensor:
    return torch.arange(VERTEX_COUNT, dtype=torch.long, device=device)


def hamming_weights(device: torch.device) -> torch.Tensor:
    vals = []
    for v in range(VERTEX_COUNT):
        vals.append(v.bit_count())
    return torch.tensor(vals, dtype=torch.float64, device=device)


def neighbour_table(device: torch.device) -> torch.Tensor:
    rows: list[list[int]] = []
    for v in range(VERTEX_COUNT):
        rows.append([v ^ (1 << bit) for bit in range(DIMENSION)])
    return torch.tensor(rows, dtype=torch.long, device=device)


def complement_table(device: torch.device) -> torch.Tensor:
    return torch.tensor([v ^ FULL_MASK for v in range(VERTEX_COUNT)], dtype=torch.long, device=device)


def initial_state(device: torch.device, seed: int) -> torch.Tensor:
    hw = hamming_weights(device)
    idx = torch.arange(1, VERTEX_COUNT + 1, dtype=torch.float64, device=device)
    seed_term = float((seed % 997) + 1) / 997.0
    psi = torch.cos(idx * seed_term) + torch.sin((hw + 1.0) * seed_term * math.pi)
    psi = psi / torch.linalg.vector_norm(psi)
    return psi.contiguous()


def energy(psi: torch.Tensor) -> torch.Tensor:
    return torch.sum(psi * psi)


def checksum_tensor(psi: torch.Tensor) -> str:
    cpu = psi.detach().double().cpu().numpy().tobytes()
    return hashlib.sha256(cpu).hexdigest()


def normalized(tensor, label):
    norm = torch.linalg.vector_norm(tensor, dim=-1, keepdim=True)
    if not bool((torch.isfinite(norm) & (norm > 0)).all().item()):
        die(f"Invalid GPU norm at {label}", RUNTIME_FAILURE)
    return tensor / norm


class Schedule:
    def __init__(self, gains, neighbours, complements, hw):
        device = hw.device
        self.neighbours = neighbours
        self.complements = complements
        self.groups = tuple(tuple(sorted(group)) for group in (SERIAL_IDS, PARALLEL_IDS, CONCURRENT_IDS))
        ids = [sid for group in self.groups for sid in group]
        if sorted(ids) != list(range(1, 30)):
            die("Each scheduling ID must occur exactly once", ASSERTION_FAILURE)
        self.order = torch.tensor([ids.index(n) for n in range(1, 30)], device=device)
        self.lookup = [torch.tensor([sid - 1 for sid in group], device=device) for group in self.groups]
        self.rolls = (
            torch.arange(VERTEX_COUNT, device=device)[None, :] - self.lookup[2][:, None] - 1
        ) % VERTEX_COUNT
        self.gains = torch.tensor(
            [[gains[(t + sid) % len(gains)] for sid in range(1, 30)] for t in range(len(gains))],
            dtype=hw.dtype,
            device=device,
        )[:, :, None]
        sid = torch.arange(1, 30, device=device, dtype=hw.dtype)[None, :, None]
        self.phase = torch.cos((sid + hw) * 0.03125 + self.gains * 0.125)
        weights = torch.tensor(
            [1.0 + (sid % 7) / 29.0 for sid in range(1, 30)], dtype=hw.dtype, device=device
        )
        self.weights = (weights / weights.sum())[:, None]

    def propose(self, psi, step, group, sid=None):
        rows = self.lookup[group] if sid is None else sid - 1
        t = step % self.gains.shape[0]
        phase = self.phase[t, rows]
        comp = psi[self.complements]
        if group == 2:
            shifted = psi[self.rolls] if sid is None else torch.roll(psi, sid % VERTEX_COUNT)
            out = psi + 0.0078125 * (comp - psi) * phase + 0.00390625 * shifted
        else:
            nsum = psi[self.neighbours].sum(dim=1)
            if group == 0:
                out = psi + 0.00625 * phase * nsum - 0.003125 * comp
            else:
                out = psi + 0.0046875 * torch.tanh(nsum - comp) + 0.0015625 * self.gains[t, rows] * phase
        return normalized(out, (step, group, sid))

    def run(self, name, psi, steps, ns_future):
        trace = []
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for step in range(steps):
            if ns_future and ns_future.done():
                ns_future.result()
            if name == "serial":
                for sid in range(1, 30):
                    group = 0 if sid in SERIAL_IDS else 1 if sid in PARALLEL_IDS else 2
                    psi = self.propose(psi, step, group, sid)
            elif name == "concurrent":
                for group in range(3):
                    psi = normalized(self.propose(psi, step, group).mean(dim=0), (name, step, group))
            elif name == "parallel":
                proposals = torch.cat([self.propose(psi, step, group) for group in range(3)])[self.order]
                psi = normalized((proposals * self.weights).sum(dim=0), (name, step))
            else:
                raise ValueError(name)
            if step in {0, steps // 2, steps - 1}:
                trace.append(
                    {"step": step, "energy": float(energy(psi).item()), "checksum": checksum_tensor(psi)}
                )
        torch.cuda.synchronize()
        trace.append({"wall_time_ns": time.perf_counter_ns() - start})
        return psi, trace


def build_quantum_gain_table(shots: int, count: int) -> list[float]:
    values = []
    for i in range(count):
        theta = (i + 1) * math.pi / (count + 1)
        values.append(quantum_phase_gain(theta, shots))
    return values


def environment_payload(device: torch.device, cudaq_target: str) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_name": torch.cuda.get_device_name(device),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_total_memory": props.total_memory,
        "cudaq_version": getattr(cudaq, "__version__", "unknown"),
        "cudaq_target": cudaq_target,
        "nvidia_smi": run_command(["nvidia-smi"])
        if shutil_which("nvidia-smi")
        else "nvidia-smi not found",
    }


def shutil_which(name: str) -> bool:
    from shutil import which

    return which(name) is not None


def assert_gpu_tensor(label: str, value: torch.Tensor) -> None:
    if not value.is_cuda:
        die(f"{label} is not a CUDA tensor. CPU fallback detected and rejected.", ASSERTION_FAILURE)
    if value.dtype != torch.float64:
        die(
            f"{label} dtype is {value.dtype}, expected torch.float64 for deterministic GPU field math.",
            ASSERTION_FAILURE,
        )


def run_all(args: argparse.Namespace) -> dict[str, Any]:
    device = require_real_gpu()
    cudaq_target = configure_cudaq_gpu_target()
    torch.set_default_dtype(torch.float64)
    cudaq.set_random_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    neigh = neighbour_table(device)
    comp = complement_table(device)
    hw = hamming_weights(device)
    psi0 = initial_state(device, args.seed)
    assert_gpu_tensor("psi0", psi0)

    gains = build_quantum_gain_table(args.shots, args.quantum_gain_count)
    if len(gains) != args.quantum_gain_count:
        die("Quantum gain table length mismatch.", ASSERTION_FAILURE)

    schedule = Schedule(gains, neigh, comp, hw)
    cancel = threading.Event()
    with futures.ThreadPoolExecutor(max_workers=1) as executor:
        ns_future = None if args.skip_ns else executor.submit(run_faraday_ns_cloud, args, cancel)
        try:
            serial, serial_trace = schedule.run("serial", psi0.clone(), args.steps, ns_future)
            concurrent, concurrent_trace = schedule.run(
                "concurrent", psi0.clone(), args.steps, ns_future
            )
            parallel, parallel_trace = schedule.run("parallel", psi0.clone(), args.steps, ns_future)
            for label, tensor in (
                ("serial", serial),
                ("concurrent", concurrent),
                ("parallel", parallel),
            ):
                assert_gpu_tensor(label, tensor)
                e = float(energy(tensor).detach().cpu().item())
                if not math.isfinite(e):
                    die(f"{label} non-finite energy.", RUNTIME_FAILURE)
                if abs(e - 1.0) > args.energy_tolerance:
                    die(
                        f"{label} energy invariant failed: {e} outside tolerance {args.energy_tolerance}.",
                        ASSERTION_FAILURE,
                    )
            faraday_ns = ns_future.result() if ns_future else None
        finally:
            cancel.set()

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "HYBRID_REAL_GPU_ONLY_WITH_FARADAY_NS" if faraday_ns else "HYBRID_REAL_GPU_ONLY",
        "revision": source_revision(),
        "execution_plan": ("CUDA/CUDA-Q tensor schedules alongside " + faraday_ns["solver_engine"])
        if faraday_ns
        else "CUDA/CUDA-Q GPU schedules only",
        "coupled_to_fluid_state": False,
        "faraday_ns": faraday_ns,
        "sutra_count": len(SUTRA_NAMES),
        "sutra_names": list(SUTRA_NAMES),
        "execution_classes": {
            "serial_ids": sorted(SERIAL_IDS),
            "parallel_ids": sorted(PARALLEL_IDS),
            "concurrent_ids": sorted(CONCURRENT_IDS),
        },
        "steps": args.steps,
        "seed": args.seed,
        "shots": args.shots,
        "quantum_gain_count": args.quantum_gain_count,
        "quantum_gains": gains,
        "environment": environment_payload(device, cudaq_target),
        "initial": {
            "energy": float(energy(psi0).detach().cpu().item()),
            "checksum": checksum_tensor(psi0),
        },
        "serial": {
            "energy": float(energy(serial).detach().cpu().item()),
            "checksum": checksum_tensor(serial),
            "trace": serial_trace,
        },
        "concurrent": {
            "energy": float(energy(concurrent).detach().cpu().item()),
            "checksum": checksum_tensor(concurrent),
            "trace": concurrent_trace,
        },
        "parallel": {
            "energy": float(energy(parallel).detach().cpu().item()),
            "checksum": checksum_tensor(parallel),
            "trace": parallel_trace,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full 29-sutra HYBRID suite on real CUDA GPU only."
    )
    parser.add_argument("--steps", type=int, default=os.environ.get("STEPS", DEFAULT_STEPS))
    parser.add_argument("--seed", type=int, default=os.environ.get("SEED", DEFAULT_SEED))
    parser.add_argument("--shots", type=int, default=os.environ.get("SHOTS", "4096"))
    parser.add_argument("--quantum-gain-count", type=int, default=29)
    parser.add_argument("--energy-tolerance", type=float, default=1e-10)
    parser.add_argument("--skip-ns", action="store_true", help="run only the 29-sutra CUDA workload")
    add_ns_options(parser)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not 0 < args.seed < 2**32:
        parser.error("Seed must be a positive 32-bit integer")
    if not math.isfinite(args.energy_tolerance) or args.energy_tolerance <= 0:
        parser.error("Energy tolerance must be finite and positive")
    if args.steps <= 0:
        die("--steps must be positive.", ASSERTION_FAILURE)
    if args.shots <= 0:
        die("--shots must be positive.", ASSERTION_FAILURE)
    if args.quantum_gain_count != 29:
        die("--quantum-gain-count must remain 29 for the full sutra catalogue.", ASSERTION_FAILURE)
    if not args.skip_ns:
        ns_parameters(args)
    args.output = args.output.expanduser().resolve()
    payload = run_all(args)
    save_json(args.output, payload)
    print(
        json.dumps(
            {
                "status": "PASS_REAL_GPU_HYBRID_WITH_FARADAY_NS"
                if payload.get("faraday_ns")
                else "PASS_REAL_GPU_HYBRID",
                "output": str(args.output),
                "serial_checksum": payload["serial"]["checksum"],
                "concurrent_checksum": payload["concurrent"]["checksum"],
                "parallel_checksum": payload["parallel"]["checksum"],
                "cuda_device_name": payload["environment"]["cuda_device_name"],
                "cudaq_target": payload["environment"]["cudaq_target"],
                "faraday_ns_status": payload["faraday_ns"]["status"]
                if payload.get("faraday_ns")
                else "SKIPPED",
                "faraday_ns_steps": payload["faraday_ns"]["metrics"].get("step_count")
                if payload.get("faraday_ns")
                else None,
                "faraday_ns_report": payload["faraday_ns"].get("report_path")
                if payload.get("faraday_ns")
                else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
