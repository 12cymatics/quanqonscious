import atexit
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import tempfile
import time

from google.colab import output

ROOT = Path(__file__).resolve().parents[2]
NODE = "node-v26.15.1-linux-x64"
DIGEST = "382e7f8a496c242fcfa2063d23d7904cb5b0629a6cb059e26548f047511e41ae"


def build(revision):
    capability = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    major, dot, minor = capability.partition(".")
    if not (major.isdecimal() and dot and minor.isdecimal() and len(minor) == 1):
        raise RuntimeError(
            f"Cannot identify the assigned CUDA architecture from {capability!r}."
        )
    arch = f"sm_{major}{minor}"
    print(f"Preparing Node.js and CUDA for {arch}", flush=True)
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "faraday-ns"
    )
    cache.mkdir(parents=True, exist_ok=True)
    node = cache / NODE
    if not (node / "bin/node").is_file():
        with tempfile.TemporaryDirectory(dir=cache) as work:
            archive = Path(work) / "node.tar.xz"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    f"https://nodejs.org/dist/v26.15.1/{NODE}.tar.xz",
                    "-o",
                    archive,
                ],
                check=True,
            )
            with archive.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != DIGEST:
                    raise RuntimeError("Node.js archive digest mismatch")
            subprocess.run(["tar", "-xJf", archive, "-C", work], check=True)
            (Path(work) / NODE).rename(node)
    env = {
        **os.environ,
        "PATH": str(node / "bin") + os.pathsep + os.environ["PATH"],
        "NODE_INCLUDE_DIR": str(node / "include/node"),
        "CUDA_ARCH": arch,
        "FARADAY_REVISION": revision,
    }
    for step, script in [
        ("momentum transport", "dns/build-cuda-cell3d.sh"),
        ("tracer integration", "scripts/live/build-tracers.sh"),
        ("viscosity and pressure", "scripts/live/build-native.sh"),
    ]:
        print("Building", step, flush=True)
        subprocess.run(["bash", script], cwd=ROOT, env=env, check=True)
    return env


class Studio:
    def __init__(self, env):
        self.diagnostics = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                ["node", "scripts/live/session.cjs"],
                env=env,
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.diagnostics,
                start_new_session=True,
            )
        except BaseException:
            self.diagnostics.close()
            raise
        atexit.register(self.close)

    def close(self):
        if self.diagnostics.closed:
            return
        atexit.unregister(self.close)
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.diagnostics.close()

    def address(self):
        stream = self.proc.stdout
        buf = bytearray()
        deadline = time.monotonic() + 60
        while b"\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                raise TimeoutError("The Colab server did not start within 60 seconds.")
            part = os.read(stream.fileno(), 4096)
            if not part:
                raise RuntimeError("The Colab server stopped before opening the basin.")
            buf.extend(part)
        return json.loads(buf)

    def open(self):
        try:
            address = self.address()
        except Exception as error:
            fd = self.diagnostics.fileno()
            end = os.fstat(fd).st_size
            tail = os.pread(fd, 8192, max(0, end - 8192)).decode(errors="replace")
            raise RuntimeError(f"{error}\n{tail}".strip()) from error
        output.no_vertical_scroll()
        print(
            f"{address['device']} connected. Opening Stone Basin Studio below.",
            flush=True,
        )
        output.serve_kernel_port_as_iframe(
            address["port"],
            path=address["path"],
            width="100%",
            height="840",
            cache_in_notebook=False,
        )


def launch(env, previous):
    if previous is not None:
        previous.close()
    print("Loading the Faraday solver and CUDA modules…", flush=True)
    session = Studio(env)
    try:
        session.open()
    except BaseException:
        session.close()
        raise
    return session
