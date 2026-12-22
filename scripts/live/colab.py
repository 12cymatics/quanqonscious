import atexit
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import tempfile
import threading
import time

from google.colab import output
from IPython.display import JSON, Javascript, display

ROOT = Path(__file__).resolve().parents[2]
NODE = "node-v26.15.1-linux-x64"
DIGEST = "382e7f8a496c242fcfa2063d23d7904cb5b0629a6cb059e26548f047511e41ae"


def build(revision):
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
        "CUDA_ARCH": "native",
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


MOUNT = """
(async (host, name, source) => {
  const kernel = window.google?.colab?.kernel;
  if (!kernel?.accessAllowed) {
    host.textContent = "Run this cell again on a connected GPU runtime to open the basin.";
    return;
  }
  const frame = document.createElement("iframe");
  frame.title = "Cymatica · Stone Basin Studio";
  frame.setAttribute("sandbox", "allow-scripts allow-downloads");
  frame.allowFullscreen = true;
  frame.style.cssText = "display:block;width:100%;height:820px;border:0;background:#091014";
  let chain = Promise.resolve();
  window.addEventListener("message", event => {
    if (event.source !== frame.contentWindow || event.origin !== "null") return;
    const {id, request} = event.data || {};
    if (!Number.isSafeInteger(id) || id < 1 || !request ||
        typeof request.session !== "string" || typeof request.cmd !== "string") return;
    chain = chain.then(async () => {
      if (!frame.isConnected) return;
      let reply;
      try {
        const result = await kernel.invokeFunction(name, [request], {});
        reply = result?.data?.["application/json"];
        if (!reply) throw new Error("Colab lost the live session. Run the basin cell again.");
      } catch (e) {
        reply = {error: e.message || String(e)};
      }
      if (frame.isConnected) frame.contentWindow.postMessage({id, reply}, "*");
    });
  });
  const compressed = Uint8Array.from(atob(source), c => c.charCodeAt(0));
  const page = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  frame.srcdoc = await new Response(page).text();
  host.appendChild(frame);
})
"""


def studio_output(callback):
    html = (ROOT / "faraday-cell/index.html").read_text(encoding="utf-8")
    client = (ROOT / "scripts/live/client.js").read_text(encoding="utf-8")
    if html.count("</head>") != 1 or "</script" in client.lower():
        raise ValueError("The studio and its Colab client cannot be embedded together.")
    page = html.replace("</head>", f"<script>{client}\n</script></head>")
    source = base64.b64encode(gzip.compress(page.encode(), mtime=0)).decode("ascii")
    return Javascript(
        f"{MOUNT}(window.element, {json.dumps(callback)}, {json.dumps(source)});"
    )


class Studio:
    def __init__(self, env):
        self.name = "faraday.live." + secrets.token_hex(16)
        self.lock = threading.RLock()
        self.diagnostics = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            ["node", "scripts/live/session.cjs"],
            env=env,
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.diagnostics,
            start_new_session=True,
        )
        output.register_callback(self.name, self.exchange)
        atexit.register(self.close)

    def close(self):
        with self.lock:
            if self.diagnostics.closed:
                return
            atexit.unregister(self.close)
            output.unregister_callback(self.name)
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

    def receive(self):
        stream = self.proc.stdout
        buf = bytearray()
        deadline = time.monotonic() + 300
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                raise TimeoutError("The solver did not respond within five minutes.")
            part = os.read(stream.fileno(), 262144)
            if not part:
                raise EOFError("The solver process stopped.")
            buf.extend(part)
            if b"\n" in part:
                return json.loads(buf)

    def exchange(self, request):
        with self.lock:
            if self.diagnostics.closed:
                return JSON({"error": "Run the basin cell again to reconnect."})
            try:
                line = json.dumps(request, allow_nan=False, separators=(",", ":"))
                self.proc.stdin.write((line + "\n").encode())
                self.proc.stdin.flush()
                return JSON(self.receive())
            except Exception as error:
                fd = self.diagnostics.fileno()
                end = os.fstat(fd).st_size
                tail = os.pread(fd, 4096, max(0, end - 4096)).decode(errors="replace")
                self.close()
                return JSON({"error": f"{error}\n{tail}".strip()})


def launch(env, previous):
    if previous is not None:
        previous.close()
    session = Studio(env)
    try:
        output.no_vertical_scroll()
        display(studio_output(session.name))
    except BaseException:
        session.close()
        raise
    return session
