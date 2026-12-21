import json
import os
import subprocess
import tempfile
from pathlib import Path

from google.cloud import storage


def main():
    revision = Path("REVISION").read_text(encoding="ascii").strip()
    if revision != os.environ["FARADAY_REVISION"]:
        raise RuntimeError("The image revision differs from the requested Faraday revision.")
    destination = os.environ["FARADAY_RESULTS"]
    bucket_name, prefix = destination.removeprefix("gs://").split("/", 1)
    bucket = storage.Client(project=os.environ["GOOGLE_CLOUD_PROJECT"]).bucket(bucket_name)
    with tempfile.TemporaryDirectory(prefix="faraday-") as directory:
        root = Path(directory)
        report = root / "hybrid_real_gpu_report.json"
        subprocess.run(
            ["bash", "scripts/colab_run_real_hybrid_gpu.sh", "--run-l4-image"],
            env={**os.environ, "OUTPUT": str(report)},
            check=True,
        )
        if not report.is_file() or report.stat().st_size == 0:
            raise RuntimeError("The hybrid runner did not write its result.")
        outputs = []
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise RuntimeError(f"Unexpected symlink in the output directory: {path}")
            if path.is_file():
                name = path.relative_to(root).as_posix()
                obj = bucket.blob(f"{prefix}/{name}")
                obj.upload_from_filename(str(path), if_generation_match=0, checksum="crc32c")
                outputs.append(
                    {"path": name, "bytes": path.stat().st_size, "generation": obj.generation}
                )
        manifest = {"revision": revision, "image": os.environ["FARADAY_IMAGE"], "files": outputs}
        bucket.blob(f"{prefix}/_SUCCESS.json").upload_from_string(
            json.dumps(manifest, indent=2), content_type="application/json", if_generation_match=0
        )
        print(f"Saved {len(outputs)} outputs to {destination}/")


if __name__ == "__main__":
    main()
