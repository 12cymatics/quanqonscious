import argparse
import io
import json
import os
import re
import secrets
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("dns", "faraday/kernel.js", "scripts", "vedic_book.py")
sys.path.insert(0, str(ROOT / "scripts"))
from run_faraday_ns_cloud import OPTIONS, add_ns_options, ns_parameters

CONTROLS = ("STEPS", "SHOTS", "SEED", *(param[2] for param in OPTIONS))


def validate_settings():
    parser = argparse.ArgumentParser()
    add_ns_options(parser)
    ns_parameters(parser.parse_args([]))
    for name in ("STEPS", "SHOTS", "SEED"):
        if name in os.environ:
            value = int(os.environ[name])
            if value <= 0 or (name == "SEED" and value >= 2**32):
                parser.error(f"Invalid {name}={value}")


def arguments():
    parser = argparse.ArgumentParser(description="Preview or submit a single Faraday L4 GPU job.")
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument(
        "--region", required=True, help="Region for Batch, Cloud Build and Artifact Registry"
    )
    parser.add_argument("--repository", required=True, help="Existing regional Docker repository name")
    parser.add_argument("--service-account", required=True, help="Batch service account email")
    parser.add_argument("--results", required=True, help="Existing gs://bucket or gs://bucket/prefix")
    parser.add_argument("--timeout", type=int, default=3600, help="Task time limit in seconds")
    parser.add_argument("--digest", help="Reuse a previously built image at sha256:... for this commit")
    parser.add_argument(
        "--submit", action="store_true", help="Build if needed and submit a billable job"
    )
    args = parser.parse_args()
    for name, pattern in (
        ("project", r"[a-z][a-z0-9-]{4,28}[a-z0-9]"),
        ("region", r"[a-z]+-[a-z0-9-]+[0-9]"),
        ("repository", r"[a-z](?:[a-z0-9-]*[a-z0-9])?"),
        ("service_account", r"[a-z0-9-]+@[a-z0-9.-]+\.gserviceaccount\.com"),
        ("results", r"gs://[a-z0-9][a-z0-9_.-]+[a-z0-9](?:/[a-zA-Z0-9_.-]+)*/?"),
    ):
        if not re.fullmatch(pattern, getattr(args, name)):
            parser.error("Invalid --" + name.replace("_", "-"))
    if any(part in (".", "..") for part in args.results.split("/")):
        parser.error("The Cloud Storage prefix cannot contain relative path components.")
    if args.digest is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", args.digest):
        parser.error("--digest requires a complete sha256 image digest.")
    if not 1 <= args.timeout <= 14 * 86400:
        parser.error("--timeout must be between 1 second and 14 days.")
    return args


def job_config(args, image, revision, job):
    env = {key: os.environ[key] for key in CONTROLS if key in os.environ}
    env.setdefault("NS_ENGINE", "cuda")
    env.update(
        GOOGLE_CLOUD_PROJECT=args.project,
        FARADAY_REVISION=revision,
        FARADAY_IMAGE=image,
        FARADAY_RESULTS=f"{args.results.rstrip('/')}/{job}",
    )
    task = {
        "runnables": [{"container": {"imageUri": image}}],
        "environment": {"variables": env},
        "computeResource": {"cpuMilli": 4000, "memoryMib": 14000},
        "maxRunDuration": f"{args.timeout}s",
        "maxRetryCount": 0,
    }
    instance = {
        "installGpuDrivers": True,
        "policy": {
            "machineType": "g2-standard-4",
            "provisioningModel": "STANDARD",
            "bootDisk": {"image": "batch-cos", "type": "pd-balanced", "sizeGb": 100},
        },
    }
    return {
        "taskGroups": [{"taskCount": 1, "taskSpec": task}],
        "allocationPolicy": {
            "instances": [instance],
            "serviceAccount": {"email": args.service_account},
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def build_image(args, tag, revision):
    source = subprocess.check_output(["git", "archive", revision, "--", *SOURCES], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="faraday-build-") as directory:
        context = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            archive.extractall(context, filter="data")
        (context / "scripts/gcp/Dockerfile").rename(context / "Dockerfile")
        (context / "REVISION").write_text(revision + "\n", encoding="ascii")
        built = json.loads(
            subprocess.check_output(
                [
                    "gcloud",
                    "builds",
                    "submit",
                    directory,
                    "--project",
                    args.project,
                    "--region",
                    args.region,
                    "--tag",
                    tag,
                    "--timeout=3600s",
                    "--suppress-logs",
                    "--format=json",
                ]
            )
        )
    if built.get("status") != "SUCCESS":
        raise RuntimeError("Cloud Build did not succeed.")
    images = built["results"]["images"]
    if (
        len(images) != 1
        or images[0]["name"] != tag
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", images[0]["digest"])
    ):
        raise RuntimeError("Cloud Build did not return the expected tagged image and digest.")
    return images[0]["digest"]


def main():
    args = arguments()
    validate_settings()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    job = f"faraday-{revision[:12]}-{secrets.token_hex(6)}"
    path = f"{args.region}-docker.pkg.dev/{args.project}/{args.repository}/faraday-ns"
    tag = f"{path}:{job}"
    if not args.submit:
        image = f"{path}@{args.digest}" if args.digest else tag
        print(json.dumps(job_config(args, image, revision, job), indent=2))
        return

    if subprocess.check_output(["git", "diff", "--name-only", revision, "--", *SOURCES], cwd=ROOT):
        raise SystemExit(
            "Tracked solver or build changes differ from the commit selected for submission."
        )
    digest = args.digest or build_image(args, tag, revision)
    image = f"{path}@{digest}"
    print(f"Image {image}", flush=True)
    config = job_config(args, image, revision, job)
    with tempfile.TemporaryDirectory(prefix="faraday-job-") as directory:
        filename = Path(directory, "job.json")
        filename.write_text(json.dumps(config), encoding="utf-8")
        subprocess.run(
            [
                "gcloud",
                "batch",
                "jobs",
                "submit",
                job,
                "--project",
                args.project,
                "--location",
                args.region,
                "--config",
                str(filename),
            ],
            check=True,
        )
    print(f"gcloud batch jobs describe {job} --project {args.project} --location {args.region}")
    print(f"Results on success: {args.results.rstrip('/')}/{job}/")


if __name__ == "__main__":
    main()
