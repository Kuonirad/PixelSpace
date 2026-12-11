"""Authenticated Runpod queue handler. The endpoint accepts a PixelSpace commit SHA."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

REPO = "https://github.com/Kuonirad/PixelSpace.git"
VOLUME = Path("/runpod-volume")


def train(event):
    sha = event["input"]["sha"]
    job = event["id"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected a full Git commit SHA")
    if not isinstance(job, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job):
        raise ValueError("Invalid job ID")
    ref = event["input"]["ref"]
    if not isinstance(ref, str) or not ref.startswith("refs/heads/"):
        raise ValueError("Expected a branch ref")
    subprocess.run(["git", "check-ref-format", ref], check=True)
    branch = ref.removeprefix("refs/heads/")
    manifest = VOLUME / "data/manifests/train.jsonl"
    if not manifest.is_file():
        raise ValueError("Mount the training volume and provision data/manifests/train.jsonl")
    relative = Path("checkpoints") / sha / job / "raster.npz"
    with tempfile.TemporaryDirectory() as scratch:
        checkout = Path(scratch) / "repo"
        subprocess.run(["git", "clone", "--quiet", "--single-branch", f"--branch={branch}",
                        "--no-checkout", "--filter=blob:none", REPO, checkout], check=True)
        subprocess.run(["git", "merge-base", "--is-ancestor", sha, f"refs/remotes/origin/{branch}"],
                       cwd=checkout, check=True)
        subprocess.run(["git", "checkout", "--quiet", "--detach", sha], cwd=checkout, check=True)
        subprocess.run([sys.executable, "scripts/training/train_generator.py", "--device", "cuda",
                        "--root", str(VOLUME / "data/raw/train"), "--manifest", str(manifest),
                        "--output", str(VOLUME / relative)], cwd=checkout, check=True,
                       env={**os.environ, "PYTHONPATH": str(checkout / "src")})
    digest = hashlib.sha256((VOLUME / relative).read_bytes()).hexdigest()
    return {"sha": sha, "checkpoint": relative.as_posix(), "sha256": digest}


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": train})
