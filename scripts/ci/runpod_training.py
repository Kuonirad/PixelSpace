"""Submit, monitor, and cancel a Runpod training job from GitHub Actions."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, HTTPRedirectHandler, Request


class APIError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(method, url, token, body=None):
    """Retry reads only. An ambiguous POST may already have created a billable job."""
    req = Request(url, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "Accept": "application/json", "User-Agent": "PixelSpace-training",
    }, data=json.dumps(body).encode() if body is not None else None)
    for attempt in range(4):
        try:
            with build_opener(NoRedirect()).open(req, timeout=20) as response:
                result = json.load(response)
                if not isinstance(result, dict):
                    raise APIError("Unexpected API response")
                return result
        except HTTPError as exc:
            message = f"HTTP {exc.code}"
            retry = exc.code in {408, 429, 500, 502, 503, 504}
        except (OSError, URLError, ValueError) as exc:
            message = type(exc).__name__
            retry = True
        if method != "GET" or not retry or attempt == 3:
            raise APIError(f"{method} request failed ({message})")
        time.sleep(2 ** attempt)


def checked(value, pattern, field):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {field}")
    return value


class Training:
    def __init__(self, receipt):
        self.receipt = receipt
        repo = checked(os.environ["GITHUB_REPOSITORY"], r"[\w.-]+/[\w.-]+", "repository")
        endpoint = checked(os.environ["RUNPOD_ENDPOINT_ID"], r"[A-Za-z0-9_-]+", "endpoint")
        self.ref = os.environ["GITHUB_REF"]
        if not self.ref.startswith("refs/heads/"):
            raise ValueError("Select a branch for training")
        self.sha = checked(os.environ["GITHUB_SHA"], r"[a-f0-9]{40}", "commit")
        self.run = checked(os.environ["GITHUB_RUN_ID"], r"[0-9]+", "workflow run")
        self.issues = f"https://api.github.com/repos/{repo}/issues"
        self.provider = f"https://api.runpod.ai/v2/{endpoint}"
        self.run_url = f"https://github.com/{repo}/actions/runs/{self.run}"
        self.github_key = os.environ["GITHUB_TOKEN"]
        self.runpod_key = os.environ["RUNPOD_API_KEY"]
        if not self.github_key or not self.runpod_key:
            raise ValueError("Set the Runpod API secret and enable the GitHub workflow token")

    def comment(self, issue, body):
        request("POST", f"{self.issues}/{issue}/comments", self.github_key, {"body": body})

    def submit(self):
        if os.environ.get("GITHUB_RUN_ATTEMPT", "1") != "1" or self.receipt.exists():
            raise ValueError("A repeated workflow attempt must resume from its receipt")
        issue = request("POST", self.issues, self.github_key, {
            "title": f"GPU training · {self.sha[:12]} · run {self.run}",
            "body": f"Submitting commit `{self.sha}` to Runpod. [Workflow run]({self.run_url})",
        })["number"]
        if type(issue) is not int or issue < 1:
            raise ValueError("Invalid tracking issue number")
        print(f"Tracking issue #{issue}", flush=True)
        try:
            response = request("POST", f"{self.provider}/run", self.runpod_key, {
                "input": {"sha": self.sha, "ref": self.ref},
                "policy": {"executionTimeout": 2_700_000, "ttl": 4_200_000},
            })
            job = checked(response.get("id"), r"[A-Za-z0-9_-]{1,128}", "Runpod job ID")
        except (APIError, ValueError) as exc:
            self.comment(issue, f"Submission unconfirmed ({exc}). Check the Runpod request history before starting a new run.")
            raise
        print(f"Runpod job {job}", flush=True)
        self.receipt.write_text(json.dumps({"run": self.run, "sha": self.sha, "provider": self.provider,
                                            "issue": issue, "job": job}), encoding="utf-8")

    def read_receipt(self):
        data = json.loads(self.receipt.read_text(encoding="utf-8"))
        if (data["run"], data["sha"], data["provider"]) != (self.run, self.sha, self.provider):
            raise ValueError("Receipt does not match this workflow, commit and endpoint")
        issue = data["issue"]
        if type(issue) is not int or issue < 1:
            raise ValueError("Invalid receipt issue")
        return issue, checked(data["job"], r"[A-Za-z0-9_-]{1,128}", "receipt job ID")

    def cancel(self, reason):
        issue, job = self.read_receipt()
        try:
            request("POST", f"{self.provider}/cancel/{job}", self.runpod_key, {})
        except APIError as exc:
            self.comment(issue, f"{reason}. Cancellation of `{job}` is unconfirmed ({exc}). Check Runpod.")
            raise
        self.comment(issue, f"{reason}. Sent a cancellation request for `{job}`.")

    def monitor(self):
        issue, job = self.read_receipt()
        previous = None
        deadline = time.monotonic() + 65 * 60
        while time.monotonic() < deadline:
            try:
                data = request("GET", f"{self.provider}/status/{job}", self.runpod_key)
                if data.get("id") != job:
                    raise APIError("Provider returned a different job ID")
                state = data.get("status")
                if state == "COMPLETED":
                    output = data.get("output")
                    path = f"checkpoints/{self.sha}/{job}/raster.npz"
                    if (not isinstance(output, dict) or output.get("sha") != self.sha
                            or output.get("checkpoint") != path):
                        raise ValueError("Completed job returned an invalid training result")
                    digest = checked(output.get("sha256"), r"[a-f0-9]{64}", "checkpoint SHA-256")
                    self.comment(issue, f"Completed `{job}`. Volume checkpoint: `{path}`\n\nSHA-256: `{digest}`")
                    return True
                if state in ("FAILED", "CANCELLED", "TIMED_OUT"):
                    self.comment(issue, f"Runpod reported **{state}** for `{job}`. See the provider logs for details.")
                    return False
                if state not in ("IN_QUEUE", "IN_PROGRESS"):
                    raise APIError("Unknown Runpod job state")
            except (APIError, ValueError) as exc:
                self.comment(issue, f"Could not verify the outcome of `{job}` ({exc}). Check Runpod or rerun monitoring.")
                raise
            if state != previous:
                self.comment(issue, f"Runpod job `{job}` is **{state}**.")
                previous = state
            time.sleep(30)
        self.cancel("Monitoring reached its 65-minute limit")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("submit", "monitor", "cancel"))
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    training = Training(args.receipt)
    if args.operation == "submit":
        training.submit()
    elif args.operation == "monitor":
        return 0 if training.monitor() else 1
    elif args.receipt.exists():
        training.cancel("GitHub Actions was cancelled")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (APIError, OSError, ValueError, KeyError) as error:
        sys.exit(f"Training integration: {error}")
