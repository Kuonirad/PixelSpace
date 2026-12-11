import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from integrations.runpod import webhook
from scripts.ci import runpod_training as dispatch


class TransportTest(unittest.TestCase):
    @patch.object(dispatch, "build_opener")
    def test_ambiguous_post_is_never_retried(self, opener):
        opener.return_value.open.side_effect = HTTPError(
            "https://api.runpod.ai", 502, "sensitive diagnostic", {}, None)
        with self.assertRaisesRegex(dispatch.APIError, r"^POST request failed \(HTTP 502\)$"):
            dispatch.request("POST", "https://api.runpod.ai", "dummy-key", {"input": {}})
        self.assertEqual(opener.return_value.open.call_count, 1)

    @patch.object(dispatch.time, "sleep")
    @patch.object(dispatch, "build_opener")
    def test_transient_status_read_is_retried(self, opener, sleep):
        opener.return_value.open.side_effect = [TimeoutError(), io.BytesIO(b'{"id":"job-1"}')]
        result = dispatch.request("GET", "https://api.runpod.ai", "dummy-key")
        self.assertEqual(result["id"], "job-1")
        sleep.assert_called_once()


class TrainingProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        sha = "a" * 40
        env = {"GITHUB_RUN_ID": "41", "GITHUB_REPOSITORY": "Kuonirad/PixelSpace",
               "GITHUB_SHA": sha, "GITHUB_REF": "refs/heads/experiment",
               "GITHUB_RUN_ATTEMPT": "1", "RUNPOD_ENDPOINT_ID": "endpoint",
               "GITHUB_TOKEN": "gh-test", "RUNPOD_API_KEY": "rp-test"}
        environment = patch.dict(os.environ, env)
        environment.start()
        self.addCleanup(environment.stop)
        self.training = dispatch.Training(Path(tmp.name) / "receipt.json")
        self.comments = []
        self.states = []
        self.submissions = 0
        self.cancels = 0
        mock_api = patch.object(dispatch, "request", side_effect=self.api)
        mock_api.start()
        self.addCleanup(mock_api.stop)

    def api(self, method, url, token, body=None):
        if url.startswith(self.training.provider + "/"):
            self.assertEqual(token, "rp-test")
            if url.endswith("/run"):
                self.assertEqual(method, "POST")
                self.assertEqual(body["input"], {"ref": "refs/heads/experiment", "sha": self.training.sha})
                self.submissions += 1
                return {"id": "job-1"}
            if url.endswith("/cancel/job-1"):
                self.cancels += 1
                return {}
            self.assertEqual((method, url), ("GET", self.training.provider + "/status/job-1"))
            return {"id": "job-1", **self.states.pop(0)}
        self.assertEqual(token, "gh-test")
        if url == self.training.issues:
            return {"number": 9}
        self.assertEqual(url, self.training.issues + "/9/comments")
        self.comments.append(body["body"])
        return {"id": 1}

    @patch.object(dispatch.time, "sleep")
    def test_training_lifecycle(self, _sleep):
        train = self.training
        path = f"checkpoints/{train.sha}/job-1/raster.npz"
        self.states = [{"status": s} for s in ["IN_QUEUE", "IN_QUEUE", "IN_PROGRESS"]]
        self.states.append({"status": "COMPLETED", "output": {
            "sha": train.sha, "sha256": "b" * 64, "checkpoint": path}})
        train.submit()
        self.assertTrue(train.monitor())
        self.assertEqual(len(self.comments), 3)
        self.assertIn(path, self.comments[-1])
        self.assertNotIn("test", train.receipt.read_text())
        with self.assertRaises(ValueError):
            train.submit()
        self.assertEqual(self.submissions, 1)

    def test_terminal_failures_and_cancellation(self):
        self.training.submit()
        for state in ("FAILED", "CANCELLED", "TIMED_OUT"):
            self.states.append({"status": state, "error": "private provider diagnostic"})
            self.assertFalse(self.training.monitor())
            self.assertIn(state, self.comments[-1])
            self.assertNotIn("private", self.comments[-1])
        self.training.cancel("Runner stopped")
        self.assertEqual(self.cancels, 1)

    def test_unverified_result_is_reported(self):
        self.training.submit()
        self.states.append({"status": "COMPLETED", "output": {"sha": "wrong"}})
        with self.assertRaises(ValueError):
            self.training.monitor()
        self.assertIn("Could not verify", self.comments[-1])

    def test_ambiguous_submission_is_reported_once(self):
        with patch.object(dispatch, "request", side_effect=[
                {"number": 9}, dispatch.APIError("HTTP 502"), {}]) as api:
            with self.assertRaises(dispatch.APIError):
                self.training.submit()
        self.assertEqual(len(api.call_args_list), 3)
        self.assertIn("unconfirmed", api.call_args_list[-1].args[-1]["body"])
        self.assertFalse(self.training.receipt.exists())

    def test_rerun_and_receipt_scope(self):
        with patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "2"}), self.assertRaises(ValueError):
            self.training.submit()
        self.training.submit()
        receipt = json.loads(self.training.receipt.read_text())
        receipt["run"] = "42"
        self.training.receipt.write_text(json.dumps(receipt))
        with self.assertRaises(ValueError):
            self.training.read_receipt()


class WorkerTest(unittest.TestCase):
    def test_only_branch_commits_run_and_checkout_is_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "source"
            subprocess.run(["git", "init", "-q", "-b", "feature/pixels", repo], check=True)
            script = repo / "scripts/training/train_generator.py"
            script.parent.mkdir(parents=True)
            script.write_text(
                "import sys\nfrom pathlib import Path\n"
                "assert sys.argv[1:3] == ['--device', 'cuda']\n"
                "out = Path(sys.argv[sys.argv.index('--output') + 1])\n"
                "out.parent.mkdir(parents=True, exist_ok=True)\nout.write_bytes(b'original')\n"
            )

            def commit():
                subprocess.run(["git", "add", "."], cwd=repo, check=True)
                subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=t@example.org",
                                "commit", "-qm", "fixture"], cwd=repo, check=True)
                return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

            sha = commit()
            script.write_text("raise AssertionError('branch head ran instead of the requested commit')")
            commit()
            manifest = root / "data/manifests/train.jsonl"
            manifest.parent.mkdir(parents=True)
            manifest.touch()
            event = {"id": "job-1", "input": {"sha": sha, "ref": "refs/heads/feature/pixels"}}
            with patch.object(webhook, "VOLUME", root), patch.object(webhook, "REPO", str(repo)):
                result = webhook.train(event)
                self.assertEqual((root / result["checkpoint"]).read_bytes(), b"original")
                self.assertEqual(result["sha256"], hashlib.sha256(b"original").hexdigest())
                event["input"]["sha"] = "b" * 40
                with self.assertRaises(subprocess.CalledProcessError):
                    webhook.train(event)
                event["input"]["sha"] = "../main"
                with self.assertRaises(ValueError):
                    webhook.train(event)
