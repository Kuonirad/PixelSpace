# GPU training on push

Each qualifying branch push starts one asynchronous generator fit on a queue-based Runpod Serverless GPU endpoint. GitHub Actions creates a tracking issue, submits the pushed SHA and branch ref, then polls Runpod every 30 seconds. The Python webhook handler runs inside the endpoint. Runpod authenticates the incoming request before delivering it to the handler. GitHub receives updates through its Issues API, so this setup needs no public callback server.

| Component | Responsibility |
| --- | --- |
| [.github/workflows/gpu-training.yml](../../.github/workflows/gpu-training.yml) | Triggers, permissions, secret injection, receipt retention and cancellation |
| [scripts/ci/runpod_training.py](../../scripts/ci/runpod_training.py) | Authenticated submission, status verification and issue comments |
| [webhook.py](webhook.py) and [Dockerfile](Dockerfile) | Runpod worker image, checkout verification and training process |
| [scripts/training/train_generator.py](../../scripts/training/train_generator.py) | CUDA training with the existing CPU-compatible checkpoint format |

## 1. Prepare a training volume

Create a Runpod network volume in a data center that supports the GPU you intend to use. Put the same dataset layout used by the CPU trainer on the volume. The paths below are relative to its root.

```text
data/raw/train/clean/<your images>
data/manifests/train.jsonl
checkpoints/                      # worker creates this as needed
```

Build the manifest with PixelSpace installed. For example, from a checkout with the volume mounted at `/mnt/training`, run the following command. For a small acceptance run, first use `python scripts/data/make_demo.py --root /mnt/training/data/raw/train` on a fresh volume.

```sh
python scripts/data/ingest.py --root /mnt/training/data/raw/train \
  --output /mnt/training/data/manifests/train.jsonl
```

The generator needs at least one image in `clean/`. Keep the matching manifest and source files together. The worker verifies their digests through the existing loader. Production data and weights stay on the volume.

## 2. Deploy the worker

Build and publish the supplied Linux amd64 container to a registry that your endpoint can pull from. Set `WORKER_IMAGE` to a tag in your own registry. Run the commands from the repository root.

```sh
export WORKER_IMAGE=ghcr.io/YOUR_ORGANIZATION/pixelspace-runpod:v1
docker buildx build --platform linux/amd64 --tag "$WORKER_IMAGE" --push integrations/runpod
```

Create a **queue-based Serverless GPU endpoint** using the published image, preferably by digest. Choose an NVIDIA GPU and driver compatible with CUDA 12.9. Attach the network volume. Runpod mounts it at `/runpod-volume`. Allow outbound HTTPS access to the public PixelSpace repository. For the first run, choose zero active workers and one maximum worker to bound idle cost and concurrent training. Copy the endpoint ID.

The image contains the worker, CuPy and the CUDA runtime dependencies. Each job fetches the training source from the pushed commit and runs the generator with `--device cuda`. The volume checkpoint is `checkpoints/<commit>/<runpod-job-id>/raster.npz`. Rebuild and redeploy the image after changes to the worker, its Dockerfile or its installed dependencies. The CuPy path accumulates counts on the GPU and writes the same NumPy checkpoint used by CPU inference.

[Runpod request and execution policy reference](https://docs.runpod.io/serverless/endpoints/send-requests) · [Network volumes](https://docs.runpod.io/serverless/storage/network-volumes)

## 3. Configure GitHub

Enable Actions and Issues in the repository. Under **Settings → Secrets and variables → Actions**, add the secret first and the variable last.

| GitHub setting | Value |
| --- | --- |
| Secret `RUNPOD_API_KEY` | Runpod API key with permission to submit, read and cancel jobs on the selected endpoint. Use the narrowest scope available. |
| Repository variable `RUNPOD_ENDPOINT_ID` | The queue endpoint ID from the Runpod console. Setting it enables the workflow. |
| Built-in `GITHUB_TOKEN` | Automatically issued per job. The workflow requests `contents: read` and `issues: write`. Check organization policy if issue creation returns HTTP 403. |

Both API clients use HTTPS bearer authentication. The Runpod payload contains the commit SHA and branch ref. The worker clones the public repository anonymously. Only the workflow needs the GitHub token and Runpod key. Provider diagnostics stay in Runpod logs.

The trigger covers branch pushes containing changes beyond Markdown and root license files. Tags, branch deletions and pull request events are excluded. Branch writers can change code that runs with access to the GPU volume. Restrict branch patterns and protect matching branches if only a subset of writers should be able to launch training. A commit that has ceased to be reachable from the pushed branch, for example after a force push, fails the worker's ancestry check.

## 4. Verify the first run

1. Open **Actions → Runpod GPU training → Run workflow** and select a branch containing the integration, or push a code change to such a branch. A manual dispatch starts a billable job once a worker runs.
2. Open the issue titled **GPU training · COMMIT · run ID**. It links to the workflow. Comments record observed queue and execution states. Short jobs can finish between polls.
3. A completion comment contains the verified commit-specific checkpoint path and its SHA-256 digest. Compare the digest against the file on your volume with `sha256sum`. The existing synthesis command accepts it via `--weights`. A failed, cancelled or timed-out Runpod job makes the Actions job fail.
4. For local offline verification, run `python -m unittest discover -s tests -v` after installing the repository as described in the root README. The protocol tests use simulated responses.

## Recovery and limits

| Event | Behavior |
| --- | --- |
| Workflow skipped | Set the endpoint variable and select a branch. If GitHub reports a billing or Actions policy block, resolve it in the owning account. |
| Ambiguous submission or missing receipt | Check the tracking issue, workflow log and Runpod request history. The dispatcher sends the billable POST once. Start a new manual dispatch only after reconciling the previous submission. |
| Monitoring interruption | **Re-run jobs** recovers the original job ID from the same workflow's seven-day receipt artifact. A missing receipt stops the rerun. The receipt holds identification data only. |
| Manual cancellation or monitoring deadline | Actions requests cancellation when the runner can still execute cleanup. A 45-minute execution timeout and 70-minute total job TTL bound the provider job if the runner disappears. Check the Runpod console when cancellation is unconfirmed. |
| Status lookup returns 404 | The job or result may have expired. Inspect provider history and the volume. Async Runpod results have a short retention window. The checkpoint persists independently. |
| Broken dataset, GPU driver or training exception | Use the job ID in the Actions log or issue to inspect worker logs. Verify the volume mount, input hashes, CUDA compatibility and image digest. |

The monitor waits up to 65 minutes including queue time. The workflow timeout is 75 minutes. Longer runs require increasing the monitor deadline, workflow timeout and Runpod execution policy together. Every accepted push has its own job and checkpoint. Removing the endpoint variable disables future submissions.
