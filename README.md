# PixelSpace

PixelSpace trains two small models directly on RGB pixels. The generator samples one color at a time in row-major order. The auditor estimates the probability of a labeled artifact at every pixel and returns a grayscale heatmap plus an image-level reward. Both models run on a CPU and train from local images.

This repository is a runnable starting point for pixel-space experiments. The reference generator has a 64-color palette and two pixels of immediate context. The artifact model learns two local image features from binary masks. The quickstart demonstrates the data flow with three labeled defects. Assess quality on held-out images before using either model for decisions.

## Hardware and software

| Workload | Hardware and storage |
| --- | --- |
| Quickstart and tests | A CPU with a supported Python/NumPy wheel. A practical starting budget is 1 CPU core, 2 GB RAM and 1 GB of free disk for the environment and demo. No GPU or CUDA installation is required. |
| Corpus training | The training loop keeps one decoded image and its working arrays in RAM. Size memory for the largest image, including its mask and feature arrays. Reserve disk for the source corpus, derived data, environments and checkpoints. |
| Sampling | One draw per output pixel. Doubling both dimensions quadruples the number of sequential draws. Start with 64 × 64 for interactive runs. |

Hardware budgets are planning estimates. The reference generator's count table occupies about 2.1 MiB independent of corpus size. The optional Runpod generator trainer uses CuPy with a CUDA 12.9-compatible NVIDIA driver. Its working memory scales with the largest input image.

## Installation

Use Python 3.10 or newer with compatible NumPy and Pillow wheels, Git, and Git LFS. CI targets Python 3.10 and 3.12 on Linux. The commands below use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
git lfs version
git clone https://github.com/Kuonirad/PixelSpace.git
cd PixelSpace
git lfs install --local
git lfs pull
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

If Git lacks the `lfs` subcommand, install [Git LFS](https://git-lfs.com/) and repeat the setup. No pretrained weights or corpus downloads are needed for the quickstart.

## Quickstart

Run from the repository root. The first command creates a fresh toy dataset. On subsequent runs, reuse it and start with ingestion. The training commands write new checkpoints atomically at their output paths.

```sh
python scripts/data/make_demo.py --root data/raw/demo
python scripts/data/ingest.py --root data/raw/demo
python scripts/training/train_generator.py --root data/raw/demo
python scripts/training/train_reward.py --root data/raw/demo
python scripts/inference/synthesize.py --width 64 --height 64 --seed 7
python scripts/inference/audit.py outputs/sample.png
```

Open `outputs/sample.png` for the generated image and `outputs/artifact-map.png` for the audit. Brighter pixels indicate higher estimated artifact probability. The audit prints JSON containing both paths and a scalar `reward = 1 − mean(pixel artifact probability)`. A high reward means the image contains fewer pixel patterns associated with the training labels. Rare severe defects can have little effect on the average, so inspect the heatmap as well.

## Repository layout

```text
.github/workflows/ci.yml                 Install, run tests and check Git storage
.gitattributes                          Git LFS filters for weight formats
.gitignore                              Local data, checkpoints and run outputs
pyproject.toml                          Python package metadata and dependencies
data/
  raw/                                  Source images and annotation masks
  manifests/                            Generated JSONL inventories
  processed/                            Derived datasets for future pipelines
src/pixelspace/
  ingestion/dataset.py                  Manifest generation and verified loading
  generator/raster.py                   Autoregressive RGB token model
  rewards/artifact_detection/residual.py Pixel-level classifier and image reward
  training/                             Streaming fit loops and shared CLI options
  storage.py                            Versioned NumPy weights and atomic writes
scripts/
  data/                                 Demo creation and dataset ingestion
  training/                             Generator and reward training entry points
  inference/                            Synthesis and auditing entry points
  ci/                                   Check committed Git blob sizes
checkpoints/                            Local weights
weights/releases/                       Curated weights in LFS and release notes in Git
outputs/                                Images and maps created by inference
tests/                                  End-to-end and dataset integrity checks
```

## Bring your own dataset

Organize source data by split before ingestion. Keep images from the same original, subject or capture sequence in the same split. Place verified clean images in `clean/` for the generator. For reward training, place annotated images in `labeled/` and mirror each relative path in `masks/`, appending `.png` to the full image filename.

```text
data/raw/train/
  clean/scene01/frame.jpg
  labeled/scene02/frame.jpg
  masks/scene02/frame.jpg.png
```

Input images may be single-frame JPEG, PNG or WebP. Color images are decoded to 8-bit RGB. Images and masks must use the same stored orientation and dimensions. Supply single-channel grayscale PNG masks with values 0 for clean and 255 for artifact. Include pixels of both classes across the reward training set. Keep unannotated pixels out of labeled training images, since every mask pixel contributes to the fit.

```sh
python scripts/data/ingest.py --root data/raw/train --output data/manifests/train.jsonl
python scripts/training/train_generator.py --root data/raw/train --manifest data/manifests/train.jsonl
python scripts/training/train_reward.py --root data/raw/train --manifest data/manifests/train.jsonl
```

Ingestion writes one JSON object per image in deterministic path order. Each record contains a schema version, group, image path relative to the input root and SHA-256 digest. Labeled records also contain the mask path and digest. Training verifies the files against the manifest. Re-ingest after an intentional data change. Keep the manifest digest and source dataset version with the run. The same `--root` can be relocated with its relative layout intact.

## Training and evaluation

- **Generator.** Each RGB channel is quantized into four bins. Training counts transitions from the left and upper color tokens, with a separate token for image boundaries. Sampling smooths each conditional distribution with the training palette. Pass `--seed` to repeat a sample with the same environment and weights.
- **Artifact reward.** Training estimates the fraction of labeled artifact pixels in bins of local color residual and neighbor variation. Unseen bins use the training artifact rate. Texture, compression and acquisition differences can change these estimates. Use representative masks for the artifact types you care about.
- **Evaluation.** Train on the training split only. On a separate validation split, compare heatmaps against masks using pixel precision and recall at a recorded threshold. Report per-artifact results and false positives on clean images. For synthesis, use fixed dimensions and seeds and compare palette and texture statistics with held-out clean images.
- **Extending the scaffold.** Keep dataset loading in `ingestion/`, generator sampling in `generator/` and new artifact detectors in `rewards/artifact_detection/`. Give incompatible checkpoints a new kind or format version. The current reward can score generated samples independently of the generator fit.

All training commands accept `--output`. Inference commands accept `--weights` and `--output`; see each script's `--help` for defaults.

## Automated GPU training

The Runpod integration fits the generator on an NVIDIA GPU after a code push. GitHub Actions opens a tracking issue for each run and reports the checkpoint path and checksum on completion. Configure a queue endpoint, dataset volume, and GitHub Actions settings to enable it. [Deployment and recovery guide](integrations/runpod/README.md)

## Large files and releases

Keep raw data, shards, experimental checkpoints and run outputs in the ignored directories. Publish only selected weights under `weights/releases/<version>/`. The allowlist covers `.npz`, `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.bin`, `.onnx` and `.gguf`. Git LFS matches paths and extensions, so these formats use LFS at every size, including **over 100 MB**. Markdown model cards and checksums stay in ordinary Git.

To stage a release after reviewing its training data and evaluation results:

```sh
mkdir -p weights/releases/v0.1
cp checkpoints/raster.npz weights/releases/v0.1/
git add weights/releases/v0.1/raster.npz
git check-attr filter -- weights/releases/v0.1/raster.npz
git lfs ls-files
```

Expect `filter: lfs` and a matching entry in the LFS listing. For a new weight format, add its LFS pattern and release-directory ignore exception before staging. CI checks LFS pointer integrity and rejects ordinary Git blobs above 100,000,000 bytes in the checked-out commit. Check the remote's LFS quota and per-object limit when planning a release.

## Release record template

Complete this table alongside each release. Store data access terms separately for each corpus.

| Field | Value to supply |
| --- | --- |
| Model and version | Name, kind, file format version, weight SHA-256 |
| Reproduction | Training commit, Python and dependency versions, commands, seeds |
| Data | Source, access terms, manifest SHA-256, split strategy and artifact definitions |
| Results | Validation set, thresholds, metrics, failure examples and sample seeds |
| Hardware | CPU or accelerator model, peak RAM or VRAM, resolution, elapsed time |
| Intended use | Supported image domains, limitations and maintainer contact |
| Licensing | Applicable code, dataset and weight licenses chosen by their owners |

## Contributing

Run the test suite from the repository root before submitting a pull request. Include the command and dataset or synthetic fixture that reproduces a change. Keep raw training data and local checkpoints out of the diff. The initial scaffold includes no license grant. Maintainers should record their chosen license before distributing releases.
