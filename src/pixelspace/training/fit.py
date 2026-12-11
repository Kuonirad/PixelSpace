"""Stream a single pass over the training manifest for either baseline."""

import numpy as np

from pixelspace.generator import raster
from pixelspace.ingestion.dataset import samples
from pixelspace.rewards.artifact_detection import residual
from pixelspace.storage import save_weights


def fit_generator(root, manifest, output, *, device="cpu"):
    if device == "cuda":
        import cupy as xp
    elif device == "cpu":
        xp = np
    else:
        raise ValueError(f"Unknown device: {device}")
    counts = xp.zeros(raster.SHAPE, dtype=xp.uint64)
    for image, _ in samples(root, manifest, "clean"):
        raster.observe(counts, xp.asarray(image), xp)
    if not counts.any():
        raise ValueError("Generator training needs images in clean/")
    save_weights(output, "raster", counts if device == "cpu" else xp.asnumpy(counts))


def fit_reward(root, manifest, output):
    counts = np.zeros(residual.SHAPE, dtype=np.uint64)
    for image, mask in samples(root, manifest, "labeled"):
        residual.observe(counts, image, mask)
    if not counts.any(axis=(1, 2)).all():
        raise ValueError("Reward training needs both clean (0) and artifact (255) labeled pixels")
    save_weights(output, "artifact", counts)
