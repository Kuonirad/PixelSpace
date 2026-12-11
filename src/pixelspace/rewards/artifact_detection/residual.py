"""Learn artifact likelihood from labeled pixel residuals and local variation."""

import numpy as np

SHAPE = (2, 16, 16)


def features(rgb):
    padded = np.pad(rgb.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode="edge")
    north, south = padded[:-2, 1:-1], padded[2:, 1:-1]
    west, east = padded[1:-1, :-2], padded[1:-1, 2:]
    residual = np.abs(rgb - (north + south + west + east) // 4).max(axis=-1)
    variation = np.maximum(np.abs(north - south), np.abs(west - east)).max(axis=-1)
    return residual // 16, variation // 16


def observe(counts, rgb, mask):
    residual, variation = features(rgb)
    np.add.at(counts, ((mask != 0).astype(np.intp), residual, variation), 1)


def audit(counts, rgb):
    clean, artifact = counts.astype(float)
    prior = artifact.sum() / (clean.sum() + artifact.sum())
    probability = (artifact + prior) / (clean + artifact + 1)
    heatmap = probability[features(rgb)]
    return heatmap, float(1 - heatmap.mean())
