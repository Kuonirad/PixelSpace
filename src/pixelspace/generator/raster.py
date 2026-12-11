"""An autoregressive model of 64 RGB colors conditioned on the left and upper pixel."""

import numpy as np

COLORS = 64
EDGE = COLORS
SHAPE = (COLORS + 1, COLORS + 1, COLORS)


def observe(counts, rgb, xp=np):
    red, green, blue = (rgb // 64).transpose(2, 0, 1)
    pixels = red * 16 + green * 4 + blue
    left = xp.full_like(pixels, EDGE)
    upper = xp.full_like(pixels, EDGE)
    left[:, 1:] = pixels[:, :-1]
    upper[1:] = pixels[:-1]
    xp.add.at(counts, (left, upper, pixels), 1)


def synthesize(counts, width, height, seed):
    if min(width, height) < 1:
        raise ValueError("Image dimensions must be positive")
    rng = np.random.default_rng(seed)
    prior = counts.sum(axis=(0, 1), dtype=float) + 1 / COLORS
    prior /= prior.sum()
    # An unseen context samples from the corpus palette.
    cdf = (counts + prior).cumsum(axis=-1)
    cdf /= cdf[:, :, -1:].copy()
    # Padding holds the boundary token throughout sampling.
    pixels = np.full((height + 1, width + 1), EDGE, dtype=np.uint8)
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            distribution = cdf[pixels[y, x - 1], pixels[y - 1, x]]
            pixels[y, x] = np.searchsorted(distribution, rng.random(), side="right")
    tokens = pixels[1:, 1:]
    rgb = np.stack((tokens // 16, tokens // 4 % 4, tokens % 4), axis=-1)
    return rgb * 64 + 32
