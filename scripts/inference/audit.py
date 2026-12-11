import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixelspace.ingestion.dataset import decode
from pixelspace.rewards.artifact_detection.residual import SHAPE, audit
from pixelspace.storage import atomic_file, load_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a pixel artifact map and print a JSON reward.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/artifact.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/artifact-map.png"))
    args = parser.parse_args()
    if args.output.resolve() in {args.image.resolve(), args.weights.resolve()}:
        parser.error("Choose a heatmap destination distinct from the input files")
    rgb, _ = decode(args.image)
    heatmap, reward = audit(load_weights(args.weights, "artifact", SHAPE), rgb)
    with atomic_file(args.output) as stream:
        Image.fromarray(np.rint(heatmap * 255).astype(np.uint8)).save(stream, format="PNG")
    print(json.dumps({"image": str(args.image), "heatmap": str(args.output), "reward": reward}))
