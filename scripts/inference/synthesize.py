import argparse
from pathlib import Path

from PIL import Image

from pixelspace.generator.raster import SHAPE, synthesize
from pixelspace.storage import atomic_file, load_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample RGB pixels in raster order.")
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/raster.npz"))
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/sample.png"))
    args = parser.parse_args()
    counts = load_weights(args.weights, "raster", SHAPE)
    image = synthesize(counts, args.width, args.height, args.seed)
    with atomic_file(args.output) as stream:
        Image.fromarray(image).save(stream, format="PNG")
    print(f"Wrote {args.output}")
