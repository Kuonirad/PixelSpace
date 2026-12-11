"""Create an isolated toy corpus for checking the command-line workflow."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/demo"))
    args = parser.parse_args()
    # Reserve a fresh directory so a repeated demo cannot overwrite real images.
    args.root.mkdir(parents=True, exist_ok=False)
    for group in ("clean", "labeled", "masks"):
        (args.root / group).mkdir()
    clean = Image.new("RGB", (32, 32), "#22597a")
    ImageDraw.Draw(clean).rectangle((8, 8, 23, 23), fill="#6aaf86")
    clean.save(args.root / "clean" / "tile.png")
    labeled = clean.copy()
    mask = Image.new("L", clean.size)
    for point in [(3, 4), (12, 15), (25, 27)]:
        labeled.putpixel(point, (255, 0, 255))
        mask.putpixel(point, 255)
    labeled.save(args.root / "labeled" / "tile.png")
    mask.save(args.root / "masks" / "tile.png.png")
