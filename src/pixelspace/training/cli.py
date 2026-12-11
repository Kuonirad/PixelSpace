import argparse
from pathlib import Path


def training_args(description, filename):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints") / filename)
    return parser.parse_args()
