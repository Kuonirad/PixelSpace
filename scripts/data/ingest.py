import argparse
from pathlib import Path

from pixelspace.ingestion.dataset import ingest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a corpus and write a JSONL manifest.")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/train.jsonl"))
    args = parser.parse_args()
    print(f"Indexed {ingest(args.root, args.output)} images in {args.output}")
