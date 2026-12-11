"""Reject ordinary Git blobs above the project's 100 MB decimal limit."""

import os
import subprocess


def main():
    tree = subprocess.check_output(["git", "ls-tree", "-rlz", "HEAD"])
    failed = False
    for item in tree.split(b"\0"):
        if not item:
            continue
        metadata, path = item.split(b"\t", 1)
        _, kind, _, size = metadata.split()
        if kind == b"blob" and int(size) > 100_000_000:
            print(f"Oversized Git blob ({int(size):,} bytes): {os.fsdecode(path)}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
