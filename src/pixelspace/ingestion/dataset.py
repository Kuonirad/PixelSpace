"""Build a reproducible image inventory and verify its contents at training time."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixelspace.storage import atomic_file

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def local_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative dataset path: {name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside dataset root: {name}")
    return path


def decode(path, *, mask=False, expected_digest=None):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"File changed since ingestion: {path}")
    with Image.open(io.BytesIO(payload)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Expected a single frame: {path}")
        if mask:
            if image.mode not in {"1", "L"}:
                raise ValueError(f"Expected a grayscale mask: {path}")
            values = np.asarray(image.convert("L"))
            if np.any((values != 0) & (values != 255)):
                raise ValueError(f"Expected mask values 0 and 255: {path}")
        else:
            values = np.asarray(image.convert("RGB"))
    return values, digest


def ingest(root, output):
    count = 0
    with atomic_file(output) as stream:
        for group in ("clean", "labeled"):
            folder = root / group
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                    continue
                name = path.relative_to(root).as_posix()
                image, digest = decode(local_path(root, name))
                record = {"version": 1, "group": group, "image": name, "sha256": digest}
                if group == "labeled":
                    mask_name = "masks/" + path.relative_to(folder).as_posix() + ".png"
                    mask, mask_digest = decode(local_path(root, mask_name), mask=True)
                    if mask.shape != image.shape[:2]:
                        raise ValueError(f"Image and mask dimensions differ: {name}")
                    record.update(mask=mask_name, mask_sha256=mask_digest)
                stream.write((json.dumps(record, sort_keys=True) + "\n").encode())
                count += 1
        if count == 0:
            raise ValueError(f"No images found under {root}/clean or {root}/labeled")
    return count


def samples(root, manifest, group):
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["version"] != 1 or record["group"] not in {"clean", "labeled"}:
                raise ValueError("Unsupported manifest record")
            if record["group"] != group:
                continue
            image, _ = decode(local_path(root, record["image"]), expected_digest=record["sha256"])
            mask = None
            if group == "labeled":
                mask, _ = decode(local_path(root, record["mask"]), mask=True,
                                 expected_digest=record["mask_sha256"])
                if mask.shape != image.shape[:2]:
                    raise ValueError(f"Image and mask dimensions differ: {record['image']}")
            yield image, mask
