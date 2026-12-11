"""Publish completed files by replacing them on the same filesystem."""

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


@contextmanager
def atomic_file(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def save_weights(path, kind, table):
    with atomic_file(path) as stream:
        np.savez_compressed(stream, kind=kind, version=1, counts=table)


def load_weights(path, kind, shape):
    with np.load(path, allow_pickle=False) as archive:
        if archive["version"].item() != 1 or archive["kind"].item() != kind:
            raise ValueError(f"Expected {kind} v1 weights: {path}")
        table = archive["counts"]
    if table.shape != shape or table.dtype != np.uint64 or not table.any():
        raise ValueError(f"Invalid {kind} count table: {path}")
    return table
