import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from pixelspace.ingestion.dataset import ingest
from pixelspace.storage import load_weights
from pixelspace.generator import raster
from pixelspace.training.fit import fit_generator

REPO = Path(__file__).resolve().parents[1]


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.raw = self.work / "data" / "raw"
        self.run_script("data/make_demo", "--root", self.raw)
        self.manifest = self.work / "data" / "manifests" / "train.jsonl"

    def run_script(self, script, *args):
        return subprocess.check_output(
            [sys.executable, REPO / "scripts" / (script + ".py"), *args],
            cwd=self.work, text=True,
        )

    def test_train_sample_and_audit(self):
        self.run_script("data/ingest")
        self.run_script("training/train_generator")
        self.run_script("training/train_reward")
        self.run_script("inference/synthesize", "--width", "17", "--height", "11")
        sample = self.work / "outputs/sample.png"
        with Image.open(sample) as image:
            self.assertEqual((image.size, image.mode), ((17, 11), "RGB"))
        first = sample.read_bytes()
        self.run_script("inference/synthesize", "--width", "17", "--height", "11")
        self.assertEqual(first, sample.read_bytes())
        output = json.loads(self.run_script("inference/audit", self.raw / "labeled/tile.png"))
        with Image.open(self.work / output["heatmap"]) as image:
            self.assertEqual(image.size, (32, 32))
            heatmap = np.asarray(image)
        self.assertGreater(heatmap[4, 3], heatmap[1, 1])
        self.assertAlmostEqual(output["reward"], 1 - heatmap.mean() / 255, delta=0.5 / 255)
        with self.assertRaises(ValueError):
            load_weights(self.work / "checkpoints/artifact.npz", "raster", raster.SHAPE)

    def test_failed_ingestion_preserves_manifest(self):
        self.assertEqual(ingest(self.raw, self.manifest), 2)
        before = self.manifest.read_bytes()
        Image.new("L", (32, 32), 1).save(self.raw / "masks/tile.png.png")
        with self.assertRaisesRegex(ValueError, "mask values"):
            ingest(self.raw, self.manifest)
        self.assertEqual(before, self.manifest.read_bytes())

    def test_training_checks_content_hash(self):
        ingest(self.raw, self.manifest)
        Image.new("RGB", (1, 1)).save(self.raw / "clean/tile.png")
        output = self.work / "raster.npz"
        with self.assertRaisesRegex(ValueError, "changed since ingestion"):
            fit_generator(self.raw, self.manifest, output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
