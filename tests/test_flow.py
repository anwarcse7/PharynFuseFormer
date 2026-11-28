import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset import read_csv, write_csv
from images import ThroatImages
from test_data import fixture


class IntegrationTests(unittest.TestCase):
    def test_public_commands(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            originals = fixture(base, 16)
            write_csv(base/"input.csv", originals)
            plan = base/"plan.csv"
            def run(script, *args, success=True):
                result = subprocess.run([sys.executable, script, *map(str, args)], capture_output=True,
                                        text=True, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                if success:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
            run("dataset.py", "plan", "--root", base, "--manifest", base/"input.csv",
                "--out", plan, "--test-count", 4, "--folds", 2)
            common = ["--root", base, "--plan", plan, "--device", "cpu"]
            small = ["--size", 28, "--epochs", 1, "--batch-size", 2]
            cv, final = base/"cv", base/"final"
            run("experiment.py", "cv", *common, *small, "--out", cv)
            run("experiment.py", "refit", *common, *small, "--out", final, "--cv-run", cv)
            run("experiment.py", "test", *common, "--run", final)
            run("experiment.py", "test", *common, "--run", final, success=False)
            rows = read_csv(plan)
            test_ids = {r["image_id"] for r in rows if r["split"] == "test"}
            pred = read_csv(final/"heldout"/"predictions.csv")
            self.assertEqual({r["image_id"] for r in pred}, test_ids)
            self.assertTrue(test_ids.isdisjoint(r["image_id"] for r in read_csv(cv/"predictions.csv")))
            ds = ThroatImages(base, originals)
            self.assertTrue(torch.equal(ds[0][0], ds[0][0]))
            run("inspect_image.py", "--run", final, "--image", base/originals[0]["path"],
                "--out", base/"viz", "--explain")
            self.assertTrue((base/"viz"/"gradcam_overlay.png").exists())
            self.assertEqual(np.load(base/"viz"/"final_feature_maps.npy").shape[0], 256)
            self.assertIn("roc_auc", json.loads((final/"heldout"/"metrics.json").read_text()))
            run("curves.py", cv/"fold-0"/"history.csv", base/"curve.png")
            self.assertTrue((base/"curve.png").exists())
