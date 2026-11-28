import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import audit, assign, read_csv, write_csv, validate_plan
from reports import summarize, contrast


def fixture(base, n=16):
    rng = np.random.default_rng(17)
    rows = []
    for i in range(n):
        name = f"sample{i}.png"
        Image.fromarray(rng.integers(0, 256, (28, 28, 3), dtype=np.uint8)).save(base / name)
        rows.append(dict(path=name, label=str(i % 2), image_id=f"i{i}", source_id=f"s{i}",
                         patient_id=f"p{i//2}", kind="original"))
    return rows


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = fixture(self.root)

    def test_deterministic_groups_holdout_and_roundtrip(self):
        audited = audit(self.root, self.rows)
        a = assign(audited, 2, 4, 42)
        b = assign(list(reversed(audited)), 2, 4, 42)
        self.assertEqual(a, b)
        self.assertEqual(sum(r["split"] == "test" for r in a), 4)
        self.assertEqual(len({(r["patient_id"], r["fold"]) for r in a}), 8)
        file = self.root / "plan.csv"
        write_csv(file, a)
        self.assertEqual(read_csv(file), a)
        validate_plan(a, 2)

    def test_invalid_input(self):
        for field, value in [("path", "../outside.jpg"), ("label", "2"), ("kind", "augmented"),
                             ("source_id", ""), ("image_id", ""), ("patient_id", "")]:
            rows = [dict(r) for r in self.rows]
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit(self.root, rows)

    def test_duplicate_pixels_and_changed_file(self):
        Image.open(self.root / "sample0.png").save(self.root / "sample1.png")
        with self.assertRaisesRegex(ValueError, "uplicate"):
            audit(self.root, self.rows)

    def test_reencoded_change_breaks_frozen_hash(self):
        plan = audit(self.root, self.rows)
        Image.new("RGB", (28, 28), "orange").save(self.root/"sample0.png")
        with self.assertRaisesRegex(ValueError, "Changed image"):
            audit(self.root, plan)

    def test_incomplete_fold_and_missing_class(self):
        rows = assign(audit(self.root, self.rows), 2, 4, 42)
        only_neg = [r for r in rows if r["split"] != "test" or r["label"] == "0"]
        with self.assertRaisesRegex(ValueError, "both classes"):
            validate_plan(only_neg, 2)
        rows[0].pop("fold")
        with self.assertRaisesRegex(ValueError, "Invalid split/fold"):
            validate_plan(rows, 2)

    def test_corrupt_and_manifest_drift(self):
        plan = audit(self.root, self.rows)
        (self.root / "sample0.png").write_bytes(b"invalid")
        with self.assertRaises((OSError, ValueError)):
            audit(self.root, plan)

    def test_frozen_split_and_source_leakage(self):
        a = assign(audit(self.root, self.rows), 2, 4, 42)
        self.assertEqual(a, assign(a, 2, 4, 10))
        a[0]["source_id"] = next(r["source_id"] for r in a if r["fold"] != a[0]["fold"])
        with self.assertRaises(ValueError):
            validate_plan(a, 2)

    def test_no_patient_ids(self):
        for r in self.rows:
            r["patient_id"] = ""
        a = assign(audit(self.root, self.rows, True), 2, 4, 42)
        self.assertEqual(len(a), 16)
        self.assertEqual({r["fold"] for r in a}, {"0", "1", "-1"})

    def test_metrics(self):
        rows = [dict(label=y, probability=p) for y, p in [(0, .1), (0, .2), (1, .9), (1, .4)]]
        m = summarize(rows)
        self.assertEqual(m["confusion_tn_fp_fn_tp"], [2, 0, 1, 1])
        self.assertEqual(m["accuracy"], .75)
        self.assertEqual(m["roc_auc"], 1)
        self.assertEqual(contrast([80, 90, 80, 90, 80], [70, 80, 70, 80, 70])["delta_pp"], 10)
