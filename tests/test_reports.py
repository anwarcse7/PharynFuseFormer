import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from curves import plot
from dataset import assign, audit, digest, inventory, review_pairs, write_csv
from reports import compare, contrast, plot_report, summarize, validate_oof
from test_data import fixture


class ReportingTests(unittest.TestCase):
    def test_comparison_uses_actual_heldout_fold_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = assign(audit(root, fixture(root, 32)), 3, 8, 42)
            plan = root/"plan.csv"
            write_csv(plan, rows)
            dirs = []
            for i, name in enumerate(["pharyn", "swin_t", "convnext_tiny", "resnet50_mobile", "resnet50"]):
                run = root/name
                run.mkdir()
                dirs.append(run)
                meta = dict(stage="cv", plan_sha256=digest(plan.read_bytes()), model=name,
                            variant="full", epochs=1, size=28, seed=42,
                            pretrained=name == "swin_t")
                (run/"config.json").write_text(json.dumps(meta))
                pred = []
                for j, r in enumerate(row for row in rows if row["split"] == "dev"):
                    label = int(r["label"])
                    prob = .9 if label else .1
                    pred.append(dict(image_id=r["image_id"], label=label, fold=r["fold"],
                                     probability=(1-prob if j % (i+2) == 0 else prob)))
                write_csv(run/"predictions.csv", pred)
            out = root/"comparison.json"
            compare(plan, dirs, out)
            report = json.loads(out.read_text())
            self.assertEqual(report["imagenet_pretrained"],
                             {"pharyn": False, "swin_t": True, "convnext_tiny": False,
                              "resnet50_mobile": False, "resnet50": False})
            comparisons = report["welch_approximation"]
            self.assertEqual(len(comparisons), 4)
            # A comparison with constant fold accuracy on both sides has no Welch test;
            # it must stay unreported rather than receive an adjusted p-value.
            defined = [x for x in comparisons.values() if x["welch_p"] is not None]
            undefined = [x for x in comparisons.values() if x["welch_p"] is None]
            self.assertTrue(defined and undefined)
            self.assertTrue(all(x["holm_p"] >= x["welch_p"] for x in defined))
            self.assertTrue(all(x["holm_p"] is None and x["ci95_pp"] is None for x in undefined))
            # Holm step-down with a family of four, including the undefined member.
            running = 0.
            for rank, x in enumerate(sorted(defined, key=lambda v: v["welch_p"])):
                running = max(running, min(1., (4 - rank) * x["welch_p"]))
                self.assertAlmostEqual(x["holm_p"], running)
            plot_report(pred, dirs[-1])
            pred.pop()
            write_csv(dirs[-1]/"predictions.csv", pred)
            with self.assertRaises(ValueError):
                validate_oof(dirs[-1], plan)

    def test_bad_probabilities(self):
        for p in [float("nan"), 2]:
            with self.assertRaises(ValueError):
                summarize([dict(label=0, probability=0), dict(label=1, probability=p)])
        self.assertIsNone(contrast([80, 80], [80, 80])["welch_p"])

    def test_constant_folds_with_rounding_residue_stay_undefined(self):
        # 100 * (1 / 7) repeated five times has a sample variance near 4e-30, not 0.
        constant = [100 * (1 / 7)] * 5
        self.assertNotEqual(np.var(constant, ddof=1), 0.)
        for other in (constant, [50.] * 5):
            with self.subTest(other=other[0]):
                result = contrast(constant, other)
                self.assertIsNone(result["welch_p"])
                self.assertIsNone(result["ci95_pp"])
                self.assertIsNone(result["cohen_d"])

    def test_candidate_inventory_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ("a", "b"):
                group = root/label
                group.mkdir()
                Image.new("RGB", (16, 16), "red" if label == "a" else "blue").save(group/"im.png")
            rows = inventory(root, "a", "b")
            self.assertEqual({r["kind"] for r in rows}, {"unreviewed"})
            self.assertEqual(len(list(review_pairs(root, rows))), 1)
            h = root/"hist.csv"
            write_csv(h, [dict(epoch=1, train_loss=.5, train_accuracy=.75)])
            plot(h, root/"chart.png")
            self.assertTrue((root/"chart.png").is_file())
