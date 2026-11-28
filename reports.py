"""Metrics use image-level probabilities and Pharyngitis as the positive class."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

from dataset import digest, read_csv


def summarize(rows):
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["probability"]) for r in rows])
    if set(y) != {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected both classes and finite probabilities in [0,1]")
    hard = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, hard, labels=[0, 1]).ravel().tolist()
    return dict(n=len(y), accuracy=float(accuracy_score(y, hard)),
                precision=float(precision_score(y, hard, zero_division=0)),
                recall=float(recall_score(y, hard)), specificity=tn/(tn+fp),
                f1=float(f1_score(y, hard, zero_division=0)), roc_auc=float(roc_auc_score(y, p)),
                average_precision=float(average_precision_score(y, p)),
                confusion_tn_fp_fn_tp=[tn, fp, fn, tp])


def contrast(a, b):
    # Paper-style Welch approximation across fold accuracies (already in percentage points).
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if min(len(a), len(b)) < 2:
        raise ValueError("Need at least two folds")
    delta = float(a.mean()-b.mean())
    va, vb = a.var(ddof=1), b.var(ddof=1)
    aa, bb = va/len(a), vb/len(b)
    # Test the spread of the raw values: the variance of identical floats can be a
    # tiny non-zero residue, which would otherwise produce an enormous t statistic.
    if np.ptp(a) == 0 and np.ptp(b) == 0:
        return dict(delta_pp=delta, ci95_pp=None, welch_p=None, cohen_d=None)
    se = np.sqrt(aa+bb)
    df = (aa+bb)**2/(aa**2/(len(a)-1)+bb**2/(len(b)-1))
    margin = float(stats.t.ppf(.975, df)*se)
    pooled = np.sqrt(((len(a)-1)*va+(len(b)-1)*vb)/(len(a)+len(b)-2))
    return dict(delta_pp=delta, ci95_pp=[delta-margin, delta+margin],
                welch_p=float(2*stats.t.sf(abs(delta/se), df)), cohen_d=float(delta/pooled))


def plot_report(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = [int(r["label"]) for r in rows]
    p = [float(r["probability"]) for r in rows]
    fpr, tpr, _ = roc_curve(y, p)
    metrics = summarize(rows)
    fig, (ax, cm) = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    ax.plot(fpr, tpr, label=f"AUROC {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=.7)
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    counts = np.asarray(metrics["confusion_tn_fp_fn_tp"]).reshape(2, 2)
    cm.imshow(counts, cmap="Blues", vmin=0)
    cm.set(xlabel="Predicted class", ylabel="True class", xticks=[0, 1], yticks=[0, 1])
    for (i, j), v in np.ndenumerate(counts):
        cm.text(j, i, str(v), ha="center", va="center",
                color="white" if v > counts.max()/2 else "black")
    fig.savefig(Path(folder)/"roc_confusion.png", dpi=140)
    plt.close(fig)


def validate_oof(folder, plan_path):
    folder = Path(folder)
    meta = json.loads((folder/"config.json").read_text())
    if meta["stage"] != "cv" or meta["plan_sha256"] != digest(plan_path.read_bytes()):
        raise ValueError("Run stage or frozen plan mismatch")
    rows = read_csv(folder/"predictions.csv")
    expected = {r["image_id"]: (r["fold"], r["label"]) for r in read_csv(plan_path) if r["split"] == "dev"}
    actual = {r["image_id"]: (r["fold"], r["label"]) for r in rows}
    if expected != actual or len(actual) != len(rows):
        raise ValueError("Missing, repeated or mismatched out-of-fold prediction")
    return {fold: 100*summarize([r for r in rows if r["fold"] == fold])["accuracy"]
            for fold in sorted({r["fold"] for r in rows})}


def compare(plan, dirs, output):
    names = ["pharyn", "swin_t", "convnext_tiny", "resnet50_mobile", "resnet50"]
    configs = [json.loads((p/"config.json").read_text()) for p in dirs]
    if [c["model"] for c in configs] != names or configs[0]["variant"] != "full":
        raise ValueError(f"Supply CV folders in order {names}")
    if len({(c["epochs"], c["seed"], c["size"]) for c in configs}) != 1:
        raise ValueError("Compared models must use equal epoch budgets, seeds and input sizes")
    folds = [validate_oof(p, plan) for p in dirs]
    comparisons = {name: contrast(list(folds[0].values()), list(scores.values()))
                   for name, scores in zip(names[1:], folds[1:])}
    # Four prespecified comparisons. Undefined tests stay unreported; family size stays four.
    valid = sorted((v["welch_p"], k) for k, v in comparisons.items() if v["welch_p"] is not None)
    adjusted = 0.
    for v in comparisons.values():
        v["holm_p"] = None
    for i, (p, k) in enumerate(valid):
        adjusted = max(adjusted, min(1., (len(comparisons)-i)*p))
        comparisons[k]["holm_p"] = adjusted
    with output.open("x") as f:
        json.dump({"fold_accuracy_percent": dict(zip(names, folds)), "welch_approximation": comparisons,
                   "imagenet_pretrained": {c["model"]: c["pretrained"] for c in configs},
                   "limitation": "Shared folds and overlapping training sets induce dependence. Treat Welch intervals and tests as descriptive approximations."}, f, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--runs", type=Path, nargs=5, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    compare(a.plan, a.runs, a.out)
