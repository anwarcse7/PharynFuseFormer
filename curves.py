"""Plot logged fold histories; axis labels distinguish development validation and training."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import read_csv


def plot(history, out):
    rows = read_csv(history)
    x = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    for metric, ax in zip(("loss", "accuracy"), axes):
        for split in ("train", "validation"):
            key = f"{split}_{metric}"
            if key in rows[0]:
                ax.plot(x, [float(r[key]) for r in rows], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.history, a.output)
