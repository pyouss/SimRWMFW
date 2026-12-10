"""Regret plots."""

import os

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np


def plot_regret(regret, path, title=None):
    """Plot one regret curve against the number of rounds and save it to `path`."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.arange(1, len(regret) + 1), regret)
    ax.set(xlabel="Number of rounds T", ylabel="Regret", title=title or os.path.basename(path))
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def label_from_path(path):
    """`average_rwmfw-grid5_10-sorted_mnist-..._trials50.csv` -> `RWMFW grid5_10 (50 trials)`."""
    stem = os.path.basename(path).rsplit(".", 1)[0].removeprefix("average_")
    parts = stem.split("-")
    label = f"{parts[0].upper()} {parts[1]}" if len(parts) > 1 else stem
    if "_trials" in stem:
        trials = stem.rsplit("_trials", 1)[1]
        label += f" ({trials} trial{'' if trials == '1' else 's'})"
    return label


def compare_regrets(csv_paths, out_path, title="Regret comparison"):
    """Overlay the average-regret curves stored in `csv_paths` (one row each) in one figure."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for path in csv_paths:
        regret = np.loadtxt(path, delimiter=",", ndmin=2)[0]
        ax.plot(np.arange(1, len(regret) + 1), regret, label=label_from_path(path))
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set(xlabel="Number of rounds T", ylabel="Regret", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
