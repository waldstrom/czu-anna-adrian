"""Render the study figures from published or locally rebuilt results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deer_studio.study_models import ROOT

INK, SUB, RULE, PAPER = "#143632", "#49605c", "#d7e0dd", "#f9fbf8"
GREEN = "#087363"
PALETTE = {"Foraging": "#128060", "Walking": "#326ba3", "Fast locomotion": "#bb4630",
           "Resting": "#8871b6", "Sleeping": "#3b8996", "Vigilance": "#cb8621"}
SHORT = {"motion_10s__acc_magnitude_iqr": "Acceleration magnitude IQR · 10 s",
         "ctx_30s__acc_magnitude_std": "Acceleration magnitude SD · 30 s",
         "motion_10s__acc_burst_p95": "Acceleration burst P95 · 10 s",
         "motion_10s__jerk_p95": "Jerk P95 · 10 s", "acc_x__max": "X-axis maximum · 1 s",
         "ctx_30s__acc_direction_dispersion": "Direction dispersion · 30 s"}
plt.rcParams.update({"text.color": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.edgecolor": RULE, "figure.facecolor": PAPER, "axes.facecolor": PAPER})


def text(fig, x, y, label, size=12, color=INK, weight="normal", **kw):
    fig.text(x, y, label, size=size, color=color, weight=weight, va="center", **kw)


def overview(model, windows, models_dir=ROOT):
    fig = plt.figure(figsize=(14, 8.6))
    text(fig, .045, .944, "Red deer behaviour", 24, INK, "bold")
    text(fig, .955, .944, "MOTION   /   6 CLASSES   /   XGBOOST", 12, GREEN, "bold", ha="right")
    fold = [a["accuracy"] for a in model["animals"]]
    for x, title, value in [
            (.045, "Overall accuracy", f"{model['accuracy']:.2%}"),
            (.26, "Pooled macro F1", f"{model['macro_f1']:.2%}"),
            (.47, "Accuracy across seven deer", f"{min(fold):.1%} – {max(fold):.1%}"),
            (.78, "Held-out 1 s windows", f"{windows:,}")]:
        text(fig, x, .853, title, 12, SUB)
        text(fig, x, .795, value, 22, GREEN, "bold")
    fig.add_artist(plt.Line2D([.045, .955], [.735, .735], color=RULE))
    text(fig, .045, .678, "Precision–recall by behaviour", 16, INK, "bold")
    text(fig, .045, .627, "One vs rest   /   Dashed line shows prevalence", 11, SUB)
    for i, c in enumerate(sorted(model["classes"], key=lambda c: -c["f1"])):
        x, y = .078 + (i % 3) * .172, .404 - (i // 3) * .26
        ax = fig.add_axes([x, y, .129, .129])
        recall, precision = np.array(c["pr"]).T
        color = PALETTE[c["label"]]
        ax.fill_between(recall, precision, color=color, alpha=.11)
        ax.plot(recall, precision, color=color, lw=2.1)
        ax.axhline(c["support"] / windows, color=SUB, ls=(0, (3, 3)), lw=1)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.tick_params(length=2, labelsize=9)
        if i % 3 == 0:
            ax.set_ylabel("Precision", size=10, color=SUB)
        if i >= 3:
            ax.set_xlabel("Recall", size=10, color=SUB)
        text(fig, x, y + .175, c["label"], 12, INK, "bold")
        text(fig, x, y + .146, f"F1 {c['f1']:.1%}   AP {c['ap']:.1%}", 10, SUB)
    text(fig, .607, .678, "Variable importance", 16, INK, "bold")
    text(fig, .607, .627, "Mean macro F1 loss in percentage points", 11, SUB)
    for i, entry in enumerate(model["importance"][:6]):
        y = .56 - i * .081
        name = entry["feature"]
        value = entry["value"] * 100
        text(fig, .607, y, SHORT.get(name, name), 11.5)
        text(fig, .955, y, f"{value:.2f}", 12, GREEN, "bold", ha="right")
        for width, color in [(1, RULE), (value / 8, GREEN)]:
            fig.add_artist(plt.Line2D([.607, .607 + width * .348], [y - .03] * 2,
                                      lw=6, color=color, solid_capstyle="butt"))
    text(fig, .045, .036, "Nested leave-one-animal-out validation   /   Running and trotting pooled   /   AP = average precision", 11, SUB)
    fig.savefig(models_dir / "overview.png", dpi=150)
    plt.close(fig)


def example(data, models_dir=ROOT):
    fig = plt.figure(figsize=(14, 4.7))
    text(fig, .045, .90, "One recording from the held-out deer DT1", 20, INK, "bold")
    text(fig, .045, .80, "Motion   /   6 classes   /   14 March 2019   /   Gaps indicate time outside the scored windows", 12, SUB)
    ax = fig.add_axes([.138, .325, .81, .385])
    for i, (name, color) in enumerate(PALETTE.items()):
        text(fig, .045 + .154 * i, .078, "■", 17, color)
        text(fig, .063 + .154 * i, .078, name, 11)
    for j, col in enumerate(["prediction", "label"]):
        blocks = (data.elapsed_seconds.diff().ne(1) | data[col].ne(data[col].shift())).cumsum()
        spans = data.groupby(blocks).agg(start=("elapsed_seconds", "min"), length=(col, "size"),
                                         label=(col, "first"))
        ax.broken_barh(spans[["start", "length"]].to_numpy() / 60, (j - .31, .62),
                       facecolors=spans.label.map(PALETTE), edgecolors="none", antialiased=False)
    ax.set(yticks=[0, 1], yticklabels=["Predicted", "Annotated"], xlim=(0, 80), ylim=(-.55, 1.55))
    ax.tick_params(labelsize=12, length=0, pad=10)
    ax.set_xlabel("Minutes since recording start", size=12, color=SUB, labelpad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE)
    fig.savefig(models_dir / "paper_example.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT, help="Read study tables and save both figures here")
    folder = parser.parse_args(argv).models
    evidence = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    overview(next(m for m in evidence["models"] if m["id"] == "motion-6"), evidence["windows"], folder)
    example(pd.read_csv(folder / "paper_example.csv"), folder)


if __name__ == "__main__":
    main()
