#!/usr/bin/env python3
"""Plot the existing 123-case interactive evaluation by lesion status; no model inference."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/paper/figures"
rounds = range(6)

SOURCES = [
    ("Fold 0 (123-case pool)", "#0072B2", "o",
     ROOT / "docs/paper/interactive_eval_results_single_fold0_checkpoint_final_123cases/per_case_round_scores.json"),
    ("Fold 1 (322-case pool)", "#D55E00", "s",
     ROOT / "docs/paper/interactive_eval_results_single_fold1_checkpoint_best_322cases/per_case_round_scores.json"),
    ("Ensemble (123-case pool)", "#009E73", "^",
     ROOT / "docs/paper/interactive_eval_results_ensemble_fold0_fold0_final_fold1_final_123cases/per_case_round_scores.json"),
]

profiles = []
for label, color, marker, source in SOURCES:
    records = json.loads(source.read_text())
    empty = [v for v in records.values() if v[0]["dsc"] is None]
    positive = [v for v in records.values() if v[0]["dsc"] is not None]
    profiles.append({
        "label": label,
        "color": color,
        "marker": marker,
        "dsc": [np.mean([case[r]["dsc"] for case in positive]) for r in rounds],
        "clear": [100 * np.mean([case[r]["fp"] == 0 for case in empty]) for r in rounds],
        "fp": [np.mean([case[r]["fp"] for case in empty]) for r in rounds],
    })

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2,
                     "axes.titlesize": 9, "axes.labelsize": 8.2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .65, "xtick.labelsize": 7.8,
                     "ytick.labelsize": 7.8, "figure.facecolor": "white",
                     "axes.facecolor": "white"})
# Colour-blind-safe Okabe-Ito palette, also distinguishable in grayscale.
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))
series = [
    ("dsc", "Lesion-positive", "Mean Dice", (0.58, 0.78)),
    ("clear", "Correctly cleared scans", "Lesion-free scans (%)", (25, 90)),
    ("fp", "Residual false positives", "Regions per lesion-free scan", (3.0, 8.3)),
]
for i, (key, title, ylabel, ylim) in enumerate(series):
    ax = axes[i]
    for profile in profiles:
        ax.plot(rounds, profile[key], marker=profile["marker"], markersize=4.0, linewidth=1.55,
                color=profile["color"], markeredgecolor="white", markeredgewidth=.4,
                label=profile["label"])
    ax.set(xlabel="Interaction round", ylabel=ylabel, title=title, ylim=ylim,
           xticks=list(rounds))
    ax.grid(axis="y", color="#E6E6E6", linewidth=.55)
    ax.set_axisbelow(True)
    ax.text(-0.13, 1.16, f"({chr(97 + i)})", transform=ax.transAxes,
            fontsize=9, va="top", ha="left")
fig.subplots_adjust(left=.085, right=.99, bottom=.21, top=.78, wspace=.62)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=3,
           frameon=False, fontsize=8.3, handlelength=2.0, columnspacing=1.2,
           markerscale=1.15)
fig.subplots_adjust(top=.70)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "error_profile_empty_vs_positive.png", dpi=300)
fig.savefig(OUT / "error_profile_empty_vs_positive.pdf")
print("Generated three-model diagnostic profile from preserved case-level JSON.")
