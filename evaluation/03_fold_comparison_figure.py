#!/usr/bin/env python
"""Purpose: compare training evolution across three runs on one figure, at the user's request:
  - fold_0: the complete, finished warm-start fine-tune (750 epochs, done 2026-07-29).
  - fold_1 (previous run): the original from-scratch fold_1 attempt, archived at
    results/.../fold_1_archive_messy_multiresume_20260731/ -- reached epoch 838 across several
    resumes (including the undetected 59-epoch collapse at epochs 65-123) before being abandoned:
    its poly-LR schedule had decayed too far under its original epoch horizon for further training
    to help, so it was restarted from scratch under a new, longer 1500-epoch horizon instead of
    being continued.
  - fold_1 (current run): the live restart-from-scratch run in results/.../fold_1/, using the
    collapse-detection + auto-recovery supervisor and the LR fix (--lr 0.002 on every
    --continue_training resume) that the previous run never had.

Run from repo root, with .venv activated. No GPU needed -- reads the live, currently-updating
fold_1/training_metrics.csv (safe to run mid-training):
    source .venv/bin/activate
    python scripts/session_07_evaluation_packaging_paper/03_fold_comparison_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

REPO_ROOT = Path("/workspace/AutoPETV")
RESULTS_ROOT = REPO_ROOT / "results/nnUNet_results/Dataset999_AutoPETVFinetune/nnUNetTrainerOrganTracer__nnUNetPlans__3d_fullres"
FIG_DIR = REPO_ROOT / "docs/paper/figures"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load_dedup(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # keep='last': resumes re-log some already-checkpointed epochs; the later (more authoritative)
    # logged value for a given epoch number wins.
    return df.drop_duplicates(subset="epoch", keep="last").sort_values("epoch").reset_index(drop=True)


def plot_comparison():
    fold0 = load_dedup(RESULTS_ROOT / "fold_0" / "training_metrics.csv")
    fold1_prev = load_dedup(RESULTS_ROOT / "fold_1_archive_messy_multiresume_20260731" / "training_metrics.csv")
    fold1_cur = load_dedup(RESULTS_ROOT / "fold_1" / "training_metrics.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    ax.plot(fold0["epoch"], fold0["ema_fg_dice"], color="#1f77b4", linewidth=1.5,
            label=f"fold_0 (warm-start, complete, {int(fold0['epoch'].max())} ep.)")
    ax.plot(fold1_prev["epoch"], fold1_prev["ema_fg_dice"], color="#7f7f7f", linewidth=1.3,
            linestyle="--", alpha=0.85,
            label=f"fold_1 previous run (abandoned, {int(fold1_prev['epoch'].max())} ep.)")
    ax.plot(fold1_cur["epoch"], fold1_cur["ema_fg_dice"], color="#d62728", linewidth=1.6,
            label=f"fold_1 current run (live, {int(fold1_cur['epoch'].max())}/1500 ep.)")

    # Mark the previous run's undetected 59-epoch collapse (epochs 65-123) -- the incident that
    # motivated building the collapse-detection + auto-recovery supervisor used by the current run.
    ax.axvspan(65, 123, color="#7f7f7f", alpha=0.15, zorder=0)
    ax.text(94, 0.03, "undetected\n59-epoch collapse\n(previous run only)",
            fontsize=7.5, ha="center", va="bottom", color="#555555")

    x_max = max(fold0["epoch"].max(), fold1_prev["epoch"].max(), fold1_cur["epoch"].max())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("EMA foreground Dice\n(training-time proxy)")
    ax.set_title("Training evolution: fold_0 vs. fold_1 (previous vs. current run)")
    ax.set_ylim(0, max(fold0["ema_fg_dice"].max(), fold1_prev["ema_fg_dice"].max(),
                       fold1_cur["ema_fg_dice"].max()) * 1.1)
    ax.set_xlim(-x_max * 0.02, x_max * 1.02)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.legend(loc="lower right", framealpha=0.9)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.90, bottom=0.13)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fold_comparison.png")
    fig.savefig(FIG_DIR / "fold_comparison.pdf")
    plt.close(fig)

    print(f"Wrote {FIG_DIR / 'fold_comparison.png'} (+ .pdf)")
    print(f"fold_0:            {len(fold0)} epochs, final EMA dice = {fold0['ema_fg_dice'].iloc[-1]:.4f}, "
          f"peak = {fold0['ema_fg_dice'].max():.4f}")
    print(f"fold_1 (previous): {len(fold1_prev)} epochs, final EMA dice = {fold1_prev['ema_fg_dice'].iloc[-1]:.4f}, "
          f"peak = {fold1_prev['ema_fg_dice'].max():.4f}")
    print(f"fold_1 (current):  {len(fold1_cur)} epochs, latest EMA dice = {fold1_cur['ema_fg_dice'].iloc[-1]:.4f}, "
          f"peak = {fold1_cur['ema_fg_dice'].max():.4f}")


if __name__ == "__main__":
    plot_comparison()
