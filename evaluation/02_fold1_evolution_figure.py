#!/usr/bin/env python
"""Purpose: dedicated fold_1 training-evolution figure covering its full real history: the initial
500-epoch from-scratch run, the paused extend-to-1000 attempt (resumed at epoch 500, stalled around
epoch 696 when the pod's GPU was needed elsewhere), and the current extend-to-1500 run (relaunched
2026-07-30, resuming from the real checkpoint at epoch 675 -- NOT 696 -- since checkpoint_latest.pth
only saves every --save_every=25 epochs and the paused run stopped 21 epochs short of its next save).

Deduplication note (load_fold1 handles this): because the current run resumed from epoch 675, the
raw training_metrics.csv contains epochs 675-696 TWICE -- once from the paused run's own log, once
re-logged by the current run re-training those same epoch numbers from the real checkpoint. Keeps
the LAST occurrence of each epoch number (i.e. the current run's own values), which is both the more
recent and the only actually-still-checkpointed version of those epochs.

Run from repo root, with .venv activated. No GPU needed -- reads the live, currently-updating
training_metrics.csv (safe to run while fold_1 continues training):
    source .venv/bin/activate
    python scripts/session_07_evaluation_packaging_paper/02_fold1_evolution_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results/nnUNet_results/Dataset999_AutoPETVFinetune/nnUNetTrainerOrganTracer__nnUNetPlans__3d_fullres"
FIG_DIR = REPO_ROOT / "docs/paper/figures"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load_fold1_deduplicated() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_ROOT / "fold_1" / "training_metrics.csv")
    # keep='last': the current run's re-logged values for the duplicated 675-696 range win over
    # the paused run's earlier, now-superseded values for those same epoch numbers.
    df = df.drop_duplicates(subset="epoch", keep="last").sort_values("epoch").reset_index(drop=True)
    return df


def plot_fold1_evolution():
    df = load_fold1_deduplicated()
    n_total_epochs_trained = len(df)  # real distinct epochs actually trained, post-dedup

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(df["epoch"], df["ema_fg_dice"], color="#d62728", linewidth=1.4)

    # Phase boundaries, all directly confirmed from this project's own logs/checkpoints:
    #  - epoch 0-499: initial from-scratch run (--num_epochs 500), completed normally
    #    (checkpoint_final.pth timestamped at completion).
    #  - epoch 500: resumed with --num_epochs 1000 (confirmed by back-solving the poly-LR schedule
    #    from two logged LR values in that segment, N=1000 fits almost exactly).
    #  - epoch ~696: that run was paused (GPU needed for fold_0's own scribble-fine-tune phase) --
    #    but its last real checkpoint save was epoch 675 (save_every=25), so 21 further epochs of
    #    real compute (675-696) exist only in the log, not in any resumable checkpoint.
    #  - epoch 675 (2026-07-30): relaunched with --num_epochs 1500, resuming from the true last
    #    checkpoint -- re-training 675-696 as part of the new run (hence the CSV duplication this
    #    script deduplicates above).
    for x in (500, 675, 1500, 1712):
        ax.axvline(x, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)

    x_max = df["epoch"].max()
    ax.text(500 - 12, 0.08, "resume:\ntarget->1000\nepochs", fontsize=8, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.text(675 - 12, 0.78, "GPU freed for fold_0;\nrelaunch from last real\ncheckpoint (ep.675),\n"
            "target->1500 epochs", fontsize=8, ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.text(1500 + 12, 0.10, "scribble fine-tuning\nfrom epoch 1500",
            fontsize=8, ha="left", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.text(1712 - 12, 0.80, "background-focused\nremediation resume\nfrom epoch 1712",
            fontsize=8, ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))

    ax.set_xlabel("Epoch")
    ax.set_ylabel("EMA foreground Dice\n(training-time proxy)")
    ax.set_title(f"Complete fold 1 training evolution\n"
                 f"from random initialization through epoch {int(x_max)}", fontsize=13)
    ax.set_ylim(0, 0.85)
    ax.set_xlim(-x_max * 0.02, x_max * 1.02)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

    fig.subplots_adjust(left=0.16, right=0.97, top=0.86, bottom=0.14)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fold1_evolution.png")
    fig.savefig(FIG_DIR / "fold1_evolution.pdf")
    plt.close(fig)
    print(f"Wrote {FIG_DIR / 'fold1_evolution.png'} (+ .pdf)")
    print(f"Real distinct epochs trained (post-dedup): {n_total_epochs_trained}, "
          f"latest epoch: {int(df['epoch'].max())}, latest EMA dice: {df['ema_fg_dice'].iloc[-1]:.4f}")


if __name__ == "__main__":
    plot_fold1_evolution()
