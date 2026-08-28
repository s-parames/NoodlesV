#!/usr/bin/env python
"""Purpose: launch the real T2.2 fine-tune for one fold (ADR-008: fold_0 warm-started from the
shipped checkpoint, fold_1 from scratch), using nnUNetTrainerOrganTracer (organ-supervision head +
tracer-specific loss). This is the real multi-hour run -- everything before this script (04's manual
mechanics check, 05's preprocessing, 06's organ-label resampling, and the small-scale
run_training() lifecycle test) existed specifically to de-risk this before it starts.

Checkpoints/logs go to nnUNet_results on /workspace (PERSISTENT) -- not /ephemeral_nnunet -- per
CLAUDE.md: the preprocessed cache is disposable and lives on the pod's container disk, but training
outputs must survive a pod stop. Preprocessed data itself (nnUNet_raw/nnUNet_preprocessed) stays on
/ephemeral_nnunet as already set up by 05.

Run TWO of these concurrently (one per fold) to use the A100 the way ADR-008 costs it out -- same
$1.39/hr either way, running both at once just means both finish sooner. VRAM is not a constraint:
measured ~13GB per fold at the default batch size (see conversation record / methods doc), the A100
has 80GB.

Run from: repo root, with .venv activated. Launch both folds (e.g. via nohup, each to its own log):
    source .venv/bin/activate
    nohup python scripts/session_02_baseline_segmentation/07_launch_finetune_training.py --fold 0 --warm_start \
        > scripts/session_02_baseline_segmentation/_train_fold0.log 2>&1 &
    nohup python scripts/session_02_baseline_segmentation/07_launch_finetune_training.py --fold 1 \
        > scripts/session_02_baseline_segmentation/_train_fold1.log 2>&1 &

Prerequisites: 05_prepare_finetune_dataset.py (full 1611-case preprocessing done),
06_resample_organ_labels_for_finetune.py (run for all cases, not just the smoke-test 5).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("nnUNet_raw", "/ephemeral_nnunet/nnUNet_raw")
os.environ.setdefault("nnUNet_preprocessed", "/ephemeral_nnunet/nnUNet_preprocessed")
os.environ.setdefault("nnUNet_results", "/workspace/AutoPETV/results/nnUNet_results")
os.environ["nnUNet_compile"] = "false"  # untested combination with the organ-head forward hook

import torch  # noqa: E402
from nnunet_organ_trainer import nnUNetTrainerOrganTracer, WARM_START_INITIAL_LR  # noqa: E402

PREPROC = Path(os.environ["nnUNet_preprocessed"]) / "Dataset999_AutoPETVFinetune"
CHECKPOINT_PATH = (
    "/workspace/AutoPETV/external/autoPETV/nnunet-baseline/nnUNet_results/Dataset998_AutoPETV/"
    "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth"
)
# ~250-500 epoch descoped budget per research/04_compute_and_cost.md (20-50 GPU-hr fold_0 warm-start,
# 20-40 GPU-hr fold_1 from scratch) -- actual per-epoch wall time gets measured and reported once
# real training starts; this is a starting point, not a number to trust blindly.
DEFAULT_NUM_EPOCHS = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--warm_start", action="store_true",
                    help="load the shipped fold_0 checkpoint's weights before training (fold_0 only)")
    ap.add_argument("--num_epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    ap.add_argument("--continue_training", action="store_true",
                    help="resume from this fold's own checkpoint_latest.pth if present")
    ap.add_argument("--resume_checkpoint", type=str, default=None,
                    help="resume from an explicit checkpoint (for example checkpoint_final.pth "
                         "after a completed run, where nnU-Net has removed checkpoint_latest.pth)")
    ap.add_argument("--reset_best_ema", action="store_true",
                    help="after loading a resume checkpoint, clear the inherited best-EMA bar so "
                         "checkpoint_best.pth tracks this continuation phase rather than the "
                         "preceding run (required for interactive fine-tuning from a completed "
                         "automatic checkpoint)")
    ap.add_argument("--lr", type=float, default=None,
                    help="override initial_lr. Default: nnU-Net's own 0.01 for from-scratch, "
                         f"{WARM_START_INITIAL_LR} for --warm_start (see nnunet_organ_trainer.py's "
                         "WARM_START_INITIAL_LR comment -- fold_0's A100 collapse investigation).")
    ap.add_argument("--save_every", type=int, default=25,
                    help="epoch interval for overwriting checkpoint_latest.pth (nnU-Net default is "
                         "50). NOTE: checkpoint_best.pth already updates every single epoch a new "
                         "best EMA dice is hit, independent of this value -- that's the real "
                         "rollback safety net for a mid-training collapse. This flag only bounds "
                         "how much progress an ungraceful kill (OOM, pod preemption) can lose "
                         "before the next --continue_training resume point.")
    args = ap.parse_args()

    plans = json.loads((PREPROC / "nnUNetPlans.json").read_text())
    dataset_json = json.loads((PREPROC / "dataset.json").read_text())

    trainer = nnUNetTrainerOrganTracer(plans=plans, configuration="3d_fullres", fold=args.fold,
                                       dataset_json=dataset_json, device=torch.device("cuda", 0))
    trainer.num_epochs = args.num_epochs
    trainer.save_every = args.save_every
    if args.lr is not None:
        trainer.initial_lr = args.lr
    elif args.warm_start:
        trainer.initial_lr = WARM_START_INITIAL_LR
    # else: leave nnU-Net's own default (0.01, set in nnUNetTrainer.__init__) for from-scratch fold_1.

    trainer.initialize()

    latest_ckpt = Path(trainer.output_folder) / "checkpoint_latest.pth"
    explicit_ckpt = Path(args.resume_checkpoint) if args.resume_checkpoint else None
    if explicit_ckpt is not None:
        if not explicit_ckpt.is_file():
            raise FileNotFoundError(f"Explicit resume checkpoint does not exist: {explicit_ckpt}")
        trainer.print_to_log_file(f"Resuming from explicit checkpoint {explicit_ckpt}")
        trainer.load_checkpoint(str(explicit_ckpt))
    elif args.continue_training and latest_ckpt.exists():
        trainer.print_to_log_file(f"Resuming from {latest_ckpt}")
        trainer.load_checkpoint(str(latest_ckpt))
    elif args.warm_start:
        assert args.fold == 0, "warm-start is only for fold_0 (ADR-008) -- fold_1 trains from scratch"
        trainer.load_pretrained_for_organ_head(CHECKPOINT_PATH)
    else:
        trainer.print_to_log_file(f"fold_{args.fold}: training from a random init (no warm-start).")

    if args.reset_best_ema:
        if explicit_ckpt is None and not (args.continue_training and latest_ckpt.exists()):
            raise ValueError("--reset_best_ema requires a checkpoint resume")
        inherited_best = trainer._best_ema
        trainer._best_ema = None
        trainer.print_to_log_file(
            f"Reset inherited _best_ema ({inherited_best}) to None; checkpoint_best.pth will "
            "track this continuation phase only."
        )

    trainer.run_training()


if __name__ == "__main__":
    main()
