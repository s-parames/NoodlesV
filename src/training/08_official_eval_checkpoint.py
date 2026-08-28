#!/usr/bin/env python
"""Purpose: the OTHER half of the official ranking that training was never checking. nnU-Net's own
"Pseudo dice" (logged every epoch, in training_metrics.csv) is a cheap per-patch voxel-overlap
proxy computed during training -- it is NOT the official AutoPET V ranking metric. The real ranking
is `0.5 x AUC-Dice + 0.5 x AUC-DMM` (research/01_challenge_facts.md SS1.5/SS1.7), where DMM is an
INSTANCE-level detection F1 (connected components + IoU>=0.1 matching, computed by the official
metrics.py, wrapped correctly by eval_harness.py -- T2.1, validated 63/63 checks). Nothing in the
T2.2 training loop computes DMM at all; this script closes that gap by running REAL sliding-window
inference (matching how the actual submission container would call the model, not the fast
patch-based training-time metric) on a held-out validation sample and scoring it with the exact
official code.

Why this needs its own script instead of just calling nnUNetPredictor.initialize_from_trained_
model_folder(): that convenience method auto-discovers the trainer class by name via
recursive_find_python_class, restricted to nnunetv2's OWN package tree -- it cannot find
nnUNetTrainerOrganTracer, which lives outside it, and would raise RuntimeError. Uses
nnUNetPredictor.manual_initialization() instead (the public API "used by the nnUNetTrainer to
initialize nnUNetPredictor for the final validation", per its own docstring) -- built the network
manually (get_network_from_plans, deep_supervision=False, matching real inference mode) and loads
only the base_net.* weights from the checkpoint (the organ_head is inference-irrelevant, per the
methods doc SS2 -- discarded here exactly as the real submission container would discard it).

Run from: repo root, with .venv activated. Safe to run alongside the live training processes --
read-only, separate CUDA allocations, does not touch their checkpoints or state:
    source .venv/bin/activate
    python scripts/session_02_baseline_segmentation/08_official_eval_checkpoint.py --fold 0 --n_cases 15
    python scripts/session_02_baseline_segmentation/08_official_eval_checkpoint.py --fold 1 --n_cases 15
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/AutoPETV")
if "/workspace/AutoPETV/external/autoPETV" not in sys.path:
    sys.path.insert(0, "/workspace/AutoPETV/external/autoPETV")

import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from eval_harness import evaluate_directory

REPO_ROOT = Path("/workspace/AutoPETV")
PREPROC_ROOT = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune")
RAW_ROOT = Path("/ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune")
RESULTS_ROOT = REPO_ROOT / "results/nnUNet_results/Dataset999_AutoPETVFinetune/nnUNetTrainerOrganTracer__nnUNetPlans__3d_fullres"
SPLITS_PATH = PREPROC_ROOT / "splits_final.json"
# CORRECTED 2026-07-29: was REPO_ROOT / "data/raw/PSMA-FDG-PET-CT-Lesions_v2/splits_final.json" --
# that file is the dataset release's own publisher-shipped generic split, NOT the split any real
# training run in this project actually used. See docs/reports/session_02_a4500_fold0_investigation.md
# "Splits-provenance bug found and fixed" and 08c_official_eval_fair_comparison.py's docstring for
# the full story -- this is the same bug, fixed the same way.
SCRATCH_ROOT = Path("/ephemeral_nnunet/official_eval_scratch")


def build_predictor(fold: int, checkpoint_name: str):
    plans = json.loads((PREPROC_ROOT / "nnUNetPlans.json").read_text())
    dataset_json = json.loads((PREPROC_ROOT / "dataset.json").read_text())
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("3d_fullres")

    ckpt_path = RESULTS_ROOT / f"fold_{fold}" / checkpoint_name
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    num_input_channels = 4  # CT, PET, FG, BG -- matches dataset_json channel_names

    net = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        input_channels=num_input_channels,
        output_channels=plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
        allow_init=True, deep_supervision=False,
    )
    # Checkpoint keys are prefixed "base_net." (OrganHeadWrapper) -- strip it; organ_head is
    # discarded, matching real inference (methods doc SS2).
    base_state = {k[len("base_net."):]: v for k, v in ckpt["network_weights"].items()
                 if k.startswith("base_net.")}
    net.load_state_dict(base_state)
    net = net.cuda()
    net.eval()

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                device=torch.device("cuda", 0), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    # predict_logits_from_preprocessed_data iterates over list_of_parameters internally (it
    # RELOADS each param set into self.network before each forward pass, to support ensembling
    # multiple checkpoints in one predictor) -- None breaks that loop even though the weights are
    # already loaded into `net`. Pass a one-element list so it reloads the same (correct) weights.
    predictor.manual_initialization(
        network=net, plans_manager=plans_manager, configuration_manager=configuration_manager,
        parameters=[base_state], dataset_json=dataset_json, trainer_name="nnUNetTrainerOrganTracer",
        inference_allowed_mirroring_axes=None,
    )
    print(f"Loaded fold_{fold}/{checkpoint_name} (checkpoint epoch: {ckpt.get('current_epoch')})")
    return predictor


def prepare_val_cases(fold: int, n_cases: int):
    splits = json.loads(SPLITS_PATH.read_text())
    val_ids = splits[fold]["val"]
    rng = np.random.default_rng(0)
    chosen = list(rng.choice(val_ids, size=min(n_cases, len(val_ids)), replace=False))

    in_dir = SCRATCH_ROOT / f"fold_{fold}_input"
    out_dir = SCRATCH_ROOT / f"fold_{fold}_pred"
    gt_dir = SCRATCH_ROOT / f"fold_{fold}_gt"
    for d in (in_dir, out_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Avoid silently predicting stale cases from a previous sample/full evaluation.
    for d in (in_dir, out_dir, gt_dir):
        for f in d.iterdir():
            if f.is_file() or f.is_symlink():
                f.unlink()

    for cid in chosen:
        for suffix in ("_0000", "_0001", "_0002", "_0003"):
            src = RAW_ROOT / "imagesTr" / f"{cid}{suffix}.nii.gz"
            dst = in_dir / f"{cid}{suffix}.nii.gz"
            if not dst.exists():
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                dst.symlink_to(src.resolve())
        gt_dst = gt_dir / f"{cid}.nii.gz"
        if not gt_dst.exists():
            gt_dst.symlink_to((RAW_ROOT / "labelsTr" / f"{cid}.nii.gz").resolve())

    return chosen, in_dir, out_dir, gt_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--n_cases", type=int, default=15)
    ap.add_argument("--checkpoint_name", type=str, default="checkpoint_latest.pth")
    args = ap.parse_args()

    ckpt_path = RESULTS_ROOT / f"fold_{args.fold}" / args.checkpoint_name
    if not ckpt_path.exists():
        # fall back to checkpoint_best if checkpoint_latest doesn't exist yet (save_every=50)
        print(f"{args.checkpoint_name} not found, falling back to checkpoint_best.pth")
        args.checkpoint_name = "checkpoint_best.pth"

    predictor = build_predictor(args.fold, args.checkpoint_name)
    case_ids, in_dir, out_dir, gt_dir = prepare_val_cases(args.fold, args.n_cases)
    print(f"Running real sliding-window inference on {len(case_ids)} held-out fold_{args.fold} "
          f"validation cases (these were NOT trained on for this fold)...")

    predictor.predict_from_files(
        str(in_dir), str(out_dir),
        save_probabilities=False, overwrite=True,
        num_processes_preprocessing=2, num_processes_segmentation_export=2,
    )

    results, aggregate = evaluate_directory(out_dir, gt_dir, [c for c in case_ids])
    # MetricEvaluator.aggregate()'s real (unweighted) return keys are "dsc" and "f1_aggregated" --
    # NOT "f1"/"tp"/"fp"/"fn" (checked against external/autoPETV/metrics.py directly rather than
    # guessing after the first run silently printed "nan").
    total_tp = sum(r.tp for r in results)
    total_fp = sum(r.fp for r in results)
    total_fn = sum(r.fn for r in results)
    print(f"\n=== OFFICIAL METRICS -- fold_{args.fold}, checkpoint '{args.checkpoint_name}', "
          f"{len(case_ids)} held-out cases ===")
    print(f"Official DSC (mean over cases, from aggregate()): {aggregate['dsc']:.4f}")
    print(f"Official DMM (aggregated instance-level F1, from aggregate()): {aggregate['f1_aggregated']:.4f}")
    print(f"  (pooled across all cases) TP={total_tp} FP={total_fp} FN={total_fn}")
    for r in results:
        print(f"  {r.case_id[:40]:42s} dsc={r.dsc if r.dsc is not None else float('nan'):.4f}  "
              f"f1_instances: gt={r.num_gt_instances} pred={r.num_pred_instances} "
              f"tp={r.tp} fp={r.fp} fn={r.fn}")


if __name__ == "__main__":
    main()
