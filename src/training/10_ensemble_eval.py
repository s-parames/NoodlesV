#!/usr/bin/env python
"""Purpose: evaluate the fold_0 + fold_1 ensemble the user originally asked for ("Then we can use
both to make an ensemble"), now that both folds have real, fully-trained checkpoints
(fold_0: epoch 325, official DSC=0.5786/DMM=0.6343 on 68 shared held-out cases; fold_1: epoch
493/checkpoint_best, official DSC=0.5002/DMM=0.6898 on its own 20-case held-out sample -- see
docs/reports/session_02_a4500_fold0_investigation.md's "fold_1 training complete" section).

Ensembling mechanism: nnUNetPredictor natively supports averaging logits/probabilities across
multiple parameter sets in a single predictor (predict_from_raw_data.py's
predict_logits_from_preprocessed_data: `for params in self.list_of_parameters: ... accumulate ...;
if len(self.list_of_parameters) > 1: prediction /= len(self.list_of_parameters)`) -- this is exactly
nnU-Net's own built-in k-fold-ensemble mechanism. Since fold_0 and fold_1 share the identical network
architecture (same plans, same nnUNetTrainerOrganTracer base_net), we can reuse ONE predictor/network
object and simply pass both folds' base_net state dicts as a 2-element `parameters` list -- no new
inference-path code needed beyond loading both checkpoints.

IMPORTANT METHODOLOGICAL CAVEAT (read before trusting these numbers): fold_0 and fold_1 come from
the SAME 5-fold split of the SAME case pool (confirmed directly: fold_0's val set is a strict subset
of fold_1's train set, and vice versa -- zero overlap between the two val sets). This means there is
NO case in this pool that both models have never trained on. Evaluating the ensemble on fold_1's val
set (as this script does by default) means fold_0 HAS seen these specific cases during its own
training -- so fold_0's contribution to the ensemble prediction on this set is not a genuinely blind
prediction, and the resulting number will be optimistically biased to an unknown degree. This is a
structural limitation of only training 2 of 5 possible folds (extra folds are an explicit
budget-gated decision per ADR-004/ADR-008, not a default) -- there is no clean, fully-blind test set
available for the ensemble within this training pool. Treat this number as a directional signal
(does averaging the two models help at all on cases fold_1 hasn't seen, even with fold_0's partial
contamination?), not as the ensemble's true generalization performance -- the real test is the
actual AutoPET V challenge test set, held by the organizers, which neither fold has ever seen.

Run from repo root, with .venv activated. Safe now that both training runs have stopped (no GPU
contention risk):
    source .venv/bin/activate
    python scripts/session_02_baseline_segmentation/10_ensemble_eval.py --eval_fold 1 --n_cases 20
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/AutoPETV")
if "/workspace/AutoPETV/external/autoPETV" not in sys.path:
    sys.path.insert(0, "/workspace/AutoPETV/external/autoPETV")

import numpy as np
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
SCRATCH_ROOT = Path("/ephemeral_nnunet/ensemble_eval_scratch")

# fold_0's best checkpoint is stale at epoch 1 due to the documented warm-start best-tracker bug;
# its epoch-750 final checkpoint is the usable model. For fold_1, a controlled 15-case comparison
# found epoch-1500 final slightly better than epoch-1470 best on both official metrics.
FOLD_CHECKPOINTS = {0: "checkpoint_final.pth", 1: "checkpoint_final.pth"}


def load_base_state(fold: int) -> dict:
    ckpt_path = RESULTS_ROOT / f"fold_{fold}" / FOLD_CHECKPOINTS[fold]
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    base_state = {k[len("base_net."):]: v for k, v in ckpt["network_weights"].items()
                  if k.startswith("base_net.")}
    print(f"Loaded fold_{fold}/{FOLD_CHECKPOINTS[fold]} (checkpoint epoch: {ckpt.get('current_epoch')})")
    return base_state


def build_ensemble_predictor():
    plans = json.loads((PREPROC_ROOT / "nnUNetPlans.json").read_text())
    dataset_json = json.loads((PREPROC_ROOT / "dataset.json").read_text())
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("3d_fullres")
    num_input_channels = 4

    net = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        input_channels=num_input_channels,
        output_channels=plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
        allow_init=True, deep_supervision=False,
    )
    net = net.cuda()
    net.eval()

    fold0_state = load_base_state(0)
    fold1_state = load_base_state(1)

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                device=torch.device("cuda", 0), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    # The 2-element parameters list is the whole ensemble mechanism: predict_logits_from_
    # preprocessed_data reloads each state dict into `net` in turn, runs a forward pass, and
    # averages the resulting logits across both -- nnU-Net's own native k-fold-ensemble path.
    predictor.manual_initialization(
        network=net, plans_manager=plans_manager, configuration_manager=configuration_manager,
        parameters=[fold0_state, fold1_state], dataset_json=dataset_json,
        trainer_name="nnUNetTrainerOrganTracer", inference_allowed_mirroring_axes=None,
    )
    return predictor


def prepare_val_cases(eval_fold: int, n_cases: int):
    splits = json.loads(SPLITS_PATH.read_text())
    val_ids = splits[eval_fold]["val"]
    rng = np.random.default_rng(0)
    chosen = list(rng.choice(val_ids, size=min(n_cases, len(val_ids)), replace=False))

    in_dir = SCRATCH_ROOT / f"fold_{eval_fold}_input"
    out_dir = SCRATCH_ROOT / f"fold_{eval_fold}_pred"
    gt_dir = SCRATCH_ROOT / f"fold_{eval_fold}_gt"
    for d in (in_dir, out_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # These scratch directories are reused across smoke/full runs. Remove stale cases so inference
    # and timing cover exactly the requested split rather than every file left by an earlier run.
    for d in (in_dir, out_dir, gt_dir):
        for f in d.iterdir():
            if f.is_file() or f.is_symlink():
                f.unlink()

    for cid in chosen:
        for suffix in ("_0000", "_0001", "_0002", "_0003"):
            src = RAW_ROOT / "imagesTr" / f"{cid}{suffix}.nii.gz"
            dst = in_dir / f"{cid}{suffix}.nii.gz"
            if not dst.exists():
                dst.symlink_to(src.resolve())
        gt_dst = gt_dir / f"{cid}.nii.gz"
        if not gt_dst.exists():
            gt_dst.symlink_to((RAW_ROOT / "labelsTr" / f"{cid}.nii.gz").resolve())

    return chosen, in_dir, out_dir, gt_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_fold", type=int, default=1, choices=[0, 1],
                     help="whose held-out val split to evaluate on -- see the caveat in this "
                          "script's docstring: neither choice is fully blind for both models")
    ap.add_argument("--n_cases", type=int, default=20)
    args = ap.parse_args()

    predictor = build_ensemble_predictor()
    case_ids, in_dir, out_dir, gt_dir = prepare_val_cases(args.eval_fold, args.n_cases)
    print(f"Running fold_0+fold_1 ensemble inference on {len(case_ids)} cases from fold_{args.eval_fold}'s "
          f"held-out split (CAVEAT: the other fold likely trained on some/all of these -- see docstring)...")

    predictor.predict_from_files(
        str(in_dir), str(out_dir),
        save_probabilities=False, overwrite=True,
        num_processes_preprocessing=2, num_processes_segmentation_export=2,
    )

    results, aggregate = evaluate_directory(out_dir, gt_dir, [c for c in case_ids])
    total_tp = sum(r.tp for r in results)
    total_fp = sum(r.fp for r in results)
    total_fn = sum(r.fn for r in results)
    print(f"\n=== ENSEMBLE (fold_0 + fold_1) OFFICIAL METRICS -- {len(case_ids)} cases from "
          f"fold_{args.eval_fold}'s held-out split ===")
    print(f"Official DSC (mean over cases, from aggregate()): {aggregate['dsc']:.4f}")
    print(f"Official DMM (aggregated instance-level F1, from aggregate()): {aggregate['f1_aggregated']:.4f}")
    print(f"  (pooled across all cases) TP={total_tp} FP={total_fp} FN={total_fn}")
    for r in results:
        print(f"  {r.case_id[:40]:42s} dsc={r.dsc if r.dsc is not None else float('nan'):.4f}  "
              f"f1_instances: gt={r.num_gt_instances} pred={r.num_pred_instances} "
              f"tp={r.tp} fp={r.fp} fn={r.fn}")


if __name__ == "__main__":
    main()
