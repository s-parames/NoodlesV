#!/usr/bin/env python
"""Purpose: T3.1 -- the foundational piece of the interactive/scribble phase (session 3). Our
existing fold_0/fold_1 checkpoints already have the exact input format the challenge needs (CT, PET,
FG-scribble-heatmap, BG-scribble-heatmap -- confirmed directly: dataset.json's channel_names is
{0: CT, 1: PET, 2: FG, 3: BG}), but 05_prepare_finetune_dataset.py always wrote all-zero FG/BG
channels -- the model has never seen a non-empty scribble. This script generates REAL corrective-
scribble training examples using the model's OWN prediction errors, via the exact official
scribble-simulation algorithm (imported directly from external/autoPETV/interactive/
simulate_scribbles.py -- not a reimplementation, to avoid any train/test distribution mismatch, per
ADR-002's explicit warning about this exact risk).

Per-case round-1 example generation, matching interactive_loop.py's real per-round logic exactly:
  1. Run the current checkpoint on the case with round-0 (all-zero) scribbles -> real prediction.
     (Original cases' _0002/_0003 in nnUNet_raw are ALREADY all-zero -- written that way by
     05_prepare_finetune_dataset.py -- so round-0 input is just the existing 4 channels, no synthetic
     zero arrays need to be generated here.)
  2. overseg = (pred==1) & (gt==0); underseg = (pred==0) & (gt==1).
  3. simulate_scribble_from_label() on each (largest-2D-slice-connected-component strategy, matching
     the official 3 strategies -- centerline/random/boundary, chosen per-case here to get coverage of
     all three, matching the official 1/3-each distribution across test cases).
  4. If fp_size <= fn_size: add the FG (tumor) scribble; else add the BG (background) scribble --
     matching the exact official round decision rule (research/01 SS1.4, confirmed directly in
     interactive_loop.py lines 253-262).
  5. Rasterize to a Gaussian heatmap with sigma=0 (matching the baseline's own actual inference-time
     convention, confirmed directly in nnunet-baseline/utils.py's save_click_heatmaps -- NOT the
     tutorial's sigma=1.0 default).

IMPORTANT CORRECTION (2026-07-28): the first version of this script sourced its 200 cases from
`data/raw/PSMA-FDG-PET-CT-Lesions_v2/splits_final.json`'s fold_0 TRAIN list, and wrote its output
back into that same file. That file is NOT the split nnU-Net's trainer actually used -- it's the
FDG-PSMA-PET-CT-Lesions_v2 dataset's own generic, publisher-shipped split (bundled in the downloaded
zip, unrelated to the AutoPET V baseline checkpoint), confirmed via 07_extract_and_verify_dataset.sh.
The trainer reads `nnUNet_preprocessed/Dataset999_AutoPETVFinetune/splits_final.json` (confirmed:
every training log says "Using splits from existing split file" pointing at that path) -- and that
file's fold_0 val independently matches the baseline checkpoint's own real held-out cases (same
68-case overlap number 08c_official_eval_fair_comparison.py found comparing against the checkpoint's
training log directly). Net effect of the bug: of the first 182 "_r1" cases generated, 38 had parents
that were actually in fold_0's REAL held-out set -- adding them to training would have permanently
contaminated 38 genuinely held-out cases. That run was fully reverted (raw files, preprocessed cache,
organ labels, splits) before this corrected version.

Corrected design: the ~323 real fold_0 held-out cases (nnUNet_preprocessed's splits_final.json,
never used in the segmenter's own training) are the ONLY pool used for anything scribble-related,
split once (seed 0) into a 200-case scribble_train_pool (this script's source) and a 123-case
interactive_eval_pool reserved for genuinely held-out round-1..6 interactive evaluation later --
persisted in data/derived/fold0_interactive_holdout_split.json so this design decision is durable
and not re-derived differently next time. --update_splits now writes into the AUTHORITATIVE
nnUNet_preprocessed splits_final.json (and its backup copy in
data/derived/nnUNet_preprocessed_backup/), not the misleading data/raw copy.

IMPORTANT (found the hard way -- see docs/03_nnunet_training_playbook.md): nnU-Net's
predict_from_files spawns brand-new multiprocessing worker processes on EVERY call, and each of
those workers must cold-import torch/nnunetv2 from scratch (no shared state with the parent) --
under this pod's current MooseFS filesystem congestion that import alone took ~7 minutes per
process. The first version of this script called predict_from_files ONCE PER CASE inside the main
loop, which meant paying that ~7-15 minute cold-start cost up to 200 times (50+ hours for a 200-case
run) -- completely impractical. Fixed by batching ALL selected cases into a SINGLE
predict_from_files call (exactly the pattern 08_official_eval_checkpoint.py already uses
successfully for batches of cases) -- the multiprocessing cold-start cost is paid once for the whole
run, not once per case. The scribble-simulation post-processing (pure numpy/CPU, no GPU, no
multiprocessing) then runs in a second pass over the batch's predictions.

Output: for each selected case, a new pseudo-case "{case_id}_r1" is created in nnUNet_raw's imagesTr,
symlinking the same CT/PET/label (no duplication) but with REAL, non-empty _0002/_0003 scribble
heatmaps -- this lets nnU-Net's standard preprocessing/dataloading treat round-1 examples as regular
additional training cases, no custom training loop needed. splits_final.json is updated so these
"_r1" cases are added to the SAME fold's train split as their parent case (never held out separately,
and never appearing in a val split, since they're not independent cases).

Run from repo root, with .venv activated. Needs a GPU (real sliding-window inference to get round-0
predictions), safe to run alone (no concurrent training jobs, confirmed unsafe on this GPU tier):
    source .venv/bin/activate
    python scripts/session_03_interactive_model/01_generate_scribble_training_data.py \
        --checkpoint_fold 0 --checkpoint_name checkpoint_final.pth --n_cases 200
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/AutoPETV")
sys.path.insert(0, "/workspace/AutoPETV/scripts/session_02_baseline_segmentation")
if "/workspace/AutoPETV/external/autoPETV" not in sys.path:
    sys.path.insert(0, "/workspace/AutoPETV/external/autoPETV")
if "/workspace/AutoPETV/external/autoPETV/interactive" not in sys.path:
    sys.path.insert(0, "/workspace/AutoPETV/external/autoPETV/interactive")

import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter

from importlib import import_module
_eval08 = import_module("08_official_eval_checkpoint")
from simulate_scribbles import simulate_scribble_from_label

REPO_ROOT = Path("/workspace/AutoPETV")
RAW_ROOT = Path("/ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune")
# The AUTHORITATIVE split -- confirmed via every training log ("Using splits from existing split
# file") that this exact path is what the trainer reads, NOT data/raw's copy (see module docstring).
SPLITS_PATH = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune/splits_final.json")
# REDIRECTED 2026-08-10: the old target (data/derived/nnUNet_preprocessed_backup/) was a 124GB
# stale full-preprocessed-cache backup from a since-resolved investigation, deleted to free disk
# space (the live /ephemeral_nnunet cache is the current, actively-used copy). Splits-file backups
# only need a tiny JSON snapshot, not a duplicate of the whole cache -- redirected to the same small
# directory 05_prepare_fold1_interactive_finetune.py already uses for exactly this purpose.
SPLITS_BACKUP_DIR = REPO_ROOT / "data/derived/split_backups"
HOLDOUT_SPLIT_PATH = REPO_ROOT / "data/derived/fold0_interactive_holdout_split.json"
SCRATCH_ROOT = Path("/ephemeral_nnunet/scribble_gen_scratch")

STRATEGIES = ["centerline", "random", "boundary"]  # official 3 strategies, 1/3 each across cases


def gaussian_heatmap_sigma0(coords_xyz, shape):
    """Matches nnunet-baseline/utils.py's save_click_heatmaps exactly: single-voxel spikes,
    sigma=0 is a literal no-op for gaussian_filter (research/01 SS1.3's documented correction)."""
    heatmap = np.zeros(shape, dtype=np.float32)
    for x, y, z in coords_xyz:
        if 0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]:
            heatmap[x, y, z] = 1.0
    return gaussian_filter(heatmap, sigma=0)


def prepare_batch_input(chosen_cases, in_dir):
    """Symlinks all 4 channels for every chosen case straight from nnUNet_raw's imagesTr into one
    scratch input dir -- round-0 (all-zero) _0002/_0003 already exist there for original cases, so
    no synthetic zero arrays need to be written."""
    in_dir.mkdir(parents=True, exist_ok=True)
    for f in in_dir.glob("*"):
        f.unlink()
    for case_id in chosen_cases:
        for suffix in (0, 1, 2, 3):
            src = RAW_ROOT / "imagesTr" / f"{case_id}_{suffix:04d}.nii.gz"
            dst = in_dir / f"{case_id}_{suffix:04d}.nii.gz"
            dst.symlink_to(src.resolve())


def make_round1_case(case_id, out_pred_dir, out_dir, strategy, correction_mode="official",
                     case_suffix="_r1"):
    """Pure-CPU post-processing on an already-computed round-0 prediction: simulates one official
    corrective scribble and writes the new {case_id}_r1 pseudo-case's _0002/_0003 (symlinking
    _0000/_0001 and the label). No GPU, no multiprocessing spawn -- safe to call in a tight loop."""
    ct_path = RAW_ROOT / "imagesTr" / f"{case_id}_0000.nii.gz"
    pet_path = RAW_ROOT / "imagesTr" / f"{case_id}_0001.nii.gz"
    label_path = RAW_ROOT / "labelsTr" / f"{case_id}.nii.gz"

    pred_nii = nib.load(str(out_pred_dir / f"{case_id}.nii.gz"))
    pred = pred_nii.get_fdata().astype(np.uint8)
    ref = nib.load(str(ct_path))
    gt = nib.load(str(label_path)).get_fdata().astype(np.uint8)
    if pred.shape != gt.shape:
        print(f"  [skip] {case_id}: shape mismatch pred={pred.shape} gt={gt.shape}")
        return False

    overseg = ((pred == 1) & (gt == 0)).astype(np.uint8)
    underseg = ((pred == 0) & (gt == 1)).astype(np.uint8)

    fg_coords, fg_size = [], 0
    bg_coords, bg_size = [], 0
    if underseg.sum() > 0:
        coords, _, size = simulate_scribble_from_label(underseg, strategy=strategy)
        fg_coords, fg_size = coords, size
    if overseg.sum() > 0:
        coords, _, size = simulate_scribble_from_label(overseg, strategy=strategy)
        bg_coords, bg_size = coords, size

    if fg_size == 0 and bg_size == 0:
        print(f"  [skip] {case_id}: round-0 prediction already perfect, no error to correct")
        return False

    # Official round decision rule (interactive_loop.py lines 259-262): fp<=fn -> add FG, else BG.
    # Here fp=bg_size (overseg, "too much predicted"), fn=fg_size (underseg, "missed lesion").
    new_case_id = f"{case_id}{case_suffix}"
    shape = gt.shape
    if correction_mode == "fg":
        if fg_size == 0:
            print(f"  [skip] {case_id}: no undersegmentation available for forced FG correction")
            return False
        fg_heatmap = gaussian_heatmap_sigma0(fg_coords, shape)
        bg_heatmap = np.zeros(shape, dtype=np.float32)
        chosen = "FG (forced underseg correction)"
    elif correction_mode == "bg":
        if bg_size == 0:
            print(f"  [skip] {case_id}: no oversegmentation available for forced BG correction")
            return False
        fg_heatmap = np.zeros(shape, dtype=np.float32)
        bg_heatmap = gaussian_heatmap_sigma0(bg_coords, shape)
        chosen = "BG (forced overseg correction)"
    elif bg_size <= fg_size:
        fg_heatmap = gaussian_heatmap_sigma0(fg_coords, shape)
        bg_heatmap = np.zeros(shape, dtype=np.float32)
        chosen = "FG (underseg correction)"
    else:
        fg_heatmap = np.zeros(shape, dtype=np.float32)
        bg_heatmap = gaussian_heatmap_sigma0(bg_coords, shape)
        chosen = "BG (overseg correction)"

    for suffix, src in ((0, ct_path), (1, pet_path)):
        dst = out_dir / "imagesTr" / f"{new_case_id}_{suffix:04d}.nii.gz"
        if not dst.exists():
            dst.symlink_to(src.resolve())
    nib.save(nib.Nifti1Image(fg_heatmap, ref.affine, ref.header),
              str(out_dir / "imagesTr" / f"{new_case_id}_0002.nii.gz"))
    nib.save(nib.Nifti1Image(bg_heatmap, ref.affine, ref.header),
              str(out_dir / "imagesTr" / f"{new_case_id}_0003.nii.gz"))
    label_dst = out_dir / "labelsTr" / f"{new_case_id}.nii.gz"
    if not label_dst.exists():
        label_dst.symlink_to(label_path.resolve())

    print(f"  [{case_id}] strategy={strategy} chosen={chosen} "
          f"fg_scribble_vox={fg_size} bg_scribble_vox={bg_size}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_fold", type=int, default=0, choices=[0, 1])
    ap.add_argument("--checkpoint_name", type=str, default="checkpoint_final.pth")
    ap.add_argument("--n_cases", type=int, default=200)
    ap.add_argument("--case_pool_fold", type=int, default=None, choices=[0, 1],
                     help="ADDED 2026-08-10 for fold_0's clean retrain: source the case pool from "
                          "this fold's OWN validation split (genuinely held-out for that fold's "
                          "checkpoint) instead of the fixed scribble_train_pool JSON. The clean "
                          "cross-fold design: checkpoint_fold=1 (fold_1's checkpoint has real "
                          "held-out-quality errors on ITS OWN val), case_pool_fold=1 (source pool "
                          "= fold_1's val, 322 cases), target_fold=0 (add results to fold_0's train "
                          "-- safe, since fold_1's val cases are ordinary fold_0 training cases by "
                          "construction of the fold partition). Default (None) preserves the "
                          "original scribble_train_pool behavior unchanged.")
    ap.add_argument("--target_fold", type=int, default=None, choices=[0, 1],
                     help="Which fold's train split receives the generated _r1 cases. Defaults to "
                          "--checkpoint_fold (original behavior) if not set.")
    ap.add_argument("--correction_mode", choices=("official", "fg", "bg"), default="official",
                    help="official follows the challenge's dominant-error rule; fg/bg force that "
                         "correction type when the corresponding error exists. Forced BG examples "
                         "are useful when an official-policy generation batch contains no BG cases.")
    ap.add_argument("--case_suffix", type=str, default="_r1",
                    help="suffix for generated pseudo-case IDs; use a distinct value such as "
                         "_r1bg when adding a forced correction set")
    ap.add_argument("--out_root", type=str, default=str(RAW_ROOT))
    ap.add_argument("--update_splits", action="store_true",
                     help="write the new _r1 case IDs into splits_final.json's train split. Off by "
                          "default so test/scratch runs (--out_root pointing elsewhere) can't "
                          "accidentally pollute the real splits file.")
    args = ap.parse_args()
    if not args.case_suffix.startswith("_") or not args.case_suffix.replace("_", "").isalnum():
        raise ValueError("--case_suffix must start with '_' and contain only letters, digits, '_'")

    out_dir = Path(args.out_root)
    (out_dir / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out_dir / "labelsTr").mkdir(parents=True, exist_ok=True)

    predictor = _eval08.build_predictor(args.checkpoint_fold, args.checkpoint_name)
    target_fold = args.target_fold if args.target_fold is not None else args.checkpoint_fold

    if args.case_pool_fold is not None:
        # Clean cross-fold design (see --case_pool_fold help above): source pool = case_pool_fold's
        # OWN validation split -- genuinely held-out for THAT fold's checkpoint, so real errors, not
        # already-seen-during-training ones. Read fresh from the authoritative splits file, not the
        # fixed fold_0-specific scribble_train_pool JSON.
        splits_now = json.loads(SPLITS_PATH.read_text())
        scribble_pool = sorted(splits_now[args.case_pool_fold]["val"])
        chosen_cases = scribble_pool[: args.n_cases]
        print(f"Generating round-1 scribble training data for {len(chosen_cases)} cases "
              f"(from fold_{args.case_pool_fold}'s own {len(scribble_pool)}-case validation split -- "
              f"genuinely held-out for fold_{args.case_pool_fold}'s checkpoint -- "
              f"using fold_{args.checkpoint_fold}/{args.checkpoint_name}, adding results to "
              f"fold_{target_fold}'s train split)")
    else:
        holdout_split = json.loads(HOLDOUT_SPLIT_PATH.read_text())
        scribble_pool = sorted(holdout_split["scribble_train_pool"])
        chosen_cases = scribble_pool[: args.n_cases]
        print(f"Generating round-1 scribble training data for {len(chosen_cases)} cases "
              f"(from the {len(scribble_pool)}-case scribble_train_pool -- real fold_{args.checkpoint_fold} "
              f"held-out cases set aside for this purpose, see {HOLDOUT_SPLIT_PATH.name} -- "
              f"using {args.checkpoint_name})")

    # Single batched round-0 inference call for ALL chosen cases -- pays the multiprocessing
    # cold-import cost once instead of once per case (see module docstring).
    in_dir = SCRATCH_ROOT / "in"
    out_pred_dir = SCRATCH_ROOT / "pred"
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_pred_dir.iterdir():
        if stale.is_file() or stale.is_symlink():
            stale.unlink()
    print(f"Preparing batched round-0 input for {len(chosen_cases)} cases...")
    prepare_batch_input(chosen_cases, in_dir)
    print("Running batched round-0 sliding-window inference (this is the slow, one-time GPU step)...")
    predictor.predict_from_files(str(in_dir), str(out_pred_dir), save_probabilities=False,
                                  overwrite=True, num_processes_preprocessing=2,
                                  num_processes_segmentation_export=2)
    print("Batched round-0 inference done. Post-processing scribbles per case (CPU only)...")

    new_case_ids = []
    n_success = 0
    for i, case_id in enumerate(chosen_cases):
        strategy = STRATEGIES[i % 3]
        try:
            ok = make_round1_case(case_id, out_pred_dir, out_dir, strategy,
                                  correction_mode=args.correction_mode,
                                  case_suffix=args.case_suffix)
            if ok:
                n_success += 1
                new_case_ids.append(f"{case_id}{args.case_suffix}")
        except Exception as e:
            print(f"  [error] {case_id}: {e}")
        if (i + 1) % 10 == 0:
            print(f"  progress: {i+1}/{len(chosen_cases)}, {n_success} round-1 cases created so far")

    print(f"\nDone: {n_success}/{len(chosen_cases)} round-1 pseudo-cases created.")

    # Add the new "_r1" cases to the TARGET fold's train split in the AUTHORITATIVE splits file
    # (never val, never independently held out -- they share ground truth/imagery with their parent
    # case). Parents stay in "val"/"train" wherever they already were, untouched (nnU-Net's
    # dataloader only samples exactly the IDs listed, so a parent case that happens to sit in some
    # OTHER fold's val split remains genuinely unsampled by that fold).
    #
    # GENERALIZED 2026-08-10 (was previously only checked when checkpoint_fold==1 -- an
    # under-principled asymmetry from when this script only supported same-fold generation for
    # fold_0 and cross-fold reuse for fold_1). The real invariant that must ALWAYS hold, regardless
    # of which fold's checkpoint generated the data or which fold's val the case pool came from: no
    # pseudo-case's parent may be in the TARGET fold's own validation split, since that's the fold
    # whose train set is about to be augmented. This is what actually prevents held-out contamination
    # -- checked unconditionally now, not gated on which fold happened to be the checkpoint.
    if args.update_splits:
        splits = json.loads(SPLITS_PATH.read_text())
        parents = set(chosen_cases)
        target_val = set(splits[target_fold]["val"])
        leaked = parents & target_val
        if leaked:
            raise RuntimeError(
                f"Leakage guard failed: {len(leaked)} pseudo-case parent(s) are in fold_{target_fold}'s "
                f"own validation split -- refusing to add their _r1 siblings to fold_{target_fold}'s "
                f"train. First few: {sorted(leaked)[:5]}"
            )
        splits[target_fold]["train"] = sorted(
            set(splits[target_fold]["train"]) | set(new_case_ids)
        )
        SPLITS_PATH.write_text(json.dumps(splits, indent=2))
        SPLITS_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = SPLITS_BACKUP_DIR / f"splits_final.before_fold{target_fold}_{args.case_suffix.lstrip('_')}.{stamp}.json"
        backup_path.write_text(json.dumps(splits, indent=2))
        print(f"Updated {SPLITS_PATH} (backup: {backup_path}): added {len(new_case_ids)} cases to "
              f"fold_{target_fold}'s train split.")
    else:
        print("--update_splits not set: splits_final.json left untouched (pass --update_splits "
              "once you're ready to actually use these cases for training).")
    print("NOTE: nnUNet_preprocessed needs to be regenerated/extended to include these new cases "
          "before they can be used in training (run nnUNetv2_plan_and_preprocess or the project's "
          "own 05_prepare_finetune_dataset.py-equivalent for just the new case IDs).")


if __name__ == "__main__":
    main()
