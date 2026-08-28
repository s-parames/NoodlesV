#!/usr/bin/env python
"""Purpose: resample the organ pseudo-labels (data/derived/organ_pseudolabels/*.npz, full-resolution,
on the ORIGINAL CT grid) onto the exact same voxel grid nnU-Net's own preprocessor produced for each
case (05_prepare_finetune_dataset.py) -- same crop bounding box, same target spacing -- so the
custom trainer can concatenate them onto nnU-Net's `seg` array and have nnU-Net's own augmentation
pipeline (rotation/mirroring/elastic-deform) apply identically to both. This is the alternative to
re-deriving a matching crop/resample independently and hoping it agrees with what nnU-Net did: we
read the crop bounding box nnU-Net actually used straight from its own saved per-case properties
(`<case>.pkl`, key `bbox_used_for_cropping`) and target shape straight from its own saved seg array
(`<case>_seg.b2nd`), so alignment is exact by construction, not by coincidence.

Prerequisites: 05_prepare_finetune_dataset.py must have finished preprocessing a case (its .pkl and
_seg.b2nd must exist) before this script can process it. Safe to run while 05 is still working
through later cases -- only processes cases whose preprocessing is already done, skips the rest
(re-run after 05 finishes to pick up the remainder).
Run from: repo root, with .venv activated:
    source .venv/bin/activate
    python scripts/session_02_baseline_segmentation/06_resample_organ_labels_for_finetune.py
"""
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape

try:
    import blosc2
except ImportError:
    blosc2 = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PSEUDOLABEL_DIR = REPO_ROOT / "data/derived/organ_pseudolabels"
PREPROCESSED_DIR = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune/nnUNetPlans_3d_fullres")
# Deliberately NOT inside PREPROCESSED_DIR: nnU-Net's own infer_dataset_class() scans that folder's
# file extensions and crashes if it sees anything but .b2nd/.pkl/.npy (AssertionError: "Found more
# than one file ending") -- breaks trainer init for ANY trainer using this preprocessed folder.
ORGANS_OUT_DIR = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune/nnUNetPlans_3d_fullres_organs")
PLANS_PATH = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune/nnUNetPlans.json")


def get_target_spacing():
    plans = json.loads(PLANS_PATH.read_text())
    return plans["configurations"]["3d_fullres"]["spacing"]


def resample_one_case(case_id: str, target_spacing):
    pkl_path = PREPROCESSED_DIR / f"{case_id}.pkl"
    seg_path = PREPROCESSED_DIR / f"{case_id}_seg.b2nd"
    out_path = ORGANS_OUT_DIR / f"{case_id}.b2nd"
    pseudolabel_path = PSEUDOLABEL_DIR / f"{case_id}.npz"

    if out_path.exists() or not pkl_path.exists() or not seg_path.exists():
        return "skip"
    if not pseudolabel_path.exists():
        return "no_pseudolabel"

    props = pickle.loads(pkl_path.read_bytes())
    bbox = props["bbox_used_for_cropping"]  # [[z0,z1],[y0,y1],[x0,x1]]
    current_spacing = props["spacing"]

    organs = np.load(pseudolabel_path)["organs"]  # (n_organs, Z, Y, X), matches shape_before_cropping
    expected_shape = tuple(props["shape_before_cropping"])
    assert organs.shape[1:] == expected_shape, (
        f"{case_id}: organ pseudo-label shape {organs.shape[1:]} != "
        f"nnU-Net's shape_before_cropping {expected_shape} -- grid mismatch, do not proceed blindly"
    )

    cropped = organs[:, bbox[0][0]:bbox[0][1], bbox[1][0]:bbox[1][1], bbox[2][0]:bbox[2][1]]

    seg_arr = blosc2.open(urlpath=str(seg_path), mode="r")
    target_shape = seg_arr.shape[1:]  # (C, Z, Y, X) -> spatial shape

    resampled = resample_data_or_seg_to_shape(
        cropped.astype(np.float32), new_shape=target_shape,
        current_spacing=current_spacing, new_spacing=target_spacing,
        is_seg=True, order=1, order_z=0, force_separate_z=None,
    )
    resampled = (resampled > 0.5)

    # blosc2, not npz: npz can only be read by decompressing the WHOLE array, which measured at
    # 1.23s/case and was the dominant bottleneck in the first real training attempt (~724s/epoch,
    # ~12x slower than the shipped checkpoint's own ~60s/epoch). blosc2 supports lazy partial
    # (cropped) reads -- 0.074s/case for the same crop -- matching how nnU-Net stores its own
    # preprocessed data. See nnunet_organ_trainer.py's LazyConcatSeg.
    tmp_path = out_path.with_suffix(".b2nd.tmp")
    blosc2.asarray(np.ascontiguousarray(resampled), urlpath=str(tmp_path), mode="w")
    tmp_path.rename(out_path)
    return "ok"


def _worker(args):
    cid, target_spacing = args
    try:
        return cid, resample_one_case(cid, target_spacing)
    except Exception as e:
        return cid, f"error: {e}"


def main(n_workers: int = 12):
    assert blosc2 is not None, "blosc2 not installed -- should be present via nnunetv2's own dependency"
    ORGANS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    target_spacing = get_target_spacing()
    case_ids = sorted(p.stem for p in PREPROCESSED_DIR.glob("*.pkl"))
    print(f"{len(case_ids)} case(s) have finished nnU-Net preprocessing so far. "
          f"Resampling organ labels with {n_workers} workers...")

    counts = {"ok": 0, "skip": 0, "no_pseudolabel": 0}
    errors = []
    with Pool(n_workers) as pool:
        for i, (cid, result) in enumerate(pool.imap_unordered(_worker, [(c, target_spacing) for c in case_ids])):
            if isinstance(result, str) and result.startswith("error"):
                errors.append((cid, result))
                print(f"  ERROR on {cid}: {result}")
            else:
                counts[result] += 1
            if (i + 1) % 200 == 0 or i == len(case_ids) - 1:
                print(f"  [{i + 1}/{len(case_ids)}] ok={counts['ok']} skip={counts['skip']} "
                      f"no_pseudolabel={counts['no_pseudolabel']} error={len(errors)}")

    print(f"\nDone. {counts}, errors={len(errors)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_workers", type=int, default=12)
    args = ap.parse_args()
    main(args.n_workers)
