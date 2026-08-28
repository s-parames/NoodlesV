#!/usr/bin/env python
"""Purpose: build the real nnU-Net raw dataset for the T2.2 fine-tune (fold_0 warm-start + fold_1
from scratch, ADR-008) and preprocess it with the SAME plan (patch size, spacing, architecture) the
shipped fold_0 checkpoint was trained with, so its weights load cleanly for warm-starting.

Gap this fixes: our downloaded raw dataset (data/raw/PSMA-FDG-PET-CT-Lesions_v2) only has 2 real
per-case image channels (CT, PET) -- confirmed by reading its dataset.json (which is also mislabeled,
{"0": "CT", "1": "CT"}, and named "Combined"/AutoPET III, not what the V checkpoint expects). The
checkpoint's own dataset.json (external/autoPETV/nnunet-baseline/.../dataset.json) has 4 channels:
CT, PET, FG-scribble-heatmap, BG-scribble-heatmap. The scribble channels aren't static files anywhere
in our data -- the official baseline's own utils.py (save_click_heatmaps) generates them at
INFERENCE time from that round's scribble points, and presumably did the same at their training
time. For round-0 (the case every one of the 6 interactive steps' first prediction is scored on,
and the case both training runs need to see explicitly per ADR-001) FG/BG are simply all-zero.

What this script does:
1. Builds /ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune -- symlinks CT/PET/label files
   from data/raw (no copying, saves ~143GB), generates real all-zero FG/BG NIfTI files (compress to
   near-nothing via gzip) matching each case's own grid exactly (same size/spacing/origin/direction
   -- copied from the CT image, not assumed).
2. Writes a corrected dataset.json (4 channels, matching the checkpoint's channel_names/labels).
3. Copies splits_final.json as-is -- already verified (2026-07-20) to exactly match the checkpoint's
   own training log (1288 train / 323 val for fold_0), so this is not a new split, it's the same one.
4. Copies the CHECKPOINT'S plans.json (patch [112,160,128], spacing [3.0,2.04,2.04], 6-stage
   PlainConvUNet) into the new dataset's preprocessed folder, renamed to the new dataset. This is
   deliberate: letting nnU-Net auto-derive a fresh plan for Dataset999 risks a slightly different
   patch/spacing choice, which would make the checkpoint's weights architecturally incompatible --
   defeats the entire warm-start point (ADR-001). Both fold_0 and fold_1 use this same plan, which
   also keeps the 2-fold ensemble's outputs directly comparable/averageable.
5. Runs nnUNetv2_extract_fingerprint (needed regardless of the copied plan -- intensity stats feed
   normalization) then nnUNetv2_preprocess, writing the ~300-450GB preprocessed cache to the
   pod's DISPOSABLE disk (/ephemeral_nnunet), never /workspace -- see CLAUDE.md.

Run modes: `--n_cases N` preprocesses only the first N cases (smoke test the whole pipeline --
symlinks, zero-heatmap generation, plan copy, fingerprint, preprocess -- before committing to the
full 1611-case run, which is long and not worth restarting over a path bug found late). Omit for
the real full run.

Prerequisites: 07_extract_and_verify_dataset.sh (session_01, raw data present), checkpoint present
(external/autoPETV/nnunet-baseline, session_01 script 02).
Run from: repo root, with .venv activated:
    source .venv/bin/activate
    python scripts/session_02_baseline_segmentation/05_prepare_finetune_dataset.py --n_cases 5   # smoke test first
    python scripts/session_02_baseline_segmentation/05_prepare_finetune_dataset.py                # full run
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_SRC = REPO_ROOT / "data/raw/PSMA-FDG-PET-CT-Lesions_v2"
CHECKPOINT_DATASET_JSON = (
    REPO_ROOT
    / "external/autoPETV/nnunet-baseline/nnUNet_results/Dataset998_AutoPETV/"
    "nnUNetTrainer__nnUNetPlans__3d_fullres/dataset.json"
)
CHECKPOINT_PLANS_JSON = (
    REPO_ROOT
    / "external/autoPETV/nnunet-baseline/nnUNet_results/Dataset998_AutoPETV/"
    "nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json"
)

EPHEMERAL_ROOT = Path("/ephemeral_nnunet")
DATASET_NAME = "Dataset999_AutoPETVFinetune"
NNUNET_RAW = EPHEMERAL_ROOT / "nnUNet_raw"
NNUNET_PREPROCESSED = EPHEMERAL_ROOT / "nnUNet_preprocessed"
RAW_DATASET_DIR = NNUNET_RAW / DATASET_NAME


def build_raw_dataset(n_cases: int | None):
    images_tr = RAW_DATASET_DIR / "imagesTr"
    labels_tr = RAW_DATASET_DIR / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    src_images = RAW_SRC / "imagesTr"
    src_labels = RAW_SRC / "labelsTr"
    case_ids = sorted({p.name.split("_000")[0] for p in src_images.glob("*_0000.nii.gz")})
    if n_cases is not None:
        case_ids = case_ids[:n_cases]
    print(f"Building raw dataset for {len(case_ids)} case(s) -> {RAW_DATASET_DIR}")

    for i, cid in enumerate(case_ids):
        ct_src = src_images / f"{cid}_0000.nii.gz"
        pet_src = src_images / f"{cid}_0001.nii.gz"
        lbl_src = src_labels / f"{cid}.nii.gz"
        assert ct_src.exists() and pet_src.exists() and lbl_src.exists(), f"missing source file(s) for {cid}"

        for src, dst_name in ((ct_src, "_0000"), (pet_src, "_0001")):
            dst = images_tr / f"{cid}{dst_name}.nii.gz"
            if not dst.exists():
                dst.symlink_to(src.resolve())
        lbl_dst = labels_tr / f"{cid}.nii.gz"
        if not lbl_dst.exists():
            lbl_dst.symlink_to(lbl_src.resolve())

        for ch_name, dst_name in (("FG", "_0002"), ("BG", "_0003")):
            dst = images_tr / f"{cid}{dst_name}.nii.gz"
            if dst.exists():
                continue
            ref = sitk.ReadImage(str(ct_src))
            zeros = sitk.Image(ref.GetSize(), sitk.sitkFloat32)
            zeros.CopyInformation(ref)
            sitk.WriteImage(zeros, str(dst), useCompression=True)

        if (i + 1) % 100 == 0 or i == len(case_ids) - 1:
            print(f"  [{i + 1}/{len(case_ids)}] {cid}")

    checkpoint_dj = json.loads(CHECKPOINT_DATASET_JSON.read_text())
    checkpoint_dj["numTraining"] = len(case_ids)
    checkpoint_dj["name"] = "AutoPETVFinetune"
    (RAW_DATASET_DIR / "dataset.json").write_text(json.dumps(checkpoint_dj, indent=4))

    splits = json.loads((RAW_SRC / "splits_final.json").read_text())
    case_id_set = set(case_ids)
    if n_cases is not None:
        splits = [
            {"train": [c for c in f["train"] if c in case_id_set],
             "val": [c for c in f["val"] if c in case_id_set]}
            for f in splits
        ]
    (RAW_DATASET_DIR / "splits_final.json").write_text(json.dumps(splits, indent=2))

    print(f"Raw dataset ready: {len(case_ids)} cases, dataset.json + splits_final.json written.")
    return case_ids


def install_checkpoint_plans():
    preprocessed_dir = NNUNET_PREPROCESSED / DATASET_NAME
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    plans = json.loads(CHECKPOINT_PLANS_JSON.read_text())
    plans["dataset_name"] = DATASET_NAME
    (preprocessed_dir / "nnUNetPlans.json").write_text(json.dumps(plans, indent=4))
    shutil.copy(RAW_DATASET_DIR / "dataset.json", preprocessed_dir / "dataset.json")
    print(f"Installed checkpoint's plan (patch {plans['configurations']['3d_fullres']['patch_size']}) "
          f"-> {preprocessed_dir / 'nnUNetPlans.json'}")


def run_nnunet_preprocessing(n_processes: int):
    import os
    env = os.environ.copy()
    env["nnUNet_raw"] = str(NNUNET_RAW)
    env["nnUNet_preprocessed"] = str(NNUNET_PREPROCESSED)
    env["nnUNet_results"] = str(NNUNET_PREPROCESSED / "results_unused")

    dataset_id = "999"
    print(f"\nExtracting fingerprint for dataset {dataset_id}...")
    subprocess.run(
        ["nnUNetv2_extract_fingerprint", "-d", dataset_id, "-np", str(n_processes)],
        env=env, check=True, cwd=str(REPO_ROOT),
    )
    print(f"\nPreprocessing dataset {dataset_id} (3d_fullres, using the checkpoint's plan)...")
    subprocess.run(
        ["nnUNetv2_preprocess", "-d", dataset_id, "-plans_name", "nnUNetPlans",
         "-c", "3d_fullres", "-np", str(n_processes)],
        env=env, check=True, cwd=str(REPO_ROOT),
    )
    print("\nPreprocessing complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cases", type=int, default=None, help="smoke-test with only the first N cases")
    ap.add_argument("--n_processes", type=int, default=8)
    args = ap.parse_args()

    EPHEMERAL_ROOT.mkdir(parents=True, exist_ok=True)
    build_raw_dataset(args.n_cases)
    install_checkpoint_plans()
    run_nnunet_preprocessing(args.n_processes)
