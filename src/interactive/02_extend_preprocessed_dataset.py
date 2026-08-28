#!/usr/bin/env python
"""Purpose: T3.1 continued -- regenerate nnUNet_preprocessed to include the 182 new round-1
scribble pseudo-cases ("{case_id}_r1") that 01_generate_scribble_training_data.py wrote directly
into nnUNet_raw's imagesTr/labelsTr (confirmed: imagesTr now has 1793 unique case IDs, up from the
original 1611).

Why a full re-preprocess, not an incremental add: checked nnU-Net v2's own preprocessing code
directly (nnunetv2/preprocessing/preprocessors/default_preprocessor.py's DefaultPreprocessor.run) --
it unconditionally does `if isdir(output_directory): shutil.rmtree(output_directory)` before
reprocessing, and discovers cases by scanning nnUNet_raw's imagesTr folder directly (dataset.json
has no "dataset" key in our format, so get_filenames_of_train_images_and_targets falls back to
directory scanning) -- there is no supported incremental/partial preprocessing path in this
version. This matches exactly the same two-command pattern
05_prepare_finetune_dataset.py's run_nnunet_preprocessing() already used for the original 1611-case
build (nnUNetv2_extract_fingerprint then nnUNetv2_preprocess), just re-run now that imagesTr has
grown to 1793 cases -- not a new/different preprocessing procedure.

Disk check done before running this (see docs/03_nnunet_training_playbook.md, CLAUDE.md): the
existing preprocessed cache is ~124GB for 1611 cases; `/`'s disposable disk had 74GB free.
DefaultPreprocessor.run() deletes the existing 3d_fullres output directory BEFORE writing the new
one, so at the point new data starts writing, ~124GB has already been freed back into the pool --
comfortable headroom for the ~134GB (proportionally larger) rebuild.

Run from repo root, with .venv activated. Needs a lot of CPU (preprocessing is CPU-bound, no GPU
needed) -- safe to run even if a GPU job is active, but check df -h / during a long run per
CLAUDE.md:
    source .venv/bin/activate
    python scripts/session_03_interactive_model/02_extend_preprocessed_dataset.py
"""
import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path("/workspace/AutoPETV")
EPHEMERAL_ROOT = Path("/ephemeral_nnunet")
DATASET_NAME = "Dataset999_AutoPETVFinetune"
NNUNET_RAW = EPHEMERAL_ROOT / "nnUNet_raw"
NNUNET_PREPROCESSED = EPHEMERAL_ROOT / "nnUNet_preprocessed"
RAW_DATASET_DIR = NNUNET_RAW / DATASET_NAME


def update_dataset_json_case_count():
    """numTraining isn't actually used by nnU-Net's own case-discovery (it scans imagesTr
    directly), but keeping it accurate matters for anyone/anything else reading this file."""
    images_tr = RAW_DATASET_DIR / "imagesTr"
    case_ids = sorted({p.name.split("_000")[0] for p in images_tr.glob("*_0000.nii.gz")})
    for path in (RAW_DATASET_DIR / "dataset.json", NNUNET_PREPROCESSED / DATASET_NAME / "dataset.json"):
        dj = json.loads(path.read_text())
        old = dj.get("numTraining")
        dj["numTraining"] = len(case_ids)
        path.write_text(json.dumps(dj, indent=4))
        print(f"Updated {path}: numTraining {old} -> {len(case_ids)}")
    return case_ids


def run_nnunet_preprocessing(n_processes: int):
    env = os.environ.copy()
    env["nnUNet_raw"] = str(NNUNET_RAW)
    env["nnUNet_preprocessed"] = str(NNUNET_PREPROCESSED)
    env["nnUNet_results"] = str(NNUNET_PREPROCESSED / "results_unused")

    dataset_id = "999"
    print(f"\nRe-extracting fingerprint for dataset {dataset_id} (now {NNUNET_RAW / DATASET_NAME}/"
          f"imagesTr case count -- intensity stats feed normalization, patch/spacing plan is "
          f"unaffected since it stays the checkpoint's own copied plan)...")
    subprocess.run(
        ["nnUNetv2_extract_fingerprint", "-d", dataset_id, "-np", str(n_processes)],
        env=env, check=True, cwd=str(REPO_ROOT),
    )
    print(f"\nRe-preprocessing dataset {dataset_id} (3d_fullres, checkpoint's plan) -- this WIPES "
          f"and rebuilds the full preprocessed cache for ALL cases currently in imagesTr, not just "
          f"the new ones (no incremental preprocessing path exists in this nnU-Net version)...")
    subprocess.run(
        ["nnUNetv2_preprocess", "-d", dataset_id, "-plans_name", "nnUNetPlans",
         "-c", "3d_fullres", "-np", str(n_processes)],
        env=env, check=True, cwd=str(REPO_ROOT),
    )
    print("\nPreprocessing complete.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_processes", type=int, default=8)
    args = ap.parse_args()

    case_ids = update_dataset_json_case_count()
    print(f"Raw dataset now has {len(case_ids)} total cases (imagesTr scan).")
    run_nnunet_preprocessing(args.n_processes)
