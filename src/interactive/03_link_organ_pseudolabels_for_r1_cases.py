#!/usr/bin/env python
"""Purpose: without this, the 182 new "{case_id}_r1" scribble pseudo-cases would silently lose
organ supervision. 06_resample_organ_labels_for_finetune.py looks up organ pseudo-labels by exact
case ID (data/derived/organ_pseudolabels/{case_id}.npz) -- there's no "{parent}_r1.npz" file for any
of them, so without this step every _r1 case would hit that script's "no_pseudolabel" branch (a
real, designed fallback -- the organ auxiliary loss is zero-weighted for cases missing a
pseudo-label, so training wouldn't break, it would just quietly drop organ supervision for ~10% of
the augmented dataset).

Since an "_r1" case shares the exact same CT/PET/GT anatomy as its parent (only the FG/BG scribble
channels differ -- confirmed directly in 01_generate_scribble_training_data.py, which symlinks
_0000/_0001/label straight from the parent), the parent's organ pseudo-label is equally valid for
the _r1 case. Symlinking (not copying) keeps this consistent with how the rest of this dataset
avoids duplicating large files.

Run from repo root, with .venv activated (no GPU/heavy deps needed, just os):
    python scripts/session_03_interactive_model/03_link_organ_pseudolabels_for_r1_cases.py
"""
import argparse
from pathlib import Path

REPO_ROOT = Path("/workspace/AutoPETV")
PSEUDOLABEL_DIR = REPO_ROOT / "data/derived/organ_pseudolabels"
RAW_ROOT = Path("/ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case_suffix", default="_r1",
                    help="pseudo-case suffix to link, for example _r1 or _r1bg")
    args = ap.parse_args()
    if not args.case_suffix.startswith("_"):
        raise ValueError("--case_suffix must start with '_'")
    r1_case_ids = sorted({
        p.name[:-len("_0000.nii.gz")]
        for p in (RAW_ROOT / "imagesTr").glob(f"*{args.case_suffix}_0000.nii.gz")
    })
    print(f"Found {len(r1_case_ids)} {args.case_suffix} cases in nnUNet_raw.")

    n_linked, n_already, n_missing_parent = 0, 0, 0
    for r1_id in r1_case_ids:
        assert r1_id.endswith(args.case_suffix)
        parent_id = r1_id[: -len(args.case_suffix)]
        parent_npz = PSEUDOLABEL_DIR / f"{parent_id}.npz"
        r1_npz = PSEUDOLABEL_DIR / f"{r1_id}.npz"
        if r1_npz.exists() or r1_npz.is_symlink():
            n_already += 1
            continue
        if not parent_npz.exists():
            n_missing_parent += 1
            print(f"  [no parent pseudolabel] {parent_id} (skipping {r1_id} -- consistent with the "
                  f"existing ~20-case organ-pseudolabel gap documented earlier this session)")
            continue
        r1_npz.symlink_to(parent_npz.resolve())
        n_linked += 1

    print(f"\nDone: {n_linked} new symlinks created, {n_already} already existed, "
          f"{n_missing_parent} skipped (parent has no pseudo-label).")


if __name__ == "__main__":
    main()
