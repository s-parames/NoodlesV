#!/usr/bin/env python
"""Add the existing, fully preprocessed round-1 correction cases to fold 1 safely.

The correction cases were generated for fold 0 from parents in fold 0's held-out pool. All of
those parents are ordinary training cases for fold 1, so they can be reused without exposing any
fold-1 validation image or label. This script is deliberately assertion-heavy and idempotent.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


PREPROCESSED = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune")
SPLITS = PREPROCESSED / "splits_final.json"
BACKUP_DIR = Path("/workspace/AutoPETV/data/derived/split_backups")
CONFIG = PREPROCESSED / "nnUNetPlans_3d_fullres"
ORGAN_CONFIG = PREPROCESSED / "nnUNetPlans_3d_fullres_organs"


def main():
    splits = json.loads(SPLITS.read_text())
    round1 = sorted(case for case in splits[0]["train"] if case.endswith("_r1"))
    parents = {case[:-3] for case in round1}
    fold1_train = set(splits[1]["train"])
    fold1_val = set(splits[1]["val"])

    assert round1, "No existing round-1 correction cases found in fold 0 train"
    assert parents <= fold1_train, "At least one correction parent is not in fold 1 train"
    assert not parents & fold1_val, "Fold 1 validation leakage detected"
    assert not set(round1) & fold1_val, "A correction pseudo-case appears in fold 1 validation"

    required = (
        [(CONFIG, ".b2nd"), (CONFIG, "_seg.b2nd"), (CONFIG, ".pkl")]
        + [(ORGAN_CONFIG, ".b2nd")]
    )
    missing = [str(root / f"{case}{suffix}") for case in round1 for root, suffix in required
               if not (root / f"{case}{suffix}").is_file()]
    assert not missing, f"Missing {len(missing)} preprocessed artifacts; first: {missing[:3]}"

    before = set(splits[1]["train"])
    after = before | set(round1)
    if after == before:
        print(f"Fold 1 already contains all {len(round1)} correction cases; no change needed.")
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = BACKUP_DIR / f"splits_final.before_fold1_interactive.{stamp}.json"
    shutil.copy2(SPLITS, backup)
    splits[1]["train"] = sorted(after)
    SPLITS.write_text(json.dumps(splits, indent=2) + "\n")

    print(f"Added {len(after - before)} correction cases to fold 1 train ({len(before)} -> {len(after)}).")
    print(f"Fold 1 validation remains unchanged at {len(fold1_val)} cases.")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
