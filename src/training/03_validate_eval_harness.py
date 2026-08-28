#!/usr/bin/env python
"""Purpose: T2.1 -- test-driven validation of eval_harness.py BEFORE trusting it anywhere else
(real fold evaluation, T2.2's training loop). Two layers of checks:

  1. Hand-derived expected TP/FP/FN/F1 against the official metrics.py's own built-in synthetic
     fixtures (case_low_iou, case_pure_fp, case_empty_gt, case_two_preds_one_gt) -- geometry worked
     out by hand from the circle centers/radii in metrics.py's own docstrings/comments (see this
     script's inline comments for the derivation). This is the actual correctness test: does the
     harness compute the same numbers a human would compute from the raw geometry.
  2. Regression check: for each fixture, call raw MetricEvaluator directly (no return_meta) and
     assert eval_harness.evaluate_case() reproduces every field exactly -- guards against the
     harness's own merge logic silently reintroducing the return_meta dsc-collision bug or any
     other divergence from the official evaluator.
  3. A real-file round trip: write two tiny synthetic NIfTI volumes to /tmp with known spacing,
     evaluate via evaluate_directory(), and check fpv/fnv (mL) come out as spacing-scaled volumes,
     not raw voxel counts -- this path isn't exercised by the in-memory fixtures above (metrics.py's
     own fixtures don't pass spacing).

Prerequisites: eval_harness.py, external/autoPETV/metrics.py.
Run from repo root, with .venv activated:
    source .venv/bin/activate
    python scripts/session_02_baseline_segmentation/03_validate_eval_harness.py
"""
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path("/workspace/AutoPETV")
sys.path.insert(0, str(REPO_ROOT / "external" / "autoPETV"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "session_02_baseline_segmentation"))
from metrics import MetricEvaluator, all_cases  # noqa: E402
import eval_harness as eh  # noqa: E402

N_CHECKS = 0
N_FAILS = 0


def check(label, cond, detail=""):
    global N_CHECKS, N_FAILS
    N_CHECKS += 1
    status = "PASS" if cond else "FAIL"
    if not cond:
        N_FAILS += 1
    print(f"  [{status}] {label}" + (f" -- {detail}" if detail and not cond else ""))
    return cond


# ---------------------------------------------------------------------------
# Layer 1: hand-derived expected TP/FP/FN per fixture (geometry from metrics.py)
# ---------------------------------------------------------------------------
# case_low_iou: GT1(30,30,r12) & pred1(30,30,r11) concentric -> high IoU, matched.
#               GT2(80,30,r10) & pred2(80,30,r9) concentric -> high IoU, matched.
#               GT3(55,90,r14) vs pred3(55,70,r8): center distance 20, r_sum=22 -- circles barely
#               overlap, comment says "IoU < 0.1" -- unmatched.
#               => TP=2 (GT1,GT2), FN=1 (GT3), FP=1 (pred3). F1 = 4/(4+1+1) = 0.6667
#
# case_pure_fp: GT1(40,40,r12)&pred1(40,40,r11) concentric, matched.
#               GT2(90,90,r10)&pred2(90,90,r9) concentric, matched.
#               GT3(55,90,r1) tiny dot, no pred anywhere near -- pure FN.
#               pred3(20,100,r8) -- pure FP, comment confirms "no GT overlap".
#               => TP=2, FN=1, FP=1. F1 = 0.6667 (same numbers, different cause than case_low_iou)
#
# case_empty_gt: GT empty (0 instances). pred has 1 circle -> FP.
#               => TP=0, FN=0 (0 gt instances - 0 tp = 0), FP=1. F1 undefined (tp+fn==0) -> None.
#               dsc undefined (gt.sum()==0) -> None.
#
# case_two_preds_one_gt: GT1(50,50,r18) large, GT2(100,90,r10).
#               predA(35,50,r10) & predB(65,50,r10) both overlap GT1 (comment confirms both >0.1
#               IoU) -- multi-assignment not punished, GT1 matched via either/both.
#               predC(100,90,r9) matches GT2.
#               matched_gt={1,2} (both), matched_pred={A,B,C} (all 3, since A and B both register
#               as matched to GT1). TP=2, FN=0, FP = 3 - 3 = 0. F1 = 1.0
EXPECTED = {
    "fdg_ukt_001": dict(tp=2, fp=1, fn=1, f1=4 / 6),  # case_low_iou
    "fdg_ukt_002": dict(tp=2, fp=1, fn=1, f1=4 / 6),  # case_pure_fp
    "psma_lmu_001": dict(tp=0, fp=1, fn=0, f1=None),  # case_empty_gt
    "psma_lmu_002": dict(tp=2, fp=0, fn=0, f1=1.0),  # case_two_preds_one_gt
}


def layer1_hand_derived():
    print("\n=== Layer 1: hand-derived expected TP/FP/FN/F1 vs. eval_harness ===")
    evaluator = MetricEvaluator(overlap_threshold=0.1, connectivity=18)
    for gt, pred, case_id in all_cases():
        exp = EXPECTED[case_id]
        r = eh.evaluate_case(evaluator, pred, gt, case_id)
        check(f"{case_id}: tp", r.tp == exp["tp"], f"got {r.tp}, expected {exp['tp']}")
        check(f"{case_id}: fp", r.fp == exp["fp"], f"got {r.fp}, expected {exp['fp']}")
        check(f"{case_id}: fn", r.fn == exp["fn"], f"got {r.fn}, expected {exp['fn']}")
        if exp["f1"] is None:
            check(f"{case_id}: f1 is None (undefined, empty GT)", r.f1 is None, f"got {r.f1}")
        else:
            check(
                f"{case_id}: f1",
                r.f1 is not None and abs(r.f1 - exp["f1"]) < 1e-6,
                f"got {r.f1}, expected {exp['f1']:.4f}",
            )


# ---------------------------------------------------------------------------
# Layer 2: regression check against raw MetricEvaluator (no return_meta)
# ---------------------------------------------------------------------------
def layer2_raw_regression():
    print("\n=== Layer 2: eval_harness output matches raw MetricEvaluator exactly ===")
    for gt, pred, case_id in all_cases():
        raw_eval = MetricEvaluator(overlap_threshold=0.1, connectivity=18)
        m = raw_eval(pred, gt, case_id)
        meta = raw_eval.meta

        harness_eval = MetricEvaluator(overlap_threshold=0.1, connectivity=18)
        r = eh.evaluate_case(harness_eval, pred, gt, case_id)

        def eq(a, b):
            if a is None or (isinstance(a, float) and np.isnan(a)):
                return b is None
            return abs(a - b) < 1e-9

        check(f"{case_id}: dsc matches raw", eq(m["dsc"], r.dsc), f"raw={m['dsc']} harness={r.dsc}")
        check(f"{case_id}: f1 matches raw", eq(m["f1"], r.f1), f"raw={m['f1']} harness={r.f1}")
        check(f"{case_id}: tp/fp/fn match raw", (m["tp"], m["fp"], m["fn"]) == (r.tp, r.fp, r.fn))
        check(
            f"{case_id}: num_gt/pred_instances match raw",
            (meta["num_gt_instances"], meta["num_pred_instances"]) == (r.num_gt_instances, r.num_pred_instances),
        )
        # The actual bug this whole harness exists to dodge: confirm harness dsc is NOT the
        # (list-valued) return_meta "dsc" that would silently overwrite the scalar.
        check(
            f"{case_id}: harness dsc is scalar, not meta's pairwise-dsc list",
            not isinstance(r.dsc, list),
            f"got {type(r.dsc)}",
        )


# ---------------------------------------------------------------------------
# Layer 3: real-file round trip with spacing -> fpv/fnv in mL
# ---------------------------------------------------------------------------
def make_sphere(shape, center, radius):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (
        (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius**2
    ).astype(np.uint8)


def layer3_file_roundtrip():
    print("\n=== Layer 3: real-file round trip (NIfTI + spacing -> fpv/fnv in mL) ===")
    shape = (64, 64, 64)
    spacing = (2.0, 2.0, 2.0)  # mm, isotropic -> 8 mm^3/voxel = 0.008 mL/voxel

    # One pure-FP sphere, no GT overlap at all -> fpv should equal that sphere's volume in mL.
    gt = np.zeros(shape, dtype=np.uint8)
    pred = make_sphere(shape, (16, 16, 16), 6)
    pred_voxels = int(pred.sum())
    expected_fpv_mL = pred_voxels * np.prod(spacing) / 1000

    affine = np.diag(list(spacing) + [1.0])
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        gt_path = tmpdir / "case001.nii.gz"
        pred_path = tmpdir / "case001.nii.gz"
        gt_dir, pred_dir = tmpdir / "gt", tmpdir / "pred"
        gt_dir.mkdir()
        pred_dir.mkdir()
        nib.save(nib.Nifti1Image(gt, affine), str(gt_dir / "case001.nii.gz"))
        nib.save(nib.Nifti1Image(pred, affine), str(pred_dir / "case001.nii.gz"))

        results, agg = eh.evaluate_directory(pred_dir, gt_dir, ["case001"])
        r = results[0]
        check(
            "fpv_mL matches spacing-scaled voxel count",
            r.fpv is not None and abs(r.fpv - expected_fpv_mL) < 1e-6,
            f"got {r.fpv}, expected {expected_fpv_mL:.4f}",
        )
        check("empty-GT case: tp=0", r.tp == 0)
        check("empty-GT case: fp=1 (one unmatched pred sphere)", r.fp == 1)
        check("empty-GT case: dsc is None (nan)", r.dsc is None)
        check("aggregate() runs without error on this 1-case set", "f1_aggregated" in agg, str(agg))


# ---------------------------------------------------------------------------
# Layer 4: reproduce 01_baseline_eval_sample.py's already-saved real-data results exactly, using
# the new harness against the leftover predictions it left in /tmp (scratch, may not always exist
# -- skipped gracefully if not found, since it's a bonus cross-check, not the core correctness
# proof, which is layers 1-3).
# ---------------------------------------------------------------------------
def layer4_reproduce_baseline_sample():
    print("\n=== Layer 4: reproduce 01_baseline_eval_sample.py's saved real-data results ===")
    results_json = REPO_ROOT / "scripts/session_02_baseline_segmentation/_baseline_eval_sample_results.json"
    pred_dir = Path("/tmp/baseline_eval_sample/output")
    gt_dir = REPO_ROOT / "data/raw/PSMA-FDG-PET-CT-Lesions_v2/labelsTr"
    if not results_json.exists() or not pred_dir.exists():
        print("  [SKIP] leftover /tmp predictions or saved results not found -- not a failure, "
              "just nothing to cross-check against right now.")
        return

    import json

    saved = json.loads(results_json.read_text())
    case_ids = [row["case_id"] for row in saved["per_case"]]
    results, agg = eh.evaluate_directory(pred_dir, gt_dir, case_ids)
    by_id = {r.case_id: r for r in results}

    for row in saved["per_case"]:
        r = by_id[row["case_id"]]
        cid_short = row["case_id"][:30]
        check(f"{cid_short}: tp/fp/fn match saved", (r.tp, r.fp, r.fn) == (row["tp"], row["fp"], row["fn"]))
        saved_dsc = row["dsc"]
        dsc_ok = (r.dsc is None and saved_dsc is None) or (
            r.dsc is not None and saved_dsc is not None and abs(r.dsc - saved_dsc) < 1e-3
        )
        check(f"{cid_short}: dsc matches saved", dsc_ok, f"got {r.dsc}, saved {saved_dsc}")

    check(
        "aggregate dsc matches saved (within 1e-3)",
        abs(agg["dsc"] - saved["aggregate"]["dsc"]) < 1e-3,
        f"got {agg['dsc']}, saved {saved['aggregate']['dsc']}",
    )
    check(
        "aggregate f1 matches saved (within 1e-3)",
        abs(agg["f1_aggregated"] - saved["aggregate"]["f1_aggregated"]) < 1e-3,
        f"got {agg['f1_aggregated']}, saved {saved['aggregate']['f1_aggregated']}",
    )


if __name__ == "__main__":
    layer1_hand_derived()
    layer2_raw_regression()
    layer3_file_roundtrip()
    layer4_reproduce_baseline_sample()
    print(f"\n{N_CHECKS - N_FAILS}/{N_CHECKS} checks passed.")
    if N_FAILS == 0:
        print("=== EVAL HARNESS VALIDATION: PASS -- safe to use eval_harness.py elsewhere. ===")
    else:
        print(f"=== EVAL HARNESS VALIDATION: FAIL ({N_FAILS} check(s)) -- do NOT trust eval_harness.py yet. ===")
        sys.exit(1)
