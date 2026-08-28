#!/usr/bin/env python
"""Purpose: T2.1 -- reusable evaluation harness wrapping the official AutoPET V metrics.py
(external/autoPETV/metrics.py MetricEvaluator) correctly, for use both by one-off eval scripts
and by T2.2's training loop for periodic checkpoint validation. Not a script to run directly --
import it. Its correctness is validated by 03_validate_eval_harness.py, which must PASS before
this module is trusted anywhere else (test-driven, per explicit request for T2.1).

Gotcha this exists to avoid re-discovering (found 2026-07-16, see
scripts/session_02_baseline_segmentation/01_baseline_eval_sample.py's header for the original
discovery): MetricEvaluator.__call__(..., return_meta=True) merges
{**self.metrics[case_name], **self.meta}, and self.meta also has a "dsc" key (a list of pairwise
matched-lesion dice scores) that silently overwrites the real scalar case-level dsc
(self.metrics[case_name]["dsc"]) in the merged dict. This module never uses return_meta=True --
it reads self.metrics[case_name] and evaluator.meta separately and merges only the fields it
actually wants, keeping the correct scalar "dsc".

Prerequisites: external/autoPETV/metrics.py present (cloned in session 1, script 02).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

import nibabel as nib
import numpy as np

REPO_ROOT = Path("/workspace/AutoPETV")
if str(REPO_ROOT / "external" / "autoPETV") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "external" / "autoPETV"))
from metrics import MetricEvaluator  # noqa: E402


class CaseResult(NamedTuple):
    case_id: str
    dsc: Optional[float]
    f1: Optional[float]
    tp: int
    fp: int
    fn: int
    fpv: Optional[float]
    fnv: Optional[float]
    num_gt_instances: int
    num_pred_instances: int


def _clean(x) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    return float(x)


def evaluate_case(
    evaluator: MetricEvaluator,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    case_id: str,
    spacing=None,
    suv=None,
) -> CaseResult:
    """Evaluate one case, correctly avoiding the return_meta=True dsc-collision bug (see module
    docstring). Mutates `evaluator`'s internal state, matching metrics.py's own per-call design --
    call this repeatedly on the SAME evaluator instance if you want evaluator.aggregate() to work
    across the whole set afterward."""
    m = evaluator(prediction, ground_truth, case_id, spacing=spacing, suv=suv)
    meta = evaluator.meta
    return CaseResult(
        case_id=case_id,
        dsc=_clean(m["dsc"]),
        f1=_clean(m["f1"]),
        tp=int(m["tp"]),
        fp=int(m["fp"]),
        fn=int(m["fn"]),
        fpv=_clean(m.get("fpv")),
        fnv=_clean(m.get("fnv")),
        num_gt_instances=int(meta["num_gt_instances"]),
        num_pred_instances=int(meta["num_pred_instances"]),
    )


def evaluate_dataset(
    cases: Iterable[tuple],
    overlap_threshold: float = 0.1,
    connectivity: int = 18,
) -> tuple[list[CaseResult], dict]:
    """cases: iterable of (prediction, ground_truth, case_id, spacing) 4-tuples. `spacing` may be
    None per-case (fpv/fnv are skipped for that case, matching metrics.py's own behavior when
    spacing isn't passed). Returns (per_case_results, evaluator.aggregate() dict)."""
    evaluator = MetricEvaluator(overlap_threshold=overlap_threshold, connectivity=connectivity)
    results = [
        evaluate_case(evaluator, pred, gt, cid, spacing=spacing)
        for pred, gt, cid, spacing in cases
    ]
    return results, evaluator.aggregate()


def evaluate_case_files(
    evaluator: MetricEvaluator, pred_path: Path, gt_path: Path, case_id: str
) -> CaseResult:
    """File-based convenience wrapper: loads prediction/GT NIfTIs, uses the prediction's own
    header spacing (matches 01_baseline_eval_sample.py's existing pattern)."""
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.uint8)
    gt = gt_nii.get_fdata().astype(np.uint8)
    spacing = pred_nii.header.get_zooms()
    return evaluate_case(evaluator, pred, gt, case_id, spacing=spacing)


def evaluate_directory(
    pred_dir: Path,
    gt_dir: Path,
    case_ids: Iterable[str],
    overlap_threshold: float = 0.1,
    connectivity: int = 18,
    pred_suffix: str = ".nii.gz",
    gt_suffix: str = ".nii.gz",
) -> tuple[list[CaseResult], dict]:
    """Real-fold-evaluation entry point: pred_dir/{case_id}{pred_suffix} vs.
    gt_dir/{case_id}{gt_suffix} for every case_id. Single shared evaluator instance across all
    cases so aggregate() reflects the whole set."""
    evaluator = MetricEvaluator(overlap_threshold=overlap_threshold, connectivity=connectivity)
    results = []
    for case_id in case_ids:
        pred_path = Path(pred_dir) / f"{case_id}{pred_suffix}"
        gt_path = Path(gt_dir) / f"{case_id}{gt_suffix}"
        results.append(evaluate_case_files(evaluator, pred_path, gt_path, case_id))
    return results, evaluator.aggregate()
