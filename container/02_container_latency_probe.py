#!/usr/bin/env python
"""Purpose: measure the REAL per-round interactive-loop latency the way the actual submission
container would experience it -- i.e. using `01_container_predict.py`'s own `build_predictor()` +
`predict_one_case()` (nnUNetPredictor.predict_single_npy_array, no multiprocessing worker spawn),
NOT `predict_from_files` (the batched, multiprocessing-worker-spawning API used everywhere else in
this project for efficient large-N research evaluation).

Why this distinction matters, concretely: a single-case timing probe built around
`predict_from_files` (an earlier version of
scripts/session_03_interactive_model/04_interactive_eval_loop.py did exactly this) measured
~300-320s per case -- but that number is an artifact of `predict_from_files` spawning brand-new
multiprocessing worker processes on every call, each paying this pod's own slow-MooseFS-import cold-
start tax (docs/03_nnunet_training_playbook.md SS1, ~296s measured directly there for the exact same
import chain) REGARDLESS of case count. It is not a measurement of real per-case inference cost --
it is almost entirely multiprocessing-spawn overhead. The real submission container never calls
predict_from_files at all (confirmed: 01_container_predict.py uses predict_single_npy_array, a
single-process call with no worker spawn), so that number would have been a badly misleading
headline "how long does one round take" claim for the paper. This script measures the honest
quantity instead.

Also matches the official contract's real cost structure: "no persistent storage between rounds"
(session_04_inference_backend/01_container_predict.py's own docstring, ADR-003) means the real
submission container reloads its model from scratch on EVERY interactive round, not just once per
case -- so the realistic per-round latency is model-load time + preprocessing + single-case
inference, not just inference alone. Both are measured and reported separately, plus their sum.

Run from repo root, with .venv activated. Needs a GPU, must not run concurrently with training:
    source .venv/bin/activate
    python scripts/session_04_inference_backend/02_container_latency_probe.py --n_cases 5
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/AutoPETV")
sys.path.insert(0, "/workspace/AutoPETV/scripts/session_02_baseline_segmentation")
sys.path.insert(0, "/workspace/AutoPETV/scripts/session_03_interactive_model")

import numpy as np
import SimpleITK as sitk

from importlib import import_module
_predict = import_module("01_container_predict")

REPO_ROOT = Path("/workspace/AutoPETV")
RAW_ROOT = Path("/ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune")
HOLDOUT_SPLIT_PATH = REPO_ROOT / "data/derived/fold0_interactive_holdout_split.json"
RESULTS_PATH = REPO_ROOT / "docs/paper/interactive_eval_results/container_latency_probe.json"


def nii_to_mha(nii_path: Path, mha_path: Path):
    img = sitk.ReadImage(str(nii_path))
    sitk.WriteImage(img, str(mha_path), True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cases", type=int, default=5)
    args = ap.parse_args()

    holdout_split = json.loads(HOLDOUT_SPLIT_PATH.read_text())
    pool = sorted(holdout_split["interactive_eval_pool"])[: args.n_cases]

    print(f"Timing model load (build_predictor(), the real cold-start cost paid every round "
          f"since the container is stateless between rounds)...")
    t0 = time.time()
    predictor = _predict.build_predictor()
    model_load_s = time.time() - t0
    print(f"Model load: {model_load_s:.2f}s")

    tmp_dir = Path(tempfile.mkdtemp(prefix="container_latency_probe_"))
    empty_clicks = tmp_dir / "lesion-clicks.json"
    empty_clicks.write_text(json.dumps({"points": []}))

    inference_times = []
    try:
        for case_id in pool:
            ct_mha = tmp_dir / f"{case_id}_ct.mha"
            pet_mha = tmp_dir / f"{case_id}_pet.mha"
            out_mha = tmp_dir / f"{case_id}_out.mha"
            nii_to_mha(RAW_ROOT / "imagesTr" / f"{case_id}_0000.nii.gz", ct_mha)
            nii_to_mha(RAW_ROOT / "imagesTr" / f"{case_id}_0001.nii.gz", pet_mha)

            t0 = time.time()
            _predict.predict_one_case(predictor, ct_mha, pet_mha, empty_clicks, out_mha, tmp_dir)
            dt = time.time() - t0
            inference_times.append(dt)
            print(f"  {case_id}: {dt:.2f}s (single-case, warm predictor, real predict_single_npy_array path)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    mean_inf = float(np.mean(inference_times))
    result = {
        "model_load_s": model_load_s,
        "per_case_inference_s": inference_times,
        "mean_inference_s": mean_inf,
        "min_inference_s": float(np.min(inference_times)),
        "max_inference_s": float(np.max(inference_times)),
        "realistic_first_round_latency_s": model_load_s + mean_inf,
        "note": ("Real container reloads the model fresh every round (no persistent state between "
                 "rounds, per the official I/O contract) -- so EVERY round pays close to "
                 "model_load_s + inference_s, not just the first one. This uses "
                 "predict_single_npy_array, the same code path as the actual submission container "
                 "(01_container_predict.py), not the batched predict_from_files API used elsewhere "
                 "in this project for efficient large-N research evaluation."),
    }
    print(f"\nModel load: {model_load_s:.2f}s")
    print(f"Mean single-case inference (warm predictor): {mean_inf:.2f}s "
          f"(min={result['min_inference_s']:.2f}s, max={result['max_inference_s']:.2f}s)")
    print(f"Realistic per-round latency (model load + inference, paid every round): "
          f"{result['realistic_first_round_latency_s']:.2f}s")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
