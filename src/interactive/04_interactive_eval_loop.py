#!/usr/bin/env python
"""Purpose: T3.x -- the real, end-to-end 6-round interactive evaluation loop (1 zero-scribble round
+ 5 corrective rounds), run against the OFFICIAL protocol on fold_0's genuinely-held-out
`interactive_eval_pool` (123 cases -- never used for training the segmenter, and never used to
generate the scribble-augmented training data either; see data/derived/
fold0_interactive_holdout_split.json and 01_generate_scribble_training_data.py's module docstring
for how that pool was carved out and why it's safe to use here).

This answers the user's own question directly: how many correction rounds does this model need,
how long does each round take, and (via the official AUC-Dice/AUC-DMM formula) how does interaction-
efficiency look, not just final-round quality.

Protocol, matching external/autoPETV/interactive/interactive_loop.py exactly (same scribble-
simulation import, same official decision rule), reimplemented as a project-native, in-process
predictor loop instead of that reference's subprocess-per-round container-shell-out -- this avoids
paying nnU-Net's multiprocessing cold-import cost (docs/03_nnunet_training_playbook.md SS1) once per
CASE per ROUND; here it's paid once per ROUND, batched across every case in the pool, matching the
exact batching fix already validated in 01_generate_scribble_training_data.py:
  - Round 0: all-zero scribble channels (no correction yet).
  - Rounds 1-5: for each case, from the PREVIOUS round's own prediction, compute
    overseg=(pred==1)&(gt==0) and underseg=(pred==0)&(gt==1), simulate ONE new scribble via the
    official simulate_scribbles.simulate_scribble_from_label (strategy rotates centerline/random/
    boundary across cases, 1/3 each, matching the official distribution), and accumulate it into a
    running per-case CUMULATIVE scribble set (matching interactive_loop.py's own accumulation
    behavior -- each round's scribble is ADDED to all prior rounds' scribbles, not a replacement;
    confirmed directly by reading its `data["tumor"] += scribbles_fg` accumulation pattern). If a
    case's prediction is already fully correct (no over- or under-segmentation left), no new
    scribble is added that round -- consistent with the official reference's own skip logic.
  - Empty-GT cases are NOT special-cased separately (a deliberate deviation from
    interactive_loop.py's own "if empty_gt: reuse previous dice" shortcut, which skips generating
    any correction for them): the same overseg/underseg logic naturally handles them correctly --
    underseg is always empty (no GT foreground to miss), but overseg (false-positive foreground on
    a truly lesion-free case) is a real, correctable error our loop still lets the model fix via a
    background scribble. This is arguably MORE correct than the official reference implementation,
    not a shortcut -- worth noting explicitly rather than silently deviating.

Metrics: official DSC and DMM (f1) per case per round via this project's own validated
`eval_harness.py` (wrapping metrics.py's MetricEvaluator, same as every other eval script in this
project) -- NOT interactive_loop.py's own simplified inline dice_score()/detection_matching_metric()
placeholder (the latter is literally `return 0.0`, a stub in the reference repo, not usable).
Per-case AUC-Dice/AUC-DMM computed via trapezoidal rule over the 6 rounds (np.trapz, matching the
official reference's own AUC computation exactly), only for cases with a defined (non-empty-GT)
DSC in every round -- cases excluded from AUC-Dice for this reason are counted and reported, not
silently dropped.

Timing: reports batched per-round throughput (total batch wall time / n_cases) -- efficient for
computing statistics over the whole pool, but NOT representative of the real container's per-round
latency. CORRECTED 2026-07-29: this script used to also run a standalone --timing_probe_cases
single-case probe here, but it called predict_from_files for one case at a time, which measured
~300s/case -- almost entirely nnU-Net's own multiprocessing-worker-spawn cold-import tax (paid on
EVERY predict_from_files call, not per case; docs/03_nnunet_training_playbook.md SS1), not real
per-case inference cost. The real submission container never calls predict_from_files at all (it
uses predict_single_npy_array, no worker spawn -- see 01_container_predict.py). That probe has been
REMOVED from this script (--timing_probe_cases now defaults to 0 / is a no-op) and replaced by
scripts/session_04_inference_backend/02_container_latency_probe.py, which measures latency using
the actual container code path and is the number that should be cited in the paper for "how long
does a round take" -- see scripts/session_04_inference_backend/01_container_predict.py's own
docstring for that constraint.

Run from repo root, with .venv activated. Needs a GPU, and must NOT run concurrently with any
training job (confirmed unsafe on this GPU tier, docs/03_nnunet_training_playbook.md SS1):
    source .venv/bin/activate
    python scripts/session_03_interactive_model/04_interactive_eval_loop.py [--n_cases N]
"""
import argparse
import json
import shutil
import sys
import time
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
_eval10 = import_module("10_ensemble_eval")
from simulate_scribbles import simulate_scribble_from_label
from eval_harness import evaluate_directory

REPO_ROOT = Path("/workspace/AutoPETV")
RAW_ROOT = Path("/ephemeral_nnunet/nnUNet_raw/Dataset999_AutoPETVFinetune")
HOLDOUT_SPLIT_PATH = REPO_ROOT / "data/derived/fold0_interactive_holdout_split.json"
SPLITS_PATH = Path("/ephemeral_nnunet/nnUNet_preprocessed/Dataset999_AutoPETVFinetune/splits_final.json")
SCRATCH_ROOT = Path("/ephemeral_nnunet/interactive_eval_scratch")
RESULTS_ROOT = REPO_ROOT / "docs/paper"

STRATEGIES = ["centerline", "random", "boundary"]  # official 3 strategies, 1/3 each across cases
N_ROUNDS = 6  # round 0 (zero-scribble) + 5 corrective rounds, matching the official protocol


def gaussian_heatmap_sigma0(coords_xyz, shape):
    """sigma=0 is a literal no-op for gaussian_filter -- matches the baseline's own actual
    inference-time convention (save_click_heatmaps), kept as a function for parity/clarity with
    01_generate_scribble_training_data.py rather than skipping the call entirely."""
    heatmap = np.zeros(shape, dtype=np.float32)
    for x, y, z in coords_xyz:
        if 0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]:
            heatmap[x, y, z] = 1.0
    return gaussian_filter(heatmap, sigma=0)


def write_case_inputs(case_id, in_dir, fg_coords_cum, bg_coords_cum, shape, ref_img):
    ct_path = RAW_ROOT / "imagesTr" / f"{case_id}_0000.nii.gz"
    pet_path = RAW_ROOT / "imagesTr" / f"{case_id}_0001.nii.gz"
    for suffix, src in ((0, ct_path), (1, pet_path)):
        dst = in_dir / f"{case_id}_{suffix:04d}.nii.gz"
        if not dst.exists():
            dst.symlink_to(src.resolve())
    fg_heatmap = (gaussian_heatmap_sigma0(fg_coords_cum, shape) if fg_coords_cum
                  else np.zeros(shape, dtype=np.float32))
    bg_heatmap = (gaussian_heatmap_sigma0(bg_coords_cum, shape) if bg_coords_cum
                  else np.zeros(shape, dtype=np.float32))
    nib.save(nib.Nifti1Image(fg_heatmap, ref_img.affine, ref_img.header),
              str(in_dir / f"{case_id}_0002.nii.gz"))
    nib.save(nib.Nifti1Image(bg_heatmap, ref_img.affine, ref_img.header),
              str(in_dir / f"{case_id}_0003.nii.gz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("single", "ensemble"), default="single",
                    help="evaluate one fold or the native fold_0+fold_1 logit ensemble")
    ap.add_argument("--eval_fold", type=int, choices=(0, 1), default=0,
                    help="reserved validation split to evaluate; fold 0 uses its separately reserved "
                         "123-case interactive pool, fold 1 uses splits_final.json's validation set")
    ap.add_argument("--n_cases", type=int, default=None,
                     help="limit to first N reserved cases (default: full selected pool)")
    ap.add_argument("--lesion_positive_only", action="store_true",
                    help="before applying --n_cases, retain only cases whose ground-truth lesion "
                         "mask is non-empty; useful for small checkpoint-selection probes where "
                         "an alphabetical prefix may otherwise be dominated by empty-GT cases")
    ap.add_argument("--checkpoint_name", type=str, default="checkpoint_final.pth")
    ap.add_argument("--case_ids_file", type=Path, default=None,
                    help="optional newline-separated case IDs overriding the reserved split; useful "
                         "for matched cross-checks with another fold's model")
    ap.add_argument("--timing_probe_cases", type=int, default=0,
                     help="DEPRECATED, defaults to 0 (off): the predict_from_files-based single-"
                          "case probe this used to run measures multiprocessing-spawn overhead, not "
                          "real per-case latency -- see module docstring. Use "
                          "scripts/session_04_inference_backend/02_container_latency_probe.py "
                          "instead, which uses the real container's predict_single_npy_array path.")
    args = ap.parse_args()

    if args.case_ids_file:
        pool = [x.strip() for x in args.case_ids_file.read_text().splitlines() if x.strip()]
        pool_source = str(args.case_ids_file)
    elif args.eval_fold == 0:
        holdout_split = json.loads(HOLDOUT_SPLIT_PATH.read_text())
        pool = sorted(holdout_split["interactive_eval_pool"])
        pool_source = str(HOLDOUT_SPLIT_PATH)
    else:
        splits = json.loads(SPLITS_PATH.read_text())
        pool = sorted(splits[args.eval_fold]["val"])
        pool_source = f"{SPLITS_PATH}: fold_{args.eval_fold}.val"
    if args.lesion_positive_only:
        positive_pool = []
        for case_id in pool:
            gt = np.asanyarray(nib.load(str(RAW_ROOT / "labelsTr" / f"{case_id}.nii.gz")).dataobj)
            if np.any(gt > 0):
                positive_pool.append(case_id)
        print(f"Lesion-positive filter retained {len(positive_pool)}/{len(pool)} cases.")
        pool = positive_pool
    if args.n_cases:
        pool = pool[: args.n_cases]
    checkpoint_label = (Path(args.checkpoint_name).stem if args.model == "single" else "fold0_final_fold1_final")
    run_label = f"{args.model}_fold{args.eval_fold}_{checkpoint_label}_{len(pool)}cases"
    results_dir = RESULTS_ROOT / f"interactive_eval_results_{run_label}"
    run_scratch = SCRATCH_ROOT / run_label
    print(f"Running {N_ROUNDS}-round {args.model} interactive eval on {len(pool)} cases from "
          f"{pool_source}; results={results_dir}")
    if args.model == "ensemble" and args.eval_fold == 1:
        print("METHODOLOGICAL CAVEAT: fold_0 trained on fold_1's validation cases; ensemble metrics "
              "on this split are optimistically biased and are directional, not fully blind.")

    results_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "single":
        predictor = _eval08.build_predictor(fold=args.eval_fold,
                                            checkpoint_name=args.checkpoint_name)
        checkpoint_metadata = {f"fold_{args.eval_fold}": args.checkpoint_name}
    else:
        predictor = _eval10.build_ensemble_predictor()
        checkpoint_metadata = {f"fold_{k}": v for k, v in _eval10.FOLD_CHECKPOINTS.items()}

    # A run label owns this scratch subtree. Clean it at launch so stale cases or snapshots cannot
    # contaminate inference counts or timing while leaving all other experiments untouched.
    if run_scratch.exists():
        shutil.rmtree(run_scratch)
    in_dir = run_scratch / "in"
    pred_dir = run_scratch / "pred"
    gt_dir = run_scratch / "gt"
    for d in (in_dir, pred_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    for case_id in pool:
        gt_dst = gt_dir / f"{case_id}.nii.gz"
        if not gt_dst.exists():
            gt_dst.symlink_to((RAW_ROOT / "labelsTr" / f"{case_id}.nii.gz").resolve())

    fg_coords_cum = {c: [] for c in pool}
    bg_coords_cum = {c: [] for c in pool}
    gt_cache, ref_cache = {}, {}
    per_case_round_scores = {c: [] for c in pool}
    round_summaries = []

    for rnd in range(N_ROUNDS):
        print(f"\n=== Round {rnd}/{N_ROUNDS - 1} ===", flush=True)
        t0 = time.time()
        for case_id in pool:
            if case_id not in gt_cache:
                gt_cache[case_id] = nib.load(
                    str(RAW_ROOT / "labelsTr" / f"{case_id}.nii.gz")).get_fdata().astype(np.uint8)
                ref_cache[case_id] = nib.load(str(RAW_ROOT / "imagesTr" / f"{case_id}_0000.nii.gz"))
            write_case_inputs(case_id, in_dir, fg_coords_cum[case_id], bg_coords_cum[case_id],
                               gt_cache[case_id].shape, ref_cache[case_id])
        t_prep = time.time()

        predictor.predict_from_files(str(in_dir), str(pred_dir), save_probabilities=False,
                                      overwrite=True, num_processes_preprocessing=2,
                                      num_processes_segmentation_export=2)
        t_infer = time.time()

        results, aggregate = evaluate_directory(pred_dir, gt_dir, pool)
        for r in results:
            per_case_round_scores[r.case_id].append(
                {"round": rnd, "dsc": r.dsc, "f1": r.f1, "tp": r.tp, "fp": r.fp, "fn": r.fn})

        total_s = t_infer - t0
        round_summaries.append({
            "round": rnd, "n_cases": len(pool),
            "prep_s": t_prep - t0, "infer_s": t_infer - t_prep, "total_s": total_s,
            "batched_per_case_s": total_s / len(pool),
            "official_dsc": aggregate["dsc"], "official_dmm": aggregate["f1_aggregated"],
        })
        print(f"Round {rnd}: prep={t_prep - t0:.1f}s infer={t_infer - t_prep:.1f}s "
              f"total={total_s:.1f}s ({total_s / len(pool):.2f}s/case batched) "
              f"official DSC={aggregate['dsc']:.4f} official DMM={aggregate['f1_aggregated']:.4f}",
              flush=True)

        if rnd < N_ROUNDS - 1:
            n_new_scribbles = 0
            for i, case_id in enumerate(pool):
                strategy = STRATEGIES[i % 3]
                pred_path = pred_dir / f"{case_id}.nii.gz"
                if not pred_path.exists():
                    continue
                pred = nib.load(str(pred_path)).get_fdata().astype(np.uint8)
                gt = gt_cache[case_id]
                if pred.shape != gt.shape:
                    continue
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
                    continue  # already correct this round, nothing to add
                if bg_size <= fg_size:
                    fg_coords_cum[case_id].extend(fg_coords)
                else:
                    bg_coords_cum[case_id].extend(bg_coords)
                n_new_scribbles += 1
            print(f"  added a new corrective scribble to {n_new_scribbles}/{len(pool)} cases "
                  f"for round {rnd + 1}", flush=True)

        # Save progress after every round so a crash/interrupt doesn't lose completed rounds.
        (results_dir / "per_case_round_scores.json").write_text(
            json.dumps(per_case_round_scores, indent=2))
        (results_dir / "round_summaries.json").write_text(json.dumps(round_summaries, indent=2))

    # --- Per-case AUC-Dice / AUC-DMM (trapezoidal over rounds 0..5, matching the official reference)
    auc_results = {}
    n_excluded_undefined_dsc = 0
    for case_id, records in per_case_round_scores.items():
        records = sorted(records, key=lambda r: r["round"])
        dsc_vals = [r["dsc"] for r in records]
        f1_vals = [r["f1"] for r in records]
        rounds = np.array([r["round"] for r in records], dtype=float)
        if any(v is None for v in dsc_vals) or any(v is None for v in f1_vals):
            n_excluded_undefined_dsc += 1
            continue
        auc_dice = float(np.trapz(np.array(dsc_vals, dtype=float), rounds))
        auc_dmm = float(np.trapz(np.array(f1_vals, dtype=float), rounds))
        auc_results[case_id] = {"auc_dice": auc_dice, "auc_dmm": auc_dmm}

    if auc_results:
        mean_auc_dice = float(np.mean([v["auc_dice"] for v in auc_results.values()]))
        mean_auc_dmm = float(np.mean([v["auc_dmm"] for v in auc_results.values()]))
    else:
        mean_auc_dice = mean_auc_dmm = None

    print(f"\n=== AUC summary over {len(auc_results)}/{len(pool)} cases "
          f"({n_excluded_undefined_dsc} excluded: undefined DSC in at least one round, i.e. "
          f"empty-GT case) ===")
    print(f"Mean per-case AUC-Dice (raw trapezoidal, official formula's actual units -- NOT "
          f"normalized to [0,1], matching interactive_loop.py's own np.trapz convention exactly): "
          f"{mean_auc_dice}")
    print(f"Mean per-case AUC-DMM (raw trapezoidal, same convention): {mean_auc_dmm}")
    # This /(N_ROUNDS-1) division is OUR OWN convenience rescaling for readability (so the number
    # sits in [0,1] like a per-round-average score) -- it is NOT part of the official ranking
    # formula itself, which per research/01_challenge_facts.md SS1.5 uses the raw, unnormalized
    # trapezoidal AUC-Dice/AUC-DMM directly. Labeled explicitly to avoid the two being confused
    # later when reporting numbers for the paper.
    normalized_convenience_score = ((0.5 * mean_auc_dice + 0.5 * mean_auc_dmm) / (N_ROUNDS - 1)
                                     if mean_auc_dice is not None else None)
    print(f"[NOT the official formula -- our own 0-1 rescaling for readability] "
          f"(0.5*AUC-Dice + 0.5*AUC-DMM) / {N_ROUNDS - 1} rounds: {normalized_convenience_score}")

    (results_dir / "auc_results.json").write_text(json.dumps(auc_results, indent=2))
    (results_dir / "summary.json").write_text(json.dumps({
        "model": args.model, "eval_fold": args.eval_fold,
        "pool_source": pool_source, "checkpoints": checkpoint_metadata,
        "ensemble_split_bias_caveat": (args.model == "ensemble" and args.eval_fold == 1),
        "n_cases": len(pool), "n_auc_cases": len(auc_results),
        "n_excluded_undefined_dsc": n_excluded_undefined_dsc,
        "mean_auc_dice_raw": mean_auc_dice, "mean_auc_dmm_raw": mean_auc_dmm,
        "normalized_score_0to1_convenience_metric_NOT_official": normalized_convenience_score,
        "round_summaries": round_summaries,
    }, indent=2))

    # --- rounds-to-near-perfect (>=0.9 DSC), among cases with a defined DSC throughout
    threshold = 0.9
    rounds_to_near_perfect = []
    for case_id in auc_results:
        dsc_by_round = {r["round"]: r["dsc"] for r in per_case_round_scores[case_id]}
        hit = next((rnd for rnd in range(N_ROUNDS) if dsc_by_round[rnd] >= threshold), None)
        rounds_to_near_perfect.append(hit)
    n_never = sum(1 for h in rounds_to_near_perfect if h is None)
    hits = [h for h in rounds_to_near_perfect if h is not None]
    print(f"\nRounds to reach DSC>={threshold}: {len(hits)}/{len(auc_results)} cases reached it "
          f"({n_never} never did within {N_ROUNDS} rounds). "
          f"Median round-to-threshold among those that did: "
          f"{float(np.median(hits)) if hits else None}")
    (results_dir / "rounds_to_near_perfect.json").write_text(json.dumps({
        "threshold": threshold, "n_cases": len(auc_results), "n_reached": len(hits),
        "n_never_reached": n_never,
        "median_round_to_threshold": float(np.median(hits)) if hits else None,
        "per_case_round_reached": {cid: h for cid, h in zip(auc_results.keys(), rounds_to_near_perfect)},
    }, indent=2))

    # --- standalone single-case timing probe (warm predictor, isolated one-case-at-a-time calls)
    if args.timing_probe_cases > 0:
        probe_cases = pool[: args.timing_probe_cases]
        probe_in = run_scratch / "timing_probe_in"
        probe_out = run_scratch / "timing_probe_out"
        probe_in.mkdir(exist_ok=True)
        probe_out.mkdir(exist_ok=True)
        probe_times = []
        for case_id in probe_cases:
            for f in probe_in.glob("*"):
                f.unlink()
            for suffix in (0, 1, 2, 3):
                src = RAW_ROOT / "imagesTr" / f"{case_id}_{suffix:04d}.nii.gz"
                if src.exists():
                    (probe_in / f"{case_id}_{suffix:04d}.nii.gz").symlink_to(src.resolve())
            t0 = time.time()
            predictor.predict_from_files(str(probe_in), str(probe_out), save_probabilities=False,
                                          overwrite=True, num_processes_preprocessing=1,
                                          num_processes_segmentation_export=1)
            probe_times.append(time.time() - t0)
        print(f"\nSingle-case latency probe (warm predictor, {len(probe_times)} cases): "
              f"mean={np.mean(probe_times):.1f}s, min={np.min(probe_times):.1f}s, "
              f"max={np.max(probe_times):.1f}s -- EXCLUDES the real container's own model-load-"
              f"from-disk cost, which is paid fresh every round in the actual submission (no "
              f"persistent state between rounds).")
        (results_dir / "single_case_latency_probe.json").write_text(json.dumps({
            "cases": probe_cases, "times_s": probe_times,
            "mean_s": float(np.mean(probe_times)), "min_s": float(np.min(probe_times)),
            "max_s": float(np.max(probe_times)),
            "note": "warm predictor already loaded; excludes real container model-load cost",
        }, indent=2))

    print(f"\nAll results written to {results_dir}")


if __name__ == "__main__":
    main()
