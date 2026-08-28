#!/usr/bin/env python
"""Purpose: Generate organ pseudo-labels (via TotalSegmentator) for the training set — the data-prep
step organ-supervision multi-task training (ADR-005 §5, the #1-2 ranked SOTA lever) needs before
real training can use it.

REVISED 2026-07-15 (still Session 1): originally scoped to a 120-case proof-of-concept subsample
(proportional FDG/PSMA split), which was enough to validate the architecture (scripts 15/16) but
not enough to give Session 2's real fine-tune the literature-evidenced organ-supervision benefit —
that was measured with organ labels across the FULL training set, not a 7% sample. Extended to
cover ALL 1,611 cases, run continuously on this A4500 dev pod (~$0.25/hr) in parallel with A100
fine-tuning once that pod is up, rather than blocking the fine-tune on label generation or paying
for a code optimization (~6% faster, ~$1-2 saved on a multi-day run — not worth the engineering
risk at this margin, per the 2026-07-15 discussion in ADR-005 §6.2/§6.3). At the measured
~2.9 min/case this is ~78 hours (~3.25 days) for the full dataset — a genuinely multi-day job,
left running unattended and resumable rather than something to wait on.

REVISED 2026-07-16 (Session 2, mid-run at 205/1611): the case order was plain dataset order --
`sorted(fdg) + sorted(psma)` -- which meant all 1,014 FDG cases would finish (~2+ more days) before
a single PSMA case was even started. That's a real problem for the candidate-graph prototype
(branch experiment/lesion-candidate-graph, ADR-006) actively consuming these pseudo-labels for
training data right now: it needs both tracers and a spread of disease-density patterns available
as early as possible, not an FDG-only prefix. Replaced with `strategic_case_order()`: interleaves
FDG/PSMA case-by-case, and within each tracer's stream, round-robins through 5 lesion-count buckets
(empty/low/medium/high/extreme, from `_dataset_stats.json`) so the completed set stays
representative of the full dataset's diversity at every prefix length, not just its most common
pattern. Fully resumable exactly as before (process_case's skip-if-exists check is unchanged) --
restarting with this new order does not redo the 205 cases already done, it only changes what gets
picked next. Stopped and restarted for this change (verified the in-flight case at stop time wrote
a complete, loadable .npz -- no corruption from the interrupt).

REVISED 2026-07-16 (same session, ~296/1611 done): parallelized to N_WORKERS=2 (see the constant's
own comment for the empirical validation behind that specific number -- 2 was tested and works
cleanly, higher counts were tested and either OOM the 20GB GPU or net no real speedup). Also added a
per-case subprocess timeout (CASE_TIMEOUT_S): live testing this same evening found TotalSegmentator
can hang on process exit for an hour+ after already finishing and writing all its output -- the
timeout converts that hang into a clean, auto-retried failure instead of a silently stuck worker
slot, which matters specifically because this run is meant to proceed unattended overnight with
neither the user nor the agent watching it. Also switched the final write to a temp-path +
atomic-rename (`np.savez_compressed` to a `.tmp` path, then `Path.rename`) -- if a worker were ever
killed mid-write (e.g. pod restart), the skip-if-exists check on resume could otherwise see a
partial file at the real output path and treat corrupt data as "done" forever; the temp+rename
pattern makes that failure mode structurally impossible instead of just unlikely.

Organ set covers the UNION of the DKFZ AutoPET III winner's confirmed FDG and PSMA organ lists
(research/03_petct_seg_sota.md §3.4): FDG adds brain/lungs/colon; PSMA adds gallbladder; both share
bladder, spleen, liver, heart, kidneys, duodenum, prostate, small_bowel, esophagus, pancreas.
Left/right-paired organs (kidney, lung lobes) are merged into one binary channel per organ.

Prerequisites: 11_install_totalsegmentator.sh, 13_fix_cupy_nvrtc_dependency.sh (not strictly
required for TotalSegmentator itself since we run CPU-resampling-safe either way, but keeps the
environment consistent), 07_extract_and_verify_dataset.sh.

Run from: repo root, with .venv activated:
    source .venv/bin/activate
    python scripts/session_01_infra_and_data/14_generate_organ_pseudolabels.py

Resumable: skips cases that already have a saved .npz output, so it's safe to re-run after an
interruption (e.g. pod restart) without redoing finished cases.

Produces: data/derived/organ_pseudolabels/<case_id>.npz — one boolean array per case, shape
(N_ORGANS, D, H, W) matching the case's CT geometry exactly (confirmed by script 12's alignment
check), plus a companion organs.json listing the channel order.
"""
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "PSMA-FDG-PET-CT-Lesions_v2"
IMAGES_DIR = DATA_DIR / "imagesTr"
OUT_DIR = REPO_ROOT / "data" / "derived" / "organ_pseudolabels"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Union of DKFZ's confirmed FDG + PSMA organ lists (research/03 §3.4). Paired organs merged L+R.
ORGAN_FILES = {
    "brain": ["brain.nii.gz"],
    "lung": ["lung_upper_lobe_left.nii.gz", "lung_lower_lobe_left.nii.gz",
              "lung_upper_lobe_right.nii.gz", "lung_middle_lobe_right.nii.gz", "lung_lower_lobe_right.nii.gz"],
    "colon": ["colon.nii.gz"],
    "bladder": ["urinary_bladder.nii.gz"],
    "spleen": ["spleen.nii.gz"],
    "liver": ["liver.nii.gz"],
    "heart": ["heart.nii.gz"],
    "kidney": ["kidney_left.nii.gz", "kidney_right.nii.gz"],
    "duodenum": ["duodenum.nii.gz"],
    "prostate": ["prostate.nii.gz"],
    "small_bowel": ["small_bowel.nii.gz"],
    "esophagus": ["esophagus.nii.gz"],
    "pancreas": ["pancreas.nii.gz"],
    "gallbladder": ["gallbladder.nii.gz"],
}
ORGAN_NAMES = list(ORGAN_FILES.keys())

with open(OUT_DIR / "organs.json", "w") as f:
    json.dump(ORGAN_NAMES, f, indent=2)


def pick_subsample(n_fdg=None, n_psma=None, seed=42):
    """n_fdg/n_psma=None means "all of them" — full-dataset mode (see module docstring). Kept the
    proportional-sampling signature for the original 120-case proof-of-concept run, still usable by
    passing explicit counts. Superseded as main()'s default case order by strategic_case_order()
    (2026-07-16 revision) — kept for explicit-subsample use, not currently called by main()."""
    random.seed(seed)
    all_ct = sorted(IMAGES_DIR.glob("*_0000.nii.gz"))
    fdg = [c for c in all_ct if c.name.startswith("fdg_")]
    psma = [c for c in all_ct if c.name.startswith("psma_")]
    if n_fdg is None and n_psma is None:
        return fdg + psma
    n_fdg = len(fdg) if n_fdg is None else n_fdg
    n_psma = len(psma) if n_psma is None else n_psma
    return random.sample(fdg, min(n_fdg, len(fdg))) + random.sample(psma, min(n_psma, len(psma)))


def _lesion_bucket(n_lesions):
    if n_lesions == 0:
        return "empty"
    if n_lesions <= 5:
        return "low"
    if n_lesions <= 20:
        return "medium"
    if n_lesions <= 100:
        return "high"
    return "extreme"


def _bucket_round_robin(case_ids_with_bucket, seed):
    """Round-robins through lesion-density buckets so a prefix of the returned order stays diverse
    across empty/low/medium/high/extreme, instead of exhausting one bucket before touching another."""
    groups = {}
    for case_id, b in case_ids_with_bucket:
        groups.setdefault(b, []).append(case_id)
    rng = random.Random(seed)
    for b in groups:
        rng.shuffle(groups[b])
    queues = list(groups.values())
    order = []
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    return order


def strategic_case_order(seed=42):
    """Interleaves FDG/PSMA case-by-case (not all-FDG-then-all-PSMA), and within each tracer's
    stream, round-robins through lesion-count buckets (empty/low/medium/high/extreme) -- so at any
    point mid-run, the completed set is representative of the full dataset's tracer and disease-
    density diversity, not dominated by whatever the sort order happened to front-load. Falls back
    to pick_subsample()'s plain order if _dataset_stats.json isn't available (shouldn't happen in
    this repo layout, but don't hard-crash a multi-day job over a missing stats file)."""
    stats_path = REPO_ROOT / "scripts" / "session_01_infra_and_data" / "_dataset_stats.json"
    all_ct = {p.name.replace("_0000.nii.gz", ""): p for p in IMAGES_DIR.glob("*_0000.nii.gz")}
    if not stats_path.exists():
        return pick_subsample()

    stats = json.loads(stats_path.read_text())
    fdg_bucketed = [(c["case_id"], _lesion_bucket(c["n_lesions"])) for c in stats
                     if c["tracer"] == "FDG" and c["case_id"] in all_ct]
    psma_bucketed = [(c["case_id"], _lesion_bucket(c["n_lesions"])) for c in stats
                      if c["tracer"] == "PSMA" and c["case_id"] in all_ct]
    fdg_order = _bucket_round_robin(fdg_bucketed, seed)
    psma_order = _bucket_round_robin(psma_bucketed, seed + 1)

    interleaved, i, j = [], 0, 0
    while i < len(fdg_order) or j < len(psma_order):
        if i < len(fdg_order):
            interleaved.append(all_ct[fdg_order[i]]); i += 1
        if j < len(psma_order):
            interleaved.append(all_ct[psma_order[j]]); j += 1
    return interleaved


CASE_TIMEOUT_S = 900  # ~6-15x the observed ~3-5min typical case time -- generous margin, not a
# tight bound. Exists specifically because TotalSegmentator was observed (2026-07-16, live testing
# before this revision) to occasionally hang on process EXIT after already finishing and writing all
# its output -- subprocess.run's timeout kills the child on expiry, which converts that hang into a
# clean, resumable failure instead of a silently-stuck worker slot. A case that times out is simply
# retried on the next run (files are already skip-if-exists; a timed-out case never got to
# np.savez_compressed, so it has no output yet and will be picked up again normally).


def _run_totalsegmentator_with_group_timeout(ct_path: Path, out_dir: str):
    """Runs TotalSegmentator with a timeout that kills its WHOLE PROCESS GROUP on expiry, not just
    the top-level PID. Real bug found 2026-07-17 (the morning after this job's first overnight run):
    plain `subprocess.run(..., timeout=X)` only SIGKILLs the direct child on timeout -- but
    TotalSegmentator spawns its own internal multiprocessing workers (resource_tracker, per-task
    workers), which become ORPHANED (reparented to init) rather than killed when only the parent
    dies. Over one overnight run this left 6 zombie processes alive for 15-27+ hours, collectively
    squatting on ~8.7GB of the 20GB GPU (confirmed: GPU memory dropped from 13.7GB to 5.0GB
    immediately after manually killing them) -- almost certainly the real cause of that run's poor
    throughput (measured ~3.14 min/case actual vs. ~2.9 min/case single-worker baseline, i.e. the
    2-worker parallelization delivered close to ZERO net speedup) and its 16.7% per-case timeout
    rate, not a fundamental limit of running 2 workers. Fixed by starting TotalSegmentator in its
    own process group (`start_new_session=True`) and killing the whole group
    (`os.killpg`) on timeout instead of just the tracked PID.
    """
    proc = subprocess.Popen(
        ["TotalSegmentator", "-i", str(ct_path), "-o", out_dir, "--fast"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=CASE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass  # group already gone -- fine, that's the goal either way
        proc.wait()
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=stdout, stderr=stderr)


def process_case(ct_path: Path):
    case_id = ct_path.name.replace("_0000.nii.gz", "")
    out_path = OUT_DIR / f"{case_id}.npz"
    if out_path.exists():
        return case_id, "skipped (already done)"

    try:
        with tempfile.TemporaryDirectory() as tmp:
            _run_totalsegmentator_with_group_timeout(ct_path, tmp)
            ref = sitk.ReadImage(str(ct_path))
            shape = (ref.GetSize()[2], ref.GetSize()[1], ref.GetSize()[0])  # SimpleITK->numpy axis order
            organs = np.zeros((len(ORGAN_NAMES), *shape), dtype=bool)
            for i, name in enumerate(ORGAN_NAMES):
                merged = np.zeros(shape, dtype=bool)
                for fname in ORGAN_FILES[name]:
                    fpath = Path(tmp) / fname
                    if fpath.exists():
                        merged |= sitk.GetArrayFromImage(sitk.ReadImage(str(fpath))).astype(bool)
                organs[i] = merged
            # write to a temp path first, then atomic rename -- avoids ever leaving a partially
            # written .npz at the real output path if the process is killed mid-savez (would
            # otherwise look "done" to the skip-if-exists check on the next run and silently corrupt
            # that case's pseudo-label forever).
            # Gotcha (found live, 2026-07-16, broke every case in the first run after this was
            # added): np.savez_compressed silently APPENDS ".npz" to the filename if it doesn't
            # already end in exactly ".npz" -- a tmp name like "<case>.npz.tmp" actually got written
            # as "<case>.npz.tmp.npz" on disk, so the subsequent rename() of the tmp path always
            # raised FileNotFoundError. Fixed by using "<case>.tmp.npz" (ends in .npz, so numpy
            # leaves it alone) as the temp name instead.
            tmp_out = out_path.with_name(out_path.stem + ".tmp.npz")
            np.savez_compressed(tmp_out, organs=organs)
            tmp_out.rename(out_path)
        return case_id, "done"
    except subprocess.TimeoutExpired:
        return case_id, f"FAILED: timed out after {CASE_TIMEOUT_S}s (will retry on next run)"
    except subprocess.CalledProcessError as e:
        return case_id, f"FAILED: {e.stderr[-300:]}"
    except Exception as e:  # noqa: BLE001 -- deliberately broad: a worker-process crash on one case
        # must never take down the pool or silently stall a slot; log and move on, resumable either way.
        return case_id, f"FAILED (unexpected): {type(e).__name__}: {e}"


N_WORKERS = 2  # empirically validated 2026-07-16: 2 concurrent GPU-mode TotalSegmentator instances
# completed cleanly with no slowdown vs. sequential (~2x real throughput). 5 concurrent (4 new +
# 1 existing) caused CUDA OOM and killed 2/4 workers -- this GPU has 20GB, and each resident model
# eats a meaningful chunk. Forcing --device cpu to dodge the GPU limit was tried and rejected: 4-way
# CPU-only throughput measured at ~190s/case, essentially a wash vs. the 174s/case single-GPU
# baseline, because CPU inference is proportionally much slower per case. Only raise N_WORKERS above
# 2 after testing 3-4 concurrent GPU-mode instances explicitly -- not validated, do not assume it
# scales further just because 2 worked.


def main():
    cases = strategic_case_order()
    print(f"Processing {len(cases)} cases ({sum(1 for c in cases if c.name.startswith('fdg'))} FDG, "
          f"{sum(1 for c in cases if c.name.startswith('psma'))} PSMA) with {N_WORKERS} parallel workers",
          flush=True)

    done_count = 0
    fail_count = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(process_case, ct_path): ct_path for ct_path in cases}
        for i, future in enumerate(as_completed(futures)):
            try:
                case_id, status = future.result()
            except Exception as e:  # noqa: BLE001 -- a future itself should never raise given
                # process_case's own try/except, but guard the pool loop unconditionally anyway so
                # one bad future can't kill the whole overnight run.
                case_id, status = str(futures[future]), f"FAILED (future error): {e}"
            if status.startswith("FAILED"):
                fail_count += 1
            elif status == "done":
                done_count += 1
            elapsed = time.time() - t0
            print(f"[{i+1}/{len(cases)}] {case_id}: {status} "
                  f"(done={done_count} failed_this_run={fail_count} elapsed={elapsed/60:.1f}min)",
                  flush=True)

    print(f"\nDone. Pseudo-labels in {OUT_DIR}. {done_count} completed this run, "
          f"{fail_count} failed this run (resumable -- re-run the script to retry failures).")


if __name__ == "__main__":
    main()
