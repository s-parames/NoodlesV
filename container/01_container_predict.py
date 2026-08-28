#!/usr/bin/env python
"""Purpose: T4 -- the actual container entrypoint logic for the interactive-phase submission
(ADR-003: one container serves both prize categories, no GUI scored). Matches the OFFICIAL grand-
challenge I/O contract exactly, confirmed by reading the shipped baseline's own reference container
(external/autoPETV/nnunet-baseline/process.py + Dockerfile) rather than guessing it:
  - input:  /input/images/ct/<uuid>.mha, /input/images/pet/<uuid>.mha,
            /input/lesion-clicks.json  (schema: {"points": [{"name": "tumor"|"background",
            "point": [x, y, z]}, ...]} -- accumulates across all rounds so far; the harness calls
            this container once per interactive round with the FULL accumulated click list each
            time, per docs/01_budget_and_timeline.md's S4 note "no persistent storage between
            rounds -- handle your own state" -- so this script is correctly stateless: every call
            regenerates FG/BG heatmaps from scratch off the CURRENT full points list, no memory of
            previous calls needed or used.)
  - output: /output/images/tumor-lesion-segmentation/<uuid>.mha

Coordinate convention (confirmed by reading the baseline's OWN save_click_heatmaps in
nnunet-baseline/utils.py line-by-line, not assumed): points are read via `nib.load(...).shape`-
based array indexing (nibabel's (X,Y,Z) convention, since pet_img there is nib.load'd, not
SimpleITK-loaded) -- NOT SimpleITK's (Z,Y,X) numpy convention. This script therefore builds
heatmaps in nibabel's (X,Y,Z) convention too (reusing gaussian_heatmap_sigma0 verbatim from
session_03_interactive_model/01_generate_scribble_training_data.py -- same sigma=0 single-voxel-
spike convention validated and used for all of this project's own scribble training data), then
transposes to (Z,Y,X) + reverses spacing before calling nnUNetPredictor.predict_single_npy_array
-- its own docstring explicitly requires this exact transpose when input was loaded via nibabel.

CAUGHT BEFORE EVER RUNNING ON REAL DATA (worth flagging -- this is exactly why the real example
fixture in external/autoPETV/test/ was used to validate the I/O logic before assuming it worked):
nibabel CANNOT read .mha files directly (confirmed: `nib.load()` raises
`ImageFileError: Cannot work out file type of "...mha"`). The baseline's own process.py handles
this by ALWAYS SimpleITK-converting .mha -> .nii.gz first (convert_mha_to_nii) and only ever handing
nibabel the converted .nii.gz path -- this script does the same (mha_to_nii_tmp), verified to
reproduce the original raw-dataset .nii.gz's shape/affine/data exactly (np.allclose on a real
external/autoPETV/test/ example). Also caught: the real test fixture's CT and PET .mha files share
the IDENTICAL filename (only the images/ct/ vs images/pet/ parent directory differs) -- the tmp
conversion path must include the parent directory name or one conversion silently overwrites the
other.

Ensemble-capable design (per explicit user request): CHECKPOINTS below is a list of (fold,
checkpoint_name) pairs. Today it has exactly one entry (fold_0's scribble-fine-tuned checkpoint) --
adding a second fold later means appending one more (fold, checkpoint_name) tuple, no other code
change, reusing 10_ensemble_eval.py's already-validated multi-parameter nnUNetPredictor mechanism
(logits averaged across all entries in self.list_of_parameters).

NOT yet implemented (documented follow-up, not silently skipped): ROI-crop inference optimization
for per-round latency (session 4 scope, docs/01_budget_and_timeline.md) -- this runs full-volume
sliding-window inference every round, which is correct but not latency-optimized. Fine for
validating the container's I/O contract and correctness first; revisit if the per-round latency
budget is tight once measured for real.

Run from repo root, with .venv activated, GPU required:
    source .venv/bin/activate
    python scripts/session_04_inference_backend/01_container_predict.py \
        --input_dir /path/to/input --output_dir /path/to/output
(In the real container, --input_dir/--output_dir default to /input, /output per the official spec.)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/workspace/AutoPETV")
sys.path.insert(0, "/workspace/AutoPETV/scripts/session_02_baseline_segmentation")
sys.path.insert(0, "/workspace/AutoPETV/scripts/session_03_interactive_model")

import numpy as np
import nibabel as nib
import SimpleITK as sitk
import torch
from scipy.ndimage import gaussian_filter
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

def gaussian_heatmap_sigma0(coords_xyz, shape):
    """Rasterize foreground/background clicks using the training-time sigma=0 convention."""
    heatmap = np.zeros(shape, dtype=np.float32)
    for x, y, z in coords_xyz:
        if 0 <= x < shape[0] and 0 <= y < shape[1] and 0 <= z < shape[2]:
            heatmap[x, y, z] = 1.0
    return gaussian_filter(heatmap, sigma=0)


# In-container paths (FIXED 2026-07-31 -- see Dockerfile: build_artifacts/{nnUNetPlans.json,
# dataset.json, checkpoint_final.pth} are COPYed to /opt/algorithm/artifacts/ at build time).
# Previously hardcoded this pod's own /ephemeral_nnunet + /workspace/AutoPETV paths, which don't
# exist inside a real container built from this Dockerfile -- that was the documented, known gap;
# this is the fix.
ARTIFACTS_ROOT = Path("/opt/algorithm/artifacts")
PREPROC_ROOT = ARTIFACTS_ROOT
RESULTS_ROOT = ARTIFACTS_ROOT

# Ensemble-capable-but-single-entry-for-now: append (fold, checkpoint_name) tuples here once a
# second fold's checkpoint exists (each additional entry needs its own artifacts/checkpoint_fold_N.pth
# copied in at build time and referenced here). fold_0's real scribble-fine-tuned checkpoint
# (epoch 750, completed 2026-07-29) is the current, non-placeholder entry.
# UPDATED (2026-08-10): fold_1 finished (interactive scribble fine-tune, checkpoint_final.pth,
# epoch 1850) and its official 322-case eval + a 2-fold ensemble eval both completed overnight --
# see OVERNIGHT_FOLD1_SCRIBBLE_LOG.md for the full numbers. Wiring in both folds now matches
# ADR-008's actual submission decision (2-fold ensemble, simple logit averaging). Measured latency
# with this exact config: model load 3.10s, mean inference 28.90s, ~32.0s realistic per-round
# latency (docs/paper/interactive_eval_results/container_latency_probe.json) -- about 25% slower
# per round than either solo model, expected for two forward passes. NOTE: the ensemble eval that
# validated this used fold_1's checkpoint_final.pth specifically (not checkpoint_best.pth, which
# the solo fold_1 eval used) -- keep that pairing if reproducing those numbers.
CHECKPOINTS = [
    (0, "checkpoint_final.pth"),
    (1, "checkpoint_fold1_final.pth"),
]


def load_base_state(fold: int, checkpoint_name: str) -> dict:
    ckpt_path = RESULTS_ROOT / checkpoint_name
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    base_state = {k[len("base_net."):]: v for k, v in ckpt["network_weights"].items()
                  if k.startswith("base_net.")}
    print(f"Loaded fold_{fold}/{checkpoint_name} (checkpoint epoch: {ckpt.get('current_epoch')})")
    return base_state


def build_predictor():
    """Same mechanism as 10_ensemble_eval.py's build_ensemble_predictor -- a single nnUNetPredictor
    whose parameters list has one entry per (fold, checkpoint) pair in CHECKPOINTS. With one entry
    this is plain fold_0 inference; with more it's a native nnU-Net logit-averaging ensemble."""
    plans = json.loads((PREPROC_ROOT / "nnUNetPlans.json").read_text())
    dataset_json = json.loads((PREPROC_ROOT / "dataset.json").read_text())
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("3d_fullres")
    num_input_channels = 4  # CT, PET, FG-scribble-heatmap, BG-scribble-heatmap

    net = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        input_channels=num_input_channels,
        output_channels=plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
        allow_init=True, deep_supervision=False,
    )
    net = net.cuda()
    net.eval()

    parameters = [load_base_state(fold, ckpt_name) for fold, ckpt_name in CHECKPOINTS]

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                                device=torch.device("cuda", 0), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    predictor.manual_initialization(
        network=net, plans_manager=plans_manager, configuration_manager=configuration_manager,
        parameters=parameters, dataset_json=dataset_json,
        trainer_name="nnUNetTrainerOrganTracer", inference_allowed_mirroring_axes=None,
    )
    return predictor


def load_clicks(clicks_json_path: Path):
    """Parses the official lesion-clicks.json schema directly -- no intermediate conversion step
    (the baseline's own process.py converts to an internal {"tumor": [...], "background": [...]}
    dict first via gc_to_swfastedit_format; we just build that split here inline, one less file)."""
    if not clicks_json_path.exists():
        return [], []
    data = json.loads(clicks_json_path.read_text())
    tumor_coords, bg_coords = [], []
    for point in data.get("points", []):
        coord = point["point"]
        if point["name"] == "tumor":
            tumor_coords.append(coord)
        elif point["name"] == "background":
            bg_coords.append(coord)
    return tumor_coords, bg_coords


def mha_to_nii_tmp(mha_path: Path, tmp_dir: Path) -> Path:
    """nibabel CANNOT read .mha directly (confirmed: ImageFileError -- "Cannot work out file type")
    -- matches the baseline's own process.py, which always SimpleITK-converts .mha -> .nii.gz
    BEFORE ever handing a path to nibabel (see convert_mha_to_nii + how it's used in load_inputs).
    Verified this conversion is lossless and convention-preserving: converting one of the real
    external/autoPETV/test/ example .mha files this way and loading it with nibabel reproduces the
    ORIGINAL raw-dataset .nii.gz's shape/affine/data exactly (np.allclose on all three)."""
    # CT and PET input files can share the IDENTICAL filename (only their parent directory --
    # images/ct/ vs images/pet/ -- differs, confirmed directly in external/autoPETV/test/'s real
    # example input), so the parent directory name must be part of the temp filename to avoid one
    # conversion silently overwriting the other.
    tmp_path = tmp_dir / f"{mha_path.parent.name}_{mha_path.stem}.nii.gz"
    img = sitk.ReadImage(str(mha_path))
    sitk.WriteImage(img, str(tmp_path), True)
    return tmp_path


def predict_one_case(predictor, ct_mha_path: Path, pet_mha_path: Path, clicks_json_path: Path,
                     output_mha_path: Path, tmp_dir: Path):
    # Load CT/PET via nibabel (after the mandatory SimpleITK .mha->.nii.gz conversion above) --
    # matches the baseline's OWN coordinate convention for click heatmaps (see module docstring)
    # and this project's own training pipeline throughout.
    ct_nii = nib.load(str(mha_to_nii_tmp(ct_mha_path, tmp_dir)))
    pet_nii = nib.load(str(mha_to_nii_tmp(pet_mha_path, tmp_dir)))
    ct = ct_nii.get_fdata().astype(np.float32)
    pet = pet_nii.get_fdata().astype(np.float32)
    shape_xyz = ct.shape
    assert pet.shape == shape_xyz, f"CT/PET shape mismatch: {shape_xyz} vs {pet.shape}"

    tumor_coords, bg_coords = load_clicks(clicks_json_path)
    fg_heatmap = gaussian_heatmap_sigma0(tumor_coords, shape_xyz)
    bg_heatmap = gaussian_heatmap_sigma0(bg_coords, shape_xyz)
    print(f"  {len(tumor_coords)} tumor point(s), {len(bg_coords)} background point(s) "
          f"-> heatmap nonzero voxels: fg={int((fg_heatmap > 0).sum())} bg={int((bg_heatmap > 0).sum())}")

    # nnUNetPredictor.predict_single_npy_array expects SimpleITK's (Z,Y,X) axis order when fed a
    # single array + spacing -- its own docstring: "If you load with nibabel, you need to transpose
    # your axes AND your spacing from [x,y,z] to [z,y,x]". zooms from nibabel's header are (x,y,z).
    spacing_xyz = ct_nii.header.get_zooms()[:3]
    spacing_zyx = tuple(reversed(spacing_xyz))

    stacked_xyz = np.stack([ct, pet, fg_heatmap, bg_heatmap], axis=0)  # (4, X, Y, Z)
    stacked_zyx = np.transpose(stacked_xyz, (0, 3, 2, 1))  # (4, Z, Y, X)

    seg_zyx = predictor.predict_single_npy_array(
        input_image=stacked_zyx, image_properties={"spacing": spacing_zyx},
    )
    seg_xyz = np.transpose(seg_zyx, (2, 1, 0)).astype(np.uint8)  # back to (X, Y, Z)

    seg_nii = nib.Nifti1Image(seg_xyz, ct_nii.affine, ct_nii.header)
    tmp_nii_path = output_mha_path.with_suffix(".nii.gz")
    nib.save(seg_nii, str(tmp_nii_path))

    # Final format conversion to .mha (the one place SimpleITK is used, purely for file format --
    # matches the baseline's own convert_nii_to_mha helper).
    # The CT header carried through nibabel has a floating-point datatype. Cast explicitly so the
    # challenge output is an integer label image, matching the organizer's reference output.
    img = sitk.Cast(sitk.ReadImage(str(tmp_nii_path)), sitk.sitkUInt8)
    sitk.WriteImage(img, str(output_mha_path), True)
    tmp_nii_path.unlink()
    print(f"  Wrote {output_mha_path}")


def main():
    import shutil
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="/input")
    ap.add_argument("--output_dir", type=str, default="/output/images/tumor-lesion-segmentation")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ct_files = list((input_dir / "images/ct").glob("*.mha"))
    assert len(ct_files) == 1, f"expected exactly 1 CT file, found {len(ct_files)}"
    ct_mha_path = ct_files[0]
    uuid = ct_mha_path.stem
    pet_mha_path = input_dir / "images/pet" / f"{uuid}.mha"
    if not pet_mha_path.exists():
        pet_files = list((input_dir / "images/pet").glob("*.mha"))
        assert len(pet_files) == 1, f"expected exactly 1 PET file, found {len(pet_files)}"
        pet_mha_path = pet_files[0]
    clicks_json_path = input_dir / "lesion-clicks.json"

    print(f"Building predictor ({len(CHECKPOINTS)}-checkpoint ensemble: {CHECKPOINTS})...")
    predictor = build_predictor()

    print(f"Predicting case {uuid}...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="container_predict_"))
    try:
        predict_one_case(predictor, ct_mha_path, pet_mha_path, clicks_json_path,
                         output_dir / f"{uuid}.mha", tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main()
