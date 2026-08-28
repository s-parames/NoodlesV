#!/bin/bash
# Purpose: T1.5 acceptance — "one case round-trips (preprocess -> predict-dummy -> map back) with
#   correct geometry." Runs the ACTUAL official nnUNetv2_predict CLI (same command process.py uses
#   in the real submission container, external/autoPETV/nnunet-baseline/process.py) end-to-end on
#   the real 4-channel case built by script 05, then verifies the output segmentation's geometry
#   (size/spacing/origin) is an exact match back to the original input — i.e. nnU-Net's internal
#   preprocess-predict-resample-back pipeline correctly round-trips, not just that a raw forward
#   pass produces the right tensor shape (script 04 already covered that narrower check).
# Prerequisites: 04_verify_checkpoint_load.py, 05_prepare_smoketest_input.py (produces
#   /tmp/smoketest/input_case/case_000{0,1,2,3}.nii.gz).
# Run from: external/autoPETV/nnunet-baseline, with .venv activated.
# Depends on: 04_verify_checkpoint_load.py, 05_prepare_smoketest_input.py.
# Produces: /tmp/nnunet_roundtrip_out/case.nii.gz (scratch — not persisted, this is a smoke test).
set -euo pipefail

cd "$(dirname "$0")/../../external/autoPETV/nnunet-baseline"
source ../../../.venv/bin/activate

export nnUNet_raw=/tmp/nnunet_env/raw
export nnUNet_preprocessed=/tmp/nnunet_env/preprocessed
export nnUNet_results="$(pwd)/nnUNet_results"

mkdir -p /tmp/nnunet_roundtrip_out
nnUNetv2_predict -i /tmp/smoketest/input_case -o /tmp/nnunet_roundtrip_out -d 998 -c 3d_fullres -f 0 --disable_tta

python3 -c "
import SimpleITK as sitk
import numpy as np

orig = sitk.ReadImage('/tmp/smoketest/input_case/case_0000.nii.gz')
pred = sitk.ReadImage('/tmp/nnunet_roundtrip_out/case.nii.gz')

matches = orig.GetSize() == pred.GetSize() and orig.GetOrigin() == pred.GetOrigin() and orig.GetSpacing() == pred.GetSpacing()
print('Geometry round-trip matches:', matches)
assert matches, 'GEOMETRY MISMATCH after predict round-trip!'

arr = sitk.GetArrayFromImage(pred)
print('Predicted labels present:', np.unique(arr))
print('Predicted tumor voxel count:', int((arr == 1).sum()))
print('=== T1.5 ROUND-TRIP PASS ===')
"
