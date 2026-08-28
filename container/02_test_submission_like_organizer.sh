#!/usr/bin/env bash
set -euo pipefail

# Runs the final image with the restrictions used by the organizer's reference test, then checks
# the output contract. It never modifies the fixture and uses a disposable output directory.
IMAGE="${1:-autopetv-submission:2026-08-27}"
FIXTURE="${2:-$(cd "$(dirname "$0")/../../../.." && pwd)/official_test_fixture}"

if [[ ! -f "$FIXTURE/input/lesion-clicks.json" ]]; then
  echo "Missing fixture: $FIXTURE/input/lesion-clicks.json" >&2
  exit 2
fi

RUN_ROOT="$(mktemp -d /tmp/autopetv-organizer-test.XXXXXX)"
trap 'rm -rf "$RUN_ROOT"' EXIT
mkdir -p "$RUN_ROOT/output/images/tumor-lesion-segmentation" "$RUN_ROOT/cache"
chmod 777 "$RUN_ROOT/output" "$RUN_ROOT/output/images" \
  "$RUN_ROOT/output/images/tumor-lesion-segmentation" "$RUN_ROOT/cache"

docker run --rm \
  --memory=30g --memory-swap=30g \
  --network=none --cap-drop=ALL --security-opt=no-new-privileges \
  --shm-size=2g --gpus=all \
  -v "$FIXTURE/input:/input:ro" \
  -v "$RUN_ROOT/output:/output:rw" \
  -v "$RUN_ROOT/cache:/cache:rw" \
  "$IMAGE"

docker run --rm --network=none --entrypoint python \
  -v "$FIXTURE/input:/input:ro" -v "$RUN_ROOT/output:/output:ro" \
  "$IMAGE" -c '
from pathlib import Path
import numpy as np
import SimpleITK as sitk

ct_files = list(Path("/input/images/ct").glob("*.mha"))
out_files = list(Path("/output/images/tumor-lesion-segmentation").glob("*.mha"))
assert len(ct_files) == 1, f"expected one CT input, found {len(ct_files)}"
assert len(out_files) == 1, f"expected one output mask, found {len(out_files)}"
assert out_files[0].stem == ct_files[0].stem, (out_files[0].name, ct_files[0].name)
ct, out = sitk.ReadImage(str(ct_files[0])), sitk.ReadImage(str(out_files[0]))
assert out.GetSize() == ct.GetSize(), (out.GetSize(), ct.GetSize())
assert np.allclose(out.GetSpacing(), ct.GetSpacing()), (out.GetSpacing(), ct.GetSpacing())
assert np.allclose(out.GetOrigin(), ct.GetOrigin()), (out.GetOrigin(), ct.GetOrigin())
assert np.allclose(out.GetDirection(), ct.GetDirection()), "direction mismatch"
assert out.GetPixelID() == sitk.sitkUInt8, out.GetPixelIDTypeAsString()
values = np.unique(sitk.GetArrayFromImage(out))
assert set(values.tolist()) <= {0, 1}, f"mask is not binary: {values}"
print(f"PASS: {out_files[0].name}; size={out.GetSize()}; "
      f"pixel_type={out.GetPixelIDTypeAsString()}; labels={values.tolist()}")
'

echo "Organizer-like container test passed for $IMAGE"
