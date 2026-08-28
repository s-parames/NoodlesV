"""Render orthogonal CT/PET, GT, and final-prediction figures for selected eval cases."""
from pathlib import Path
import argparse
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n_cases", type=int, default=10)
    ap.add_argument("--case", type=str, default=None)
    args = ap.parse_args()
    inp, pred, gt = args.eval_root / "in", args.eval_root / "pred", args.eval_root / "gt"
    cases = []
    for p in sorted(gt.glob("*.nii.gz")):
        g = np.asanyarray(nib.load(str(p)).dataobj) > 0
        if g.any():
            cases.append((int(g.sum()), p.stem.removesuffix(".nii")))
    # Spread choices through the lesion-positive pool rather than selecting alphabetical neighbors.
    if args.case:
        p = gt / f"{args.case}.nii.gz"
        g = np.asanyarray(nib.load(str(p)).dataobj) > 0
        cases = [(int(g.sum()), args.case)]
    else:
        cases = sorted(cases, key=lambda x: x[1])
    if len(cases) > args.n_cases:
        idx = np.linspace(0, len(cases) - 1, args.n_cases, dtype=int)
        cases = [cases[i] for i in idx]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for _, case in cases:
        g = np.asanyarray(nib.load(str(gt / f"{case}.nii.gz")).dataobj) > 0
        ct = np.asanyarray(nib.load(str(inp / f"{case}_0000.nii.gz")).dataobj).astype(float)
        pet = np.asanyarray(nib.load(str(inp / f"{case}_0001.nii.gz")).dataobj).astype(float)
        pr = np.asanyarray(nib.load(str(pred / f"{case}.nii.gz")).dataobj) > 0
        # input/GT are XYZ; transpose to ZYX for consistent axial/coronal/sagittal indexing.
        ct, pet, g, pr = [np.transpose(a, (2, 1, 0)) for a in (ct, pet, g, pr)]
        z, y, x = np.where(g | pr)
        if len(z):
            cz, cy, cx = [int(np.median(v)) for v in (z, y, x)]
        else:
            cz, cy, cx = [s // 2 for s in g.shape]
        ct = np.clip((ct + 500) / 800, 0, 1)
        lo, hi = np.percentile(pet, [1, 99.9])
        pet = np.log1p(9 * np.clip((pet - lo) / (hi - lo), 0, 1)) / np.log(10)
        hw = 72
        pad = ((hw, hw), (hw, hw), (hw, hw))
        ct, pet, g, pr = [np.pad(a, pad, mode="constant") for a in (ct, pet, g, pr)]
        cz, cy, cx = cz + hw, cy + hw, cx + hw
        fig, ax = plt.subplots(3, 3, figsize=(12, 12))
        for i, (name, axis) in enumerate((("Axial", 2), ("Coronal", 1), ("Sagittal", 0))):
            if axis == 2: sl = lambda a: a[cz, cy-hw:cy+hw, cx-hw:cx+hw]
            elif axis == 1: sl = lambda a: a[cz-hw:cz+hw, cy, cx-hw:cx+hw]
            else: sl = lambda a: a[cz-hw:cz+hw, cy-hw:cy+hw, cx]
            b, p, gg, rr = [sl(a) for a in (ct, pet, g, pr)]
            ax[i, 0].imshow(b, cmap="gray"); ax[i, 0].set_title(f"{chr(97+i*3)}) {name} CT")
            ax[i, 1].imshow(p, cmap="inferno", vmin=0, vmax=1); ax[i, 1].set_title(f"{chr(98+i*3)}) {name} PET")
            ax[i, 2].imshow(b, cmap="gray"); ax[i, 2].imshow(p, cmap="inferno", alpha=.28, vmin=0, vmax=1)
            if gg.shape[0] > 1 and gg.shape[1] > 1 and gg.any(): ax[i, 2].contour(gg, levels=[.5], colors="lime", linewidths=1.5)
            if rr.shape[0] > 1 and rr.shape[1] > 1 and rr.any(): ax[i, 2].contour(rr, levels=[.5], colors="red", linewidths=1.5)
            ax[i, 2].set_title(f"{chr(99+i*3)}) {name} PET + contours")
        for a in ax.flat: a.axis("off")
        fig.suptitle(f"AutoPETV case {case}\ncenter (x={cx}, y={cy}, z={cz})", fontsize=18)
        fig.tight_layout(); fig.savefig(args.out_dir / f"{case}.png", dpi=180, bbox_inches="tight"); plt.close(fig)
        print(case)


if __name__ == "__main__": main()
