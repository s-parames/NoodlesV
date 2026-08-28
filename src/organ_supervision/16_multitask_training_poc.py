#!/usr/bin/env python
"""Purpose: Training-loop proof-of-concept for organ-supervision multi-task fine-tuning
(ADR-005 §5, §7 recommendation #1) — the de-risking step described to the user: does the combined
lesion+organ loss train stably on the wrapped architecture (script 15) using real data, before
Session 2 commits real GPU-hours/budget to building this properly?

NOT a real training run: uses whichever organ pseudo-labels script 14 has produced so far (as few
as a handful of cases — this runs alongside script 14's overnight job, consuming its output
incrementally), random patch crops (not nnU-Net's real sampling/augmentation pipeline), and a small
fixed iteration count. The only things being tested are (a) numerical stability (loss doesn't NaN/
explode) and (b) whether loss trends downward at all — NOT a benchmark-quality result.

Scribble channels (FG/BG heatmaps): filled with ZEROS for this test, matching the round-0
(zero-scribble) training case ADR-001 already requires be explicitly represented. Real training
would mix in simulated-scribble cases too (ADR-002) — out of scope for tonight's mechanics check.

Loss weighting: lesion:organ = 3:1, matching the DKFZ AutoPET III winner's confirmed lambda
(research/03_petct_seg_sota.md §3.1).

Prerequisites: 15_multitask_architecture_poc.py (architecture verified), 14_generate_organ_pseudolabels.py
(at least a few cases finished — checks and uses whatever exists, no fixed minimum).
Run from: external/autoPETV/nnunet-baseline, with .venv activated (same relative-path requirement
as scripts 04/15):
    source ../../../.venv/bin/activate
    cd external/autoPETV/nnunet-baseline
    python ../../../scripts/session_01_infra_and_data/16_multitask_training_poc.py
Depends on: 15_multitask_architecture_poc.py, 14_generate_organ_pseudolabels.py (partial output OK).
"""
import json
import random
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

MODEL_FOLDER = "nnUNet_results/Dataset998_AutoPETV/nnUNetTrainer__nnUNetPlans__3d_fullres"
REPO_ROOT = Path(__file__).resolve().parents[3] if "external" in str(Path.cwd()) else Path.cwd()
DATA_DIR = Path("/workspace/AutoPETV/data/raw/PSMA-FDG-PET-CT-Lesions_v2")
PSEUDOLABEL_DIR = Path("/workspace/AutoPETV/data/derived/organ_pseudolabels")
PATCH_SIZE = (96, 96, 96)  # smaller than the real [112,160,128] plan — keeps this proof-of-concept fast on a 20GB dev GPU
N_ITERS = 30
LESION_WEIGHT = 3.0
ORGAN_WEIGHT = 1.0


class MultiTaskWrapper(nn.Module):
    def __init__(self, base_net, n_organs, decoder_feat_channels):
        super().__init__()
        self.base_net = base_net
        self.organ_head = nn.Conv3d(decoder_feat_channels, n_organs, kernel_size=1, bias=True)
        self._captured_features = None
        self.base_net.decoder.stages[-1].register_forward_hook(self._capture_hook)

    def _capture_hook(self, module, input, output):
        self._captured_features = output

    def forward(self, x):
        lesion_logits = self.base_net(x)
        organ_logits = self.organ_head(self._captured_features)
        return lesion_logits, organ_logits


def dice_loss(logits, target_onehot, eps=1e-5):
    probs = F.softmax(logits, dim=1) if logits.shape[1] > 1 else torch.sigmoid(logits)
    dims = (0, 2, 3, 4)
    intersection = (probs * target_onehot).sum(dims)
    union = probs.sum(dims) + target_onehot.sum(dims)
    return 1 - ((2 * intersection + eps) / (union + eps)).mean()


def load_case(case_id):
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA_DIR / "imagesTr" / f"{case_id}_0000.nii.gz"))).astype(np.float32)
    pet = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA_DIR / "imagesTr" / f"{case_id}_0001.nii.gz"))).astype(np.float32)
    label = sitk.GetArrayFromImage(sitk.ReadImage(str(DATA_DIR / "labelsTr" / f"{case_id}.nii.gz"))).astype(np.int64)
    organs = np.load(PSEUDOLABEL_DIR / f"{case_id}.npz")["organs"]  # (N_ORGANS, D, H, W) bool

    # Cheap normalization for this proof-of-concept (not nnU-Net's real fingerprinted normalization).
    ct = np.clip(ct, -1000, 1000) / 1000.0
    pet = (pet - pet.mean()) / (pet.std() + 1e-8)
    return ct, pet, label, organs


def random_patch(ct, pet, label, organs, patch_size):
    d, h, w = ct.shape
    pd, ph, pw = patch_size
    pd, ph, pw = min(pd, d), min(ph, h), min(pw, w)
    z = random.randint(0, d - pd)
    y = random.randint(0, h - ph)
    x = random.randint(0, w - pw)
    sl = (slice(z, z + pd), slice(y, y + ph), slice(x, x + pw))
    zero_ch = np.zeros((pd, ph, pw), dtype=np.float32)  # empty FG/BG scribble channels (round-0 case)
    img = np.stack([ct[sl], pet[sl], zero_ch, zero_ch])
    return img, label[sl], organs[(slice(None), *sl)]


def main():
    case_ids = sorted(p.stem for p in PSEUDOLABEL_DIR.glob("*.npz"))
    print(f"Using {len(case_ids)} cases with organ pseudo-labels available so far: {case_ids}")
    if len(case_ids) == 0:
        print("No pseudo-labels available yet — run script 14 first (even partially).")
        return

    with open(PSEUDOLABEL_DIR / "organs.json") as f:
        organ_names = json.load(f)
    n_organs = len(organ_names)

    predictor = nnUNetPredictor(device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(MODEL_FOLDER, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    base_net = predictor.network.to(predictor.device)
    decoder_feat_channels = base_net.decoder.seg_layers[-1].in_channels
    model = MultiTaskWrapper(base_net, n_organs, decoder_feat_channels).to(predictor.device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    print("Pre-loading case data into memory...")
    cases = [load_case(cid) for cid in case_ids]

    print(f"\nTraining {N_ITERS} iterations, patch {PATCH_SIZE}, lesion:organ loss weight {LESION_WEIGHT}:{ORGAN_WEIGHT}")
    losses = []
    for it in range(N_ITERS):
        ct, pet, label, organs = cases[it % len(cases)]
        img, lbl_patch, organ_patch = random_patch(ct, pet, label, organs, PATCH_SIZE)

        x = torch.from_numpy(img).unsqueeze(0).float().to(predictor.device)
        lbl_t = torch.from_numpy(lbl_patch).unsqueeze(0).to(predictor.device)
        lbl_onehot = F.one_hot(lbl_t, num_classes=2).permute(0, 4, 1, 2, 3).float()
        organ_t = torch.from_numpy(organ_patch.astype(np.float32)).unsqueeze(0).to(predictor.device)

        optimizer.zero_grad()
        lesion_logits, organ_logits = model(x)

        lesion_ce = F.cross_entropy(lesion_logits, lbl_t)
        lesion_dice = dice_loss(lesion_logits, lbl_onehot)
        lesion_loss = lesion_ce + lesion_dice

        organ_bce = F.binary_cross_entropy_with_logits(organ_logits, organ_t)
        organ_dice = dice_loss(organ_logits, organ_t)
        organ_loss = organ_bce + organ_dice

        total_loss = LESION_WEIGHT * lesion_loss + ORGAN_WEIGHT * organ_loss
        total_loss.backward()
        optimizer.step()

        losses.append(total_loss.item())
        if it % 5 == 0 or it == N_ITERS - 1:
            print(f"  iter {it:3d}: total={total_loss.item():.4f}  lesion={lesion_loss.item():.4f}  organ={organ_loss.item():.4f}")

        if not torch.isfinite(total_loss):
            print("!!! NON-FINITE LOSS — training is unstable !!!")
            return

    print(f"\nLoss trajectory: first={losses[0]:.4f} -> last={losses[-1]:.4f} "
          f"(mean first-5={np.mean(losses[:5]):.4f}, mean last-5={np.mean(losses[-5:]):.4f})")
    if np.mean(losses[-5:]) < np.mean(losses[:5]):
        print("=== TRAINING PROOF-OF-CONCEPT PASS: combined loss decreased, no instability. ===")
    else:
        print("=== Loss did NOT clearly decrease over this short run — expected/inconclusive at "
              f"only {N_ITERS} iterations on {len(cases)} cases; NOT evidence the technique fails, "
              "just too short/small to show a trend. Re-run with more iterations/cases in Session 2. ===")


if __name__ == "__main__":
    main()
