#!/usr/bin/env python
"""Purpose: Architecture-level proof-of-concept for organ-supervision multi-task training
(ADR-005 §5, §7 recommendation #1) — verify, mechanically, that we can attach an auxiliary
organ-segmentation output branch to the ALREADY-VERIFIED baseline checkpoint (script 04) without
breaking the existing lesion head, before Session 2 invests real training budget in this.

This does NOT train anything and does NOT need the organ pseudo-labels (script 14) — it only
proves the tensor plumbing works: baseline weights load into the shared trunk, a new randomly-
initialized 1x1x1 conv head taps the same pre-logit decoder features the lesion head uses, and a
forward pass produces both outputs with correct shapes. Training-loop proof-of-concept is
script 16 (needs script 14's organ pseudo-labels to exist first).

Architecture facts used here (confirmed from the shipped plans.json, see
docs/decisions/ADR-005_differentiation_strategy.md §5.1 for the ADR-001 correction this prompted):
6-stage PlainConvUNet, features [32,64,128,256,320,320], last decoder stage outputs 32 channels
at full resolution before the final 1x1x1 conv to 2 lesion classes — the auxiliary head taps that
same 32-channel tensor.

Prerequisites: 04_verify_checkpoint_load.py (proves the base checkpoint loads; this script reuses
that exact loading path).
Run from: external/autoPETV/nnunet-baseline, with .venv activated (same cwd requirement as
script 04, since nnUNetPredictor resolves the model folder as a relative path):
    source ../../../.venv/bin/activate
    cd external/autoPETV/nnunet-baseline
    python ../../../scripts/session_01_infra_and_data/15_multitask_architecture_poc.py
Depends on: 04_verify_checkpoint_load.py.
"""
import torch
import torch.nn as nn
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

MODEL_FOLDER = "nnUNet_results/Dataset998_AutoPETV/nnUNetTrainer__nnUNetPlans__3d_fullres"
N_ORGANS = 14  # matches scripts/session_01_infra_and_data/14_generate_organ_pseudolabels.py ORGAN_NAMES
PATCH_SIZE = (112, 160, 128)  # from plans.json, confirmed script 15 header note above


class MultiTaskWrapper(nn.Module):
    """Adds an auxiliary organ-segmentation head to an existing nnU-Net PlainConvUNet, tapping
    the same pre-logit features the lesion head uses via a forward hook (no modification to the
    underlying network's own forward pass or state_dict — the baseline checkpoint still loads into
    `self.base_net` completely unmodified)."""

    def __init__(self, base_net, n_organs, decoder_feat_channels):
        super().__init__()
        self.base_net = base_net
        self.organ_head = nn.Conv3d(decoder_feat_channels, n_organs, kernel_size=1, stride=1, padding=0, bias=True)
        self._captured_features = None
        # Hook the last decoder stage (pre-seg_layer features) — see script header for why this tap point.
        self.base_net.decoder.stages[-1].register_forward_hook(self._capture_hook)

    def _capture_hook(self, module, input, output):
        self._captured_features = output

    def forward(self, x):
        lesion_logits = self.base_net(x)
        organ_logits = self.organ_head(self._captured_features)
        return lesion_logits, organ_logits


def main():
    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
        device=torch.device("cuda", 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        MODEL_FOLDER, use_folds=(0,), checkpoint_name="checkpoint_final.pth",
    )
    base_net = predictor.network.to(predictor.device)
    print("Base checkpoint loaded (reusing script 04's verified path).")

    decoder_feat_channels = base_net.decoder.seg_layers[-1].in_channels
    print(f"Tapping decoder features with {decoder_feat_channels} channels for the organ head.")

    model = MultiTaskWrapper(base_net, N_ORGANS, decoder_feat_channels).to(predictor.device)

    # Sanity: baseline's lesion-head weights are untouched (spot-check one weight tensor's checksum
    # against a fresh independent load, so we know wrapping didn't mutate anything).
    ref_predictor = nnUNetPredictor(device=torch.device("cuda", 0), verbose=False, allow_tqdm=False)
    ref_predictor.initialize_from_trained_model_folder(MODEL_FOLDER, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    ref_weight = ref_predictor.network.decoder.seg_layers[-1].weight.to(predictor.device)
    wrapped_weight = model.base_net.decoder.seg_layers[-1].weight
    assert torch.allclose(ref_weight, wrapped_weight), "Lesion head weights changed by wrapping!"
    print("Lesion head weights confirmed UNCHANGED by the wrapper.")

    model.eval()
    dummy = torch.rand(1, 4, *PATCH_SIZE, device="cuda")
    with torch.no_grad():
        lesion_logits, organ_logits = model(dummy)

    print(f"\nInput shape:         {tuple(dummy.shape)}")
    print(f"Lesion logits shape: {tuple(lesion_logits.shape)}  (expect [1, 2, {', '.join(map(str, PATCH_SIZE))}])")
    print(f"Organ logits shape:  {tuple(organ_logits.shape)}  (expect [1, {N_ORGANS}, {', '.join(map(str, PATCH_SIZE))}])")

    assert lesion_logits.shape == (1, 2, *PATCH_SIZE), "Lesion output shape mismatch!"
    assert organ_logits.shape == (1, N_ORGANS, *PATCH_SIZE), "Organ output shape mismatch!"

    n_new_params = sum(p.numel() for p in model.organ_head.parameters())
    print(f"\nAuxiliary organ head adds {n_new_params:,} new (randomly-initialized) parameters.")
    print("\n=== ARCHITECTURE PROOF-OF-CONCEPT PASS ===")
    print("Baseline checkpoint loads unmodified into the shared trunk; auxiliary organ head taps")
    print("the same pre-logit decoder features; both outputs have correct shapes on a real forward pass.")


if __name__ == "__main__":
    main()
