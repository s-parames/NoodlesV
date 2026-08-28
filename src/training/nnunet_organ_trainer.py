"""Custom nnU-Net trainer for T2.2: organ-supervision auxiliary head + tracer-specific Dice:CE
weighting, wired into nnU-Net's real trainer/dataloader/augmentation machinery (not the manual
training loop of 04_t22_training_prototype.py, which only validated the mechanics at small scale).
See docs/paper/methods_organ_supervision_and_tracer_weighting.md for the full method description
and docs/decisions/ADR-008_a100_finetune_scope.md for why (2-fold ensemble scope).

Usage (nnU-Net's standard trainer-selection mechanism, `-tr` flag):
    nnUNetv2_train 999 3d_fullres 0 -tr nnUNetTrainerOrganTracer -pretrained_weights <checkpoint>
    nnUNetv2_train 999 3d_fullres 1 -tr nnUNetTrainerOrganTracer

Key design decisions (see the methods doc for the "why", this is the "how"):
- Organ pseudo-labels are concatenated onto nnU-Net's own `seg` array at load time
  (nnUNetDatasetOrganAware.load_case), NOT re-augmented separately -- this makes nnU-Net's existing
  spatial-augmentation pipeline (rotation/mirror/elastic-deform) apply identically to the organ
  channels for free, since those transforms operate generically on whatever channel count `seg` has.
  Requires 06_resample_organ_labels_for_finetune.py to have run first (organ labels resampled onto
  the exact grid nnU-Net's own preprocessor produced).
- The concatenation is LAZY (LazyConcatSeg, below), not an eager np.concatenate -- organ labels are
  stored as blosc2 .b2nd (matching nnU-Net's own format), not .npz, specifically so
  `crop_and_pad_nd`'s `image[tuple(slices)]` reads only the small cropped region from disk. The
  first real training attempt materialized the full organ array on every load_case call (measured
  1.23s/case decompression, vs. 0.074s for a lazy cropped read of the same case) -- this was the
  dominant cause of a measured ~724s/epoch, ~12x slower than the shipped checkpoint's own recipe.
- Cases without a pseudo-label get an all-zero organ target AND are excluded from the organ loss via
  an explicit per-sample mask (checked against the set of case IDs with a real pseudo-label) --
  zero-filling alone would silently teach the network "no organs exist here", which is wrong; the
  mask makes the organ loss contribute exactly 0 gradient for these cases instead.
- crop_and_pad_nd pads nnU-Net's seg array with -1 for any region outside the original image bounds
  (relevant near patch/volume edges). -1 isn't a valid organ label; treated as "no organ" via
  .clamp(min=0) before computing the organ loss -- a documented simplification (padding regions are
  overwhelmingly background in whole-body scans anyway).
- Tracer-specific Dice:CE weighting can't use nnU-Net's single shared `self.loss` object (it applies
  one fixed ratio to the whole batch) -- two loss objects are built (1:1 for FDG, 2:1 for PSMA,
  ADR-005 SS3/SS5), each still using nnU-Net's own DC_and_CE_loss + DeepSupervisionWrapper
  unmodified, and the batch is split by tracer (parsed from the case ID prefix, already available
  via nnU-Net's own batch['keys']) before each loss is applied to its slice.
- The organ head reads the decoder's last-stage feature map via a forward hook (same approach
  04_t22_training_prototype.py already validated) and is discarded at inference -- see the methods
  doc SS2. Loading the shipped fold_0 checkpoint into this wrapped network must use strict=False
  (the checkpoint has no organ_head weights) -- see load_pretrained_for_organ_head() below.
"""
import csv
import datetime
import json
from pathlib import Path

import blosc2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autocast

from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context

REPO_ROOT = Path("/workspace/AutoPETV")
ORGANS_JSON = REPO_ROOT / "data/derived/organ_pseudolabels/organs.json"
PSEUDOLABEL_DIR = REPO_ROOT / "data/derived/organ_pseudolabels"
N_ORGANS = len(json.loads(ORGANS_JSON.read_text()))

LAMBDA_LESION = 3.0  # lesion-vs-organ task weight, matches the AutoPET III team's reported ratio
LAMBDA_ORGAN = 1.0
# Organ loss ramps in linearly over this many epochs instead of applying at full weight from
# epoch 0. Added 2026-07-21 after the first real run: the organ_head is randomly initialized and
# its gradients flow back through the SHARED decoder trunk (no .detach() -- deliberate, this is
# what lets organ supervision shape the shared features per the AutoPET III team's approach, see
# methods doc SS2) -- at full weight immediately, its large early noisy gradients measurably
# corrupted tumor segmentation over ~40 epochs: verified by direct inference with the saved
# checkpoints -- epoch 8 still predicted real tumor (dice 0.47 on a spot-check patch), epoch 50
# predicted ZERO tumor voxels anywhere (max tumor-class probability 2.7e-12) on a case with 14k+
# real tumor voxels, for BOTH folds (warm-started and from-scratch) independently. A warmup lets
# the primary task's gradients dominate while the organ head is still close to random, then phases
# organ supervision in once both tasks are on more stable footing.
ORGAN_WARMUP_EPOCHS = 20
# Learning-rate warmup, added 2026-07-21 after fold_1 (from-scratch) stalled to EXACTLY 0.0 dice
# for 8 consecutive epochs with the smoothed average monotonically decaying every epoch -- a real,
# sustained flatline, not noise (fold_0, warm-started, showed normal noisy swings over the same
# stretch and was unaffected). This happened AFTER the organ-gradient detach fix, so it isn't that
# mechanism recurring -- most likely the full initial LR (0.01, matching nnU-Net's from-scratch
# default, SGD momentum 0.99) produces large, destabilizing early updates on this severely
# class-imbalanced task (background >99.9% of voxels) before a from-scratch network has any
# footing. Standard fix: ramp LR linearly from ~0 up to the target over the first few epochs
# instead of applying it at full strength immediately -- gives the network a chance to find a
# reasonable starting point before taking large steps. Applied to BOTH folds for a consistent,
# comparable recipe (harmless for the warm-started fold, which needs less protection here but
# isn't hurt by gentler early updates either).
LR_WARMUP_EPOCHS = 5

# Warm-started-fold-specific LR ceiling, added 2026-07-21 (A4500 fold_0 investigation, methods doc
# SS6d/SS6e). fold_0 (warm-started) collapsed to 4-5 consecutive epochs of exactly 0.0 raw Dice
# starting at epoch 25 on the A100, while fold_1 (from-scratch, IDENTICAL code/LR schedule) stayed
# healthy throughout -- ruling out all four previously-fixed bugs (those would hit both folds
# identically). At epoch 25 the poly-decay schedule had barely moved the LR off its ceiling
# (~0.00955 of a 0.01 peak) -- i.e. fold_0 was still taking near-full-strength SGD steps against
# ALREADY-GOOD pretrained weights for 25+ epochs, a known transfer-learning failure mode (continued
# full-strength updates can push a good initialization into a worse region, unlike a from-scratch
# network that has nowhere worse to go). Directly supported by the literature, not just theory: the
# AutoPET III winning team's own training config (research/03_petct_seg_sota.md SS3.1) used LR=0.01
# for from-scratch training but explicitly LR=0.001 (10x lower) for fine-tuning. Applied the same
# way here -- set on the trainer instance before initialize() (see 07_launch_finetune_training.py),
# since nnUNetTrainer.configure_optimizers() (called inside initialize()) reads self.initial_lr once
# to build both the SGD optimizer and the PolyLRScheduler's target. LR_WARMUP_EPOCHS's ramp already
# reads self.initial_lr dynamically, so this composes correctly with no other code change needed.
WARM_START_INITIAL_LR = 0.001

# Added 2026-07-23, after the fold_0 A4500 run (docs/reports/session_02_a4500_fold0_investigation.md
# SS11): nnU-Net's own checkpoint_best.pth tracking compares each epoch's ema_fg_dice against
# self._best_ema with a plain ">", starting from None -- so whatever the FIRST epoch's EMA happens
# to be becomes the initial bar every later epoch must clear. For a warm-started fold specifically,
# epoch 0's EMA can be artificially high (the tiny LR-warmup step keeps weights close to the already-
# good starting checkpoint) and never get legitimately re-exceeded by real training progress even
# when that progress is genuine -- confirmed directly: fold_0's checkpoint_best.pth stayed pinned at
# epoch 1 (EMA 0.790) for the ENTIRE further 330 epochs of that run, even though the training-time
# proxy metric was clearly still improving throughout. Net effect: the single best-tracked checkpoint
# for the whole run was actually the least-trained one. Fix: hold best-tracking off during an initial
# window (matching ORGAN_WARMUP_EPOCHS, since organ-loss ramp-in also visibly perturbs early EMA) --
# this is a NOISE-FILTERING window, not a "don't save anything good early" rule; a genuinely good
# checkpoint from a LATER epoch is never blocked once this window has passed. See on_epoch_end() for
# the actual mechanism (resets self._best_ema to None during the window so the base trainer's own
# comparison logic re-anchors naturally, no reimplementation of its checkpoint logic needed).
CHECKPOINT_BEST_IGNORE_EPOCHS = ORGAN_WARMUP_EPOCHS

# Added 2026-07-23, same investigation: checkpoint_latest.pth OVERWRITES in place every save_every
# epochs -- fine for crash recovery, but it means any epoch's weights are only ever one more save
# away from being gone forever, with no way back. Confirmed costly in practice: fold_0's epoch-100
# checkpoint (which scored BETTER on the real official DSC/DMM metric than the final epoch-325
# checkpoint did -- SS12, official DSC 0.605 vs 0.579, DMM 0.702 vs 0.634) is no longer recoverable,
# because checkpoint_latest.pth had since been overwritten by later epochs before anyone thought to
# check the official metric mid-run. Fix: periodically save an ADDITIONAL, uniquely-named,
# never-overwritten snapshot (`checkpoint_epoch_<N>.pth`) alongside the existing checkpoint_latest/
# checkpoint_best files -- cheap (each snapshot is ~235MB; at this cadence over a full run that's a
# few GB total, trivial against /workspace's actual free space) and means a later official-metric
# check can always go back and pick the real best epoch, not just whatever happens to still exist.
NUMBERED_SNAPSHOT_EVERY_EPOCHS = 25


class LazyConcatSeg:
    """Presents `tumor_seg` (shape (1,Z,Y,X)) and `organs` (shape (N_ORGANS,Z,Y,X)) concatenated
    on the channel axis, WITHOUT materializing either full array. Both inputs are blosc2 lazy
    arrays (or a plain numpy array for the all-zero organ fallback, which is cheap regardless).

    Why this exists: nnU-Net's own data loader crops via `crop_and_pad_nd(seg, bbox, ...)`, which
    natively supports blosc2.ndarray.NDArray and reads ONLY the cropped region from disk -- that's
    the whole point of storing preprocessed data in blosc2 rather than plain numpy. The first real
    training attempt eagerly materialized the full seg array and fully decompressed the full organ
    array on EVERY load_case call (every sample, every iteration, not cached) -- measured at 1.23s/
    case for the organ npz alone, vs. 0.074s for a lazy cropped blosc2 read of the same case. That
    was the dominant cause of a measured ~724s/epoch (vs. the shipped checkpoint's own ~60s/epoch).
    This class keeps both arrays lazy and only concatenates the small, already-cropped result that
    `crop_and_pad_nd`'s `image[tuple(slices)]` call actually asks for.
    """

    def __init__(self, tumor_seg, organs):
        self.tumor_seg = tumor_seg
        self.organs = organs
        self.shape = (tumor_seg.shape[0] + organs.shape[0],) + tumor_seg.shape[1:]
        self.dtype = np.asarray(tumor_seg[0:1, 0:1, 0:1, 0:1]).dtype

    def __getitem__(self, key):
        tumor_part = np.asarray(self.tumor_seg[key])
        organs_part = np.asarray(self.organs[key])
        return np.concatenate([tumor_part, organs_part.astype(tumor_part.dtype)], axis=0)


class nnUNetDatasetOrganAware(nnUNetDatasetBlosc2):
    """Concatenates the resampled organ pseudo-label onto `seg` (channel 0 = tumor, channels
    1..N_ORGANS = organs) via LazyConcatSeg -- both stay lazy, so nnU-Net's own cropping only
    reads the small region actually needed, not the full volume, on every sample. Falls back to an
    all-zero organ block for cases without a pseudo-label yet -- the trainer masks these out of the
    organ loss separately (see module docstring)."""

    def load_case(self, identifier):
        data, seg, seg_prev, properties = super().load_case(identifier)
        # organs live in a SIBLING directory, not self.source_folder itself -- nnU-Net's own
        # infer_dataset_class() scans self.source_folder's file extensions and crashes
        # (AssertionError: "Found more than one file ending") if anything but .b2nd/.pkl/.npy is
        # there, so a stray organ file alongside the real preprocessed files breaks trainer
        # initialization for ANY trainer pointed at this preprocessed folder, not just this one.
        organs_dir = Path(self.source_folder).parent / (Path(self.source_folder).name + "_organs")
        organs_path = organs_dir / f"{identifier}.b2nd"
        if organs_path.exists():
            organs = blosc2.open(urlpath=str(organs_path), mode="r")
        else:
            # lazy zero-fill: avoids allocating a full-volume-sized array (up to ~1.4GB/case for
            # 14 channels) on every load_case call for the ~1.2% of cases without a pseudo-label
            organs = _ZeroLazyArray((N_ORGANS, *seg.shape[1:]), seg.dtype)
        return data, LazyConcatSeg(seg, organs), seg_prev, properties


class _ZeroLazyArray:
    """Cheap stand-in for a case with no organ pseudo-label yet: answers any crop with zeros of
    the requested shape, without ever allocating the full (N_ORGANS, Z, Y, X) volume."""

    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    def __getitem__(self, key):
        dummy = np.broadcast_to(np.zeros(1, dtype=self.dtype), self.shape)
        return np.ascontiguousarray(dummy[key])


class OrganHeadWrapper(nn.Module):
    """Wraps the standard nnU-Net network with a small auxiliary organ-segmentation head reading
    the decoder's last-stage (full-resolution) features. See methods doc SS2 AND SS6 -- SS6 is the
    important one: the organ head reads a DETACHED copy of the shared features (see forward()),
    added 2026-07-21 after the organ-loss warmup (§6 first attempt) proved insufficient. Even a
    partial organ-loss weight (~0.35-0.50, reached partway through the 20-epoch warmup) still
    collapsed tumor segmentation to "always background" in BOTH folds, reproducibly -- confirmed by
    the fixed (background-excluded) Dice metric going to exactly 0.0 and staying there for multiple
    consecutive epochs, not just dipping. Detaching stops the organ head's gradients from reaching
    the shared trunk at all, which trades away the literature's claimed benefit (organ supervision
    actively shaping the shared features) for guaranteed safety -- the organ head still learns to
    predict organs FROM those features, but can no longer corrupt them. See the methods doc for the
    full before/after reasoning; this is a real, documented scope narrowing, not just a bug fix."""

    def __init__(self, base_net, n_organs):
        super().__init__()
        self.base_net = base_net
        self._feat = None
        base_net.decoder.stages[-1].register_forward_hook(self._capture)
        ch = base_net.decoder.seg_layers[-1].in_channels
        self.organ_head = nn.Conv3d(ch, n_organs, kernel_size=1, bias=True)

    def _capture(self, module, inp, out):
        self._feat = out

    def forward(self, x):
        tumor_out = self.base_net(x)
        organ_logits = self.organ_head(self._feat.detach())
        return tumor_out, organ_logits


def _dice_loss_multich(logits, target, eps: float = 1e-5):
    probs = torch.sigmoid(logits)
    dims = (0,) + tuple(range(2, logits.ndim))
    inter = (probs * target).sum(dims)
    union = probs.sum(dims) + target.sum(dims)
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


class nnUNetTrainerOrganTracer(nnUNetTrainer):
    # nnU-Net's own __init__ introspects self.__init__'s signature via inspect.signature() + locals()
    # to auto-log init kwargs -- it needs the subclass to redeclare the exact same explicit
    # parameter names as the parent, *args/**kwargs breaks that introspection (KeyError: 'args').
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._has_organ_label = {p.stem for p in PSEUDOLABEL_DIR.glob("*.npz")}
        self.print_to_log_file(f"nnUNetTrainerOrganTracer: {len(self._has_organ_label)} cases have "
                               f"organ pseudo-labels; N_ORGANS={N_ORGANS}, "
                               f"lambda_lesion={LAMBDA_LESION}, lambda_organ={LAMBDA_ORGAN}")
        self._consecutive_collapse_epochs = 0

    def initialize(self):
        # nnU-Net's own initialize() unconditionally overwrites self.dataset_class via
        # infer_dataset_class() (scans the preprocessed folder's file extensions) -- setting it in
        # __init__ gets clobbered, so it has to be re-applied right after super().initialize().
        super().initialize()
        self.dataset_class = nnUNetDatasetOrganAware

    def build_network_architecture(self, *args, **kwargs):
        base_net = super().build_network_architecture(*args, **kwargs)
        return OrganHeadWrapper(base_net, N_ORGANS)

    def on_train_epoch_start(self):
        # LR_WARMUP_EPOCHS: see the constant's own comment. PolyLRScheduler.step() is a pure
        # function of the given epoch number (no internal state beyond that call, confirmed by
        # reading its source), so it's safe to skip calling it during warmup and resume normal
        # poly decay afterward -- this doesn't fight with or get overridden by the base schedule.
        if self.current_epoch < LR_WARMUP_EPOCHS:
            warmup_lr = self.initial_lr * (self.current_epoch + 1) / LR_WARMUP_EPOCHS
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = warmup_lr
            self.network.train()
            self.print_to_log_file('')
            self.print_to_log_file(f'Epoch {self.current_epoch}')
            self.print_to_log_file(f"Current learning rate (warmup): {np.round(warmup_lr, decimals=5)}")
            self.logger.log('lrs', warmup_lr, self.current_epoch)
        else:
            super().on_train_epoch_start()

    def set_deep_supervision_enabled(self, enabled: bool):
        # base implementation assumes self.network.decoder exists directly; ours is one level
        # deeper (self.network.base_net.decoder) since OrganHeadWrapper wraps the real network.
        mod = self.network.module if self.is_ddp else self.network
        mod.base_net.decoder.deep_supervision = enabled

    def _build_loss(self):
        def make_loss(weight_dice, weight_ce):
            loss = DC_and_CE_loss(
                {'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5, 'do_bg': False,
                 'ddp': self.is_ddp},
                {}, weight_ce=weight_ce, weight_dice=weight_dice,
                ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                weights[-1] = 0
                weights = weights / weights.sum()
                loss = DeepSupervisionWrapper(loss, weights)
            return loss

        self.loss_fdg = make_loss(1.0, 1.0)
        self.loss_psma = make_loss(2.0, 1.0)  # ADR-005 SS3/SS5, 2:1 Dice:CE for PSMA
        return self.loss_fdg

    def _split_tumor_organ(self, target):
        """target is either a single tensor (B, 1+N_ORGANS, ...) or a list of such tensors (one per
        deep-supervision scale). Returns (tumor_target, organ_target_full_res)."""
        if isinstance(target, list):
            tumor = [t[:, 0:1] for t in target]
            organ_full_res = target[0][:, 1:]
        else:
            tumor = target[:, 0:1]
            organ_full_res = target[:, 1:]
        return tumor, organ_full_res

    def _tracer_masks(self, keys, device):
        is_psma = torch.tensor([1.0 if k.startswith("psma") else 0.0 for k in keys], device=device)
        return is_psma.bool(), ~is_psma.bool()

    def _lesion_loss(self, tumor_out, tumor_target, keys):
        device = tumor_out[0].device if isinstance(tumor_out, list) else tumor_out.device
        psma_mask, fdg_mask = self._tracer_masks(keys, device)
        total, n = 0.0, 0
        for mask, loss_fn in ((fdg_mask, self.loss_fdg), (psma_mask, self.loss_psma)):
            if mask.sum() == 0:
                continue
            if isinstance(tumor_out, list):
                out_slice = [t[mask] for t in tumor_out]
                tgt_slice = [t[mask] for t in tumor_target]
            else:
                out_slice = tumor_out[mask]
                tgt_slice = tumor_target[mask]
            total = total + loss_fn(out_slice, tgt_slice) * mask.sum()
            n += mask.sum()
        return total / n

    def _organ_weight(self):
        """Linear warmup: 0 at epoch 0 -> LAMBDA_ORGAN at epoch ORGAN_WARMUP_EPOCHS and beyond.
        See the ORGAN_WARMUP_EPOCHS comment above for why this exists."""
        return LAMBDA_ORGAN * min(1.0, self.current_epoch / ORGAN_WARMUP_EPOCHS)

    def _organ_loss(self, organ_logits, organ_target, keys):
        # -1 = crop_and_pad_nd's out-of-bounds padding sentinel; not a valid organ label (see
        # module docstring). Treated as background/no-organ.
        organ_target = organ_target.clamp(min=0).float()
        has_label = torch.tensor([k in self._has_organ_label for k in keys], device=organ_logits.device)
        if has_label.sum() == 0:
            return torch.zeros((), device=organ_logits.device)
        # Boolean-select rather than multiply-by-mask: multiplying LOGITS by 0 gives sigmoid(0)=0.5,
        # not an excluded sample -- selection is the only correct way to drop unlabeled samples.
        logits_sel = organ_logits[has_label]
        target_sel = organ_target[has_label]
        bce = F.binary_cross_entropy_with_logits(logits_sel, target_sel)
        dice = _dice_loss_multich(logits_sel, target_sel)
        return bce + dice

    def train_step(self, batch: dict) -> dict:
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        keys = batch['keys']
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            tumor_out, organ_logits = self.network(data)
            tumor_target, organ_target = self._split_tumor_organ(target)
            lesion_loss = self._lesion_loss(tumor_out, tumor_target, keys)
            organ_loss = self._organ_loss(organ_logits, organ_target, keys)
            loss = LAMBDA_LESION * lesion_loss + self._organ_weight() * organ_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            base_norm, organ_norm = self._clip_grad_norm_separately()
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            base_norm, organ_norm = self._clip_grad_norm_separately()
            self.optimizer.step()

        return {'loss': loss.detach().cpu().numpy(),
                'lesion_loss': lesion_loss.detach().cpu().numpy(),
                'organ_loss': organ_loss.detach().cpu().numpy(),
                'base_grad_norm': base_norm, 'organ_grad_norm': organ_norm}

    def _clip_grad_norm_separately(self, max_norm: float = 12):
        # Added 2026-07-21: clipping self.network.parameters() as ONE combined group (the base
        # nnUNetTrainer's own behavior, inherited by the earlier version of this method) means
        # organ_head's gradient magnitude affects how hard the SHARED TRUNK's gradients get scaled
        # down, even though organ_head's input is detached (§6 -- that only stops organ_loss from
        # SOURCING gradient into the trunk; it says nothing about clip_grad_norm_'s combined-norm
        # computation, which operates on whatever parameter list it's given, mixing the two
        # unrelated gradient sources back together at the clipping step). Real-run evidence this
        # was likely at play: fold_0 (previously healthy, past both warmups) started a sustained,
        # monotonic Dice decline right around when organ_loss_weight neared/reached its full ramped
        # value (~epoch 20-21) -- exactly when organ_head's own gradient contribution would be
        # largest. Clipping base_net and organ_head separately makes this structurally impossible:
        # each group's clip decision now depends only on its own gradients.
        # Both norms are returned (added 2026-07-21, fold_0 A4500 investigation) and logged to the
        # CSV every epoch -- a spike in either norm right before a Dice collapse would be a much
        # earlier, more direct signal than waiting for Dice itself to drop, and would immediately
        # distinguish "organ head still destabilizing something" from "unrelated cause" if this
        # exact failure mode ever recurs.
        base_norm = torch.nn.utils.clip_grad_norm_(self.network.base_net.parameters(), max_norm)
        organ_norm = torch.nn.utils.clip_grad_norm_(self.network.organ_head.parameters(), max_norm)
        return float(base_norm), float(organ_norm)

    def validation_step(self, batch: dict) -> dict:
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        keys = batch['keys']
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            tumor_out, organ_logits = self.network(data)
            tumor_target, organ_target = self._split_tumor_organ(target)
            lesion_loss = self._lesion_loss(tumor_out, tumor_target, keys)
            organ_loss = self._organ_loss(organ_logits, organ_target, keys)
            loss = LAMBDA_LESION * lesion_loss + self._organ_weight() * organ_loss

        output = tumor_out[0] if isinstance(tumor_out, list) else tumor_out
        tgt = tumor_target[0] if isinstance(tumor_target, list) else tumor_target
        axes = [0] + list(range(2, output.ndim))
        output_seg = output.argmax(1)[:, None]
        predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
        predicted_segmentation_onehot.scatter_(1, output_seg, 1)
        del output_seg
        target_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
        target_clamped = tgt.clamp(min=0)
        target_onehot.scatter_(1, target_clamped.long(), 1)

        tp = (predicted_segmentation_onehot * target_onehot).sum(axes)
        fp = (predicted_segmentation_onehot * (1 - target_onehot)).sum(axes)
        fn = ((1 - predicted_segmentation_onehot) * target_onehot).sum(axes)
        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        # Drop the background channel (index 0) before it reaches on_validation_epoch_end's dice
        # computation -- matches the base nnUNetTrainer exactly (see its validation_step: "We are
        # not interested in the background Dice... [1:] in order to remove background"). Missing
        # this meant mean_fg_dice was actually averaging background dice (~0.999, trivially high,
        # dominant class) together with real tumor dice -- (0.999 + ~0) / 2 ~= 0.4995, which is
        # exactly the falsely-stable number both folds got stuck reporting while the real tumor
        # dice had actually collapsed toward 0. Confirmed by direct inference (see conversation
        # record 2026-07-21): epoch 50's checkpoint predicted zero tumor voxels on a real case with
        # 14k+ true tumor voxels, despite reporting "mean_fg_dice" ~0.4995 -- the metric was masking
        # the collapse, not just failing to detect it.
        tp_hard, fp_hard, fn_hard = tp_hard[1:], fp_hard[1:], fn_hard[1:]

        return {'loss': loss.detach().cpu().numpy(),
                'lesion_loss': lesion_loss.detach().cpu().numpy(),
                'organ_loss': organ_loss.detach().cpu().numpy(),
                'tp_hard': tp_hard,
                'fp_hard': fp_hard,
                'fn_hard': fn_hard,
                # Total predicted tumor voxels in this batch (tp+fp on the tumor channel). Added
                # 2026-07-21: the exact collapse seen twice now (methods doc SS6/SS6d) ends with the
                # network predicting ZERO tumor voxels anywhere -- Dice=0.0 is consistent with that
                # but ALSO with "predicting in the wrong place" (nonzero FP, zero TP). This field
                # disambiguates the two: it crashing to ~0 alongside Dice=0.0 confirms a true
                # collapse-to-background; staying nonzero while Dice=0.0 would point to a
                # localization problem instead, a different failure mode needing a different fix.
                'pred_fg_voxels': float(tp_hard.sum() + fp_hard.sum())}

    # --- Paper-facing metrics CSV -------------------------------------------------------------
    # One row per epoch, written incrementally (not held in memory and dumped at the end) so a
    # killed/preempted run still leaves a usable partial record. Deliberately raw numbers, no
    # plotting/styling here -- that happens later, from the CSV, so figure style can change
    # without re-running training (this is the whole point of writing it out this way).
    CSV_COLUMNS = [
        "epoch", "fold", "timestamp", "epoch_time_s", "learning_rate", "organ_loss_weight",
        "train_loss_total", "train_lesion_loss", "train_organ_loss",
        "val_loss_total", "val_lesion_loss", "val_organ_loss",
        "mean_fg_dice", "ema_fg_dice",
        # Added 2026-07-21 (fold_0 A4500 investigation) -- see the field-level comments on
        # _clip_grad_norm_separately and validation_step's pred_fg_voxels for why these exist.
        "train_base_grad_norm", "train_organ_grad_norm", "val_pred_fg_voxels",
    ]

    def _metrics_csv_path(self):
        return Path(self.output_folder) / "training_metrics.csv"

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        self._last_train_lesion_loss = float(np.mean([o['lesion_loss'] for o in train_outputs]))
        self._last_train_organ_loss = float(np.mean([o['organ_loss'] for o in train_outputs]))
        self._last_base_grad_norm = float(np.mean([o['base_grad_norm'] for o in train_outputs]))
        self._last_organ_grad_norm = float(np.mean([o['organ_grad_norm'] for o in train_outputs]))

    def on_validation_epoch_end(self, val_outputs):
        super().on_validation_epoch_end(val_outputs)
        self._last_val_lesion_loss = float(np.mean([o['lesion_loss'] for o in val_outputs]))
        self._last_val_organ_loss = float(np.mean([o['organ_loss'] for o in val_outputs]))
        self._last_val_pred_fg_voxels = float(np.sum([o['pred_fg_voxels'] for o in val_outputs]))

    def on_epoch_end(self):
        epoch_idx = self.current_epoch  # super().on_epoch_end() increments this at the very end
        super().on_epoch_end()  # unchanged nnU-Net behavior: checkpointing, best-tracking, progress.png

        # CHECKPOINT_BEST_IGNORE_EPOCHS: see the constant's own comment. Resetting _best_ema to None
        # after super()'s call re-arms the base trainer's own "if self._best_ema is None or new EMA
        # is bigger" comparison for next epoch -- during this window every epoch's own EMA
        # unconditionally becomes the new "best" (a few extra harmless checkpoint_best.pth
        # overwrites), so by the time the window ends, best-tracking has a real, recent baseline
        # instead of an artificially-inflated epoch-0 value blocking every later legitimate epoch.
        if epoch_idx < CHECKPOINT_BEST_IGNORE_EPOCHS:
            self._best_ema = None

        # NUMBERED_SNAPSHOT_EVERY_EPOCHS: see the constant's own comment -- a permanent, never-
        # overwritten checkpoint every N epochs, so a later official-metric check can always recover
        # the real best epoch instead of whatever happens to still exist in checkpoint_latest.pth.
        if (epoch_idx + 1) % NUMBERED_SNAPSHOT_EVERY_EPOCHS == 0:
            # save_checkpoint() unconditionally writes 'current_epoch': self.current_epoch + 1 (nnU-
            # Net's own convention -- see nnUNetTrainer.save_checkpoint -- designed for being called
            # BEFORE self.current_epoch's own post-epoch increment). super().on_epoch_end() above has
            # already incremented it once, so calling save_checkpoint() here directly double-
            # increments the saved current_epoch, producing a snapshot whose current_epoch is 2 ahead
            # of its own internal logger-list lengths. Found the hard way 2026-07-24: resuming
            # --continue_training from such a snapshot (after a real training collapse forced a
            # rollback to one) crashed immediately with IndexError inside nnU-Net's own EMA logger
            # (nnunet_logger.py's `self.my_fantastic_logging['ema_fg_dice'][epoch - 1]`), since the
            # restored current_epoch pointed one epoch past what the restored logger lists actually
            # cover. Temporarily restore current_epoch to its pre-increment value for the save so the
            # snapshot's current_epoch stays consistent and safe to resume from directly.
            _real_current_epoch = self.current_epoch
            self.current_epoch = epoch_idx
            self.save_checkpoint(str(Path(self.output_folder) / f"checkpoint_epoch_{epoch_idx}.pth"))
            self.current_epoch = _real_current_epoch

        # epoch_end_timestamps is only appended INSIDE super().on_epoch_end() (its first line) --
        # must read it after calling super(), not before (IndexError: list index out of range).
        epoch_time_s = (self.logger.my_fantastic_logging['epoch_end_timestamps'][-1]
                        - self.logger.my_fantastic_logging['epoch_start_timestamps'][-1])

        csv_path = self._metrics_csv_path()
        write_header = not csv_path.exists()
        row = {
            "epoch": epoch_idx,
            "fold": self.fold,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "epoch_time_s": round(epoch_time_s, 3),
            "learning_rate": self.logger.my_fantastic_logging['lrs'][-1],
            "organ_loss_weight": LAMBDA_ORGAN * min(1.0, epoch_idx / ORGAN_WARMUP_EPOCHS),
            "train_loss_total": self.logger.my_fantastic_logging['train_losses'][-1],
            "train_lesion_loss": self._last_train_lesion_loss,
            "train_organ_loss": self._last_train_organ_loss,
            "val_loss_total": self.logger.my_fantastic_logging['val_losses'][-1],
            "val_lesion_loss": self._last_val_lesion_loss,
            "val_organ_loss": self._last_val_organ_loss,
            "mean_fg_dice": self.logger.my_fantastic_logging['mean_fg_dice'][-1],
            "ema_fg_dice": self.logger.my_fantastic_logging['ema_fg_dice'][-1],
            "train_base_grad_norm": self._last_base_grad_norm,
            "train_organ_grad_norm": self._last_organ_grad_norm,
            "val_pred_fg_voxels": self._last_val_pred_fg_voxels,
        }
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        # Greppable early-warning line (added 2026-07-21, A4500 fold_0 investigation) -- lets a
        # supervising process/script `grep COLLAPSE_WARNING` the raw training log instead of having
        # to re-parse the CSV to notice a recurrence of the SS6/SS6d failure mode.
        if row["mean_fg_dice"] == 0.0:
            self.print_to_log_file(
                f"COLLAPSE_WARNING epoch={epoch_idx} mean_fg_dice=0.0 "
                f"val_pred_fg_voxels={row['val_pred_fg_voxels']:.1f} lr={row['learning_rate']:.6f} "
                f"base_grad_norm={row['train_base_grad_norm']:.3f} "
                f"organ_grad_norm={row['train_organ_grad_norm']:.3f}")
            self._consecutive_collapse_epochs += 1
        else:
            self._consecutive_collapse_epochs = 0

        # Added 2026-07-23, after fold_1's from-scratch run collapsed to exactly 0.0 dice /
        # 0 predicted voxels for 59 STRAIGHT epochs (65-123) completely undetected -- the
        # COLLAPSE_WARNING log line above already existed and fired correctly every single one of
        # those epochs, but a supervising process/agent simply wasn't checking during that window,
        # so ~5 hours of GPU time were spent computing nothing useful before anyone noticed. This
        # is not a fix for whatever caused the collapse itself (root cause not conclusively
        # identified -- grad norms were unremarkable at onset, this doesn't look like a recurrence
        # of any of the five previously-documented bugs; most likely explanation is this task's
        # extreme class imbalance making "always predict background" a real, occasionally-entered
        # attractor that plain SGD doesn't reliably escape once in it) -- it's a safety net against
        # the DAMAGE a collapse causes when nobody is watching: halt training loudly and immediately
        # once the pattern is unambiguous, rather than silently burning compute for hours. A process
        # exit is impossible to miss on the next check, unlike a CSV row that has to be read to
        # notice. Threshold (5) matches the severity already used to call earlier collapses
        # concerning (methods doc SS6d) -- long enough to not false-trigger on ordinary noisy
        # epochs (raw dice hitting 0.0 once by chance is unremarkable, see e.g. fold_1 epoch 2),
        # short enough to cap wasted compute at ~25-30 minutes instead of hours.
        if self._consecutive_collapse_epochs >= 5:
            self.print_to_log_file(
                f"COLLAPSE_HALT: {self._consecutive_collapse_epochs} consecutive epochs of "
                f"mean_fg_dice=0.0 -- stopping training now rather than continuing to burn compute "
                f"on a collapsed run. Resume from checkpoint_best.pth (the last real pre-collapse "
                f"state), not checkpoint_latest.pth (already inside the collapse).")
            raise RuntimeError(
                f"Training halted: {self._consecutive_collapse_epochs} consecutive epochs of "
                f"exactly 0.0 mean_fg_dice (collapse-to-background). See training log for detail; "
                f"resume from checkpoint_best.pth, not checkpoint_latest.pth.")

    def load_pretrained_for_organ_head(self, checkpoint_path: str):
        """Loads the shipped fold_0 checkpoint's weights into base_net, leaving organ_head randomly
        initialized (strict=False -- the checkpoint has no organ_head keys at all, since it was
        trained without this auxiliary task). Call this AFTER initialize(), before run_training(),
        for the fold_0 warm-start only -- fold_1 trains fully from scratch (ADR-008), skip this."""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = ckpt['network_weights']
        missing, unexpected = self.network.base_net.load_state_dict(state_dict, strict=True)
        self.print_to_log_file(f"Warm-start: loaded base_net from {checkpoint_path} "
                               f"(organ_head left randomly initialized).")
