#!/bin/bash
# Purpose: auto-restart fold_1 training past transient collapse-to-background events, without
# needing a human to notice and intervene each time.
#
# CONTEXT (see nnunet_organ_trainer.py's on_epoch_end for the full history): fold_1 (from-scratch,
# no warm-start, full 0.01 LR throughout) has now collapsed to exactly 0.0 mean_fg_dice on THREE
# separate occasions across this project's history -- once for 59 straight undetected epochs in the
# very first run (the "successful" run this restart is meant to reproduce), and twice more in a
# ~5-epoch window during two separate restart attempts. Root cause not conclusively identified
# (grad norms stay normal at onset each time) -- the leading theory is this task's severe class
# imbalance making "always predict background" a real, occasionally-entered attractor that plain
# SGD doesn't reliably escape once inside it. The trainer's own on_epoch_end already halts training
# (raises RuntimeError) after 5 consecutive collapsed epochs, capping wasted compute at ~25-30
# minutes per incident -- what this script adds is FAST, AUTOMATIC recovery (promote
# checkpoint_best.pth to checkpoint_latest.pth, truncate the metrics CSV to match, relaunch) so the
# GPU doesn't then sit idle for however long it takes a human to next check in. This is exactly the
# resume pattern that got the original run from its own 59-epoch collapse through to a real,
# ~700-epoch trained state -- just automated and much faster to react.
#
# Stops itself (does NOT loop forever) if: (a) training reaches the real target epoch count
# (checkpoint_final.pth's own current_epoch matches), (b) it exits with a NON-collapse error
# (something genuinely unexpected -- not blindly retried), or (c) MAX_RESTARTS collapse-triggered
# restarts have happened without reaching the target (a persistent, not-just-occasional instability
# would need a real fix, not more retries).
#
# Run from repo root, with .venv activated (this script itself activates it, so `bash
# scripts/session_02_baseline_segmentation/08_fold1_supervised_train.sh &` from repo root is enough).
# Must not run concurrently with any other GPU job.
set -uo pipefail
cd /workspace/AutoPETV || exit 1
source .venv/bin/activate

FOLD_DIR="results/nnUNet_results/Dataset999_AutoPETVFinetune/nnUNetTrainerOrganTracer__nnUNetPlans__3d_fullres/fold_1"
SCRATCH_LOG_DIR="/tmp/claude-0/-workspace-AutoPETV/fcf2d675-39ac-49e6-8784-54e6034efcb3/scratchpad"
SUPERVISOR_LOG="$SCRATCH_LOG_DIR/fold1_supervisor.log"
TARGET_EPOCHS=1500
MAX_RESTARTS=15
restart_count=0
attempt=0

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%S)Z $1" | tee -a "$SUPERVISOR_LOG"; }

get_current_epoch() {
    python3 -c "
import torch
try:
    c = torch.load('$1', map_location='cpu', weights_only=False)
    print(c.get('current_epoch'))
except Exception:
    print('NONE')
" 2>/dev/null
}

log "=== supervisor starting, target=$TARGET_EPOCHS, max_restarts=$MAX_RESTARTS ==="

while true; do
    attempt=$((attempt + 1))
    LOGFILE="$SCRATCH_LOG_DIR/fold1_supervised_attempt${attempt}.log"

    # Clean up any leftover processes/orphaned workers before launching -- a crashed run's
    # dataloader workers do not die with the main process (docs/03_nnunet_training_playbook.md SS1).
    pkill -9 -f "07_launch_finetune_training.py --fold 1" 2>/dev/null
    sleep 3

    if [ -f "$FOLD_DIR/checkpoint_latest.pth" ] || [ -f "$FOLD_DIR/checkpoint_final.pth" ]; then
        # REDUCED_LR added 2026-08-01: 3 of the first 5 collapse-triggered restarts all rolled back
        # to the EXACT SAME checkpoint (epoch_idx=41), and none of the attempts continuing from
        # there ever posted a new best EMA before eventually collapsing again -- real, repeated
        # evidence (not one-off bad luck) that the current, barely-decayed poly-decay LR at this
        # point (~0.0098, since the 1500-epoch horizon means very slow early decay) is too
        # aggressive for whatever's happening in this training regime. Same fix class already
        # validated for fold_0's own analogous warm-start collapse (nnunet_organ_trainer.py's
        # WARM_START_INITIAL_LR): give ALREADY-PARTIALLY-TRAINED weights a lower LR ceiling than a
        # fresh from-scratch run needs. 0.002 chosen because it's not arbitrary -- this exact run
        # already trained stably at ~0.002 during its own epoch 0-5 linear warmup, so it's a
        # demonstrated-safe value for this model/data, not a guess. Applies to every
        # --continue_training resume from here on (including future auto-recoveries), not just this
        # one -- if collapse recurs at some other point, the resume should still benefit from the
        # gentler ceiling rather than reverting to the full, repeatedly-risky 0.01 default.
        ARGS="--fold 1 --continue_training --num_epochs $TARGET_EPOCHS --save_every 25 --lr 0.002"
    else
        ARGS="--fold 1 --num_epochs $TARGET_EPOCHS --save_every 25"
    fi
    log "attempt $attempt: launching with args: $ARGS"
    python -u scripts/session_02_baseline_segmentation/07_launch_finetune_training.py $ARGS > "$LOGFILE" 2>&1
    EXIT_CODE=$?
    log "attempt $attempt: process exited with code $EXIT_CODE (log: $LOGFILE)"

    if [ -f "$FOLD_DIR/checkpoint_final.pth" ]; then
        CURRENT_EPOCH=$(get_current_epoch "$FOLD_DIR/checkpoint_final.pth")
        if [ "$CURRENT_EPOCH" = "$TARGET_EPOCHS" ]; then
            log "=== TRAINING COMPLETE: checkpoint_final.pth at epoch $TARGET_EPOCHS. Supervisor stopping. ==="
            break
        fi
    fi

    if grep -q "COLLAPSE_HALT" "$LOGFILE"; then
        restart_count=$((restart_count + 1))
        log "attempt $attempt: detected COLLAPSE_HALT (collapse-triggered restart #$restart_count/$MAX_RESTARTS)"
        if [ $restart_count -gt $MAX_RESTARTS ]; then
            log "=== STOPPING: exceeded $MAX_RESTARTS collapse-triggered restarts without reaching target. This looks like a persistent instability, not occasional bad luck -- needs a real fix (e.g. a lower LR ceiling or longer organ-loss ramp-in for fold_1), not more retries. Flagging for review. ==="
            break
        fi
        if [ ! -f "$FOLD_DIR/checkpoint_best.pth" ]; then
            log "=== STOPPING: COLLAPSE_HALT fired but no checkpoint_best.pth exists to recover from. Needs manual review. ==="
            break
        fi
        BEST_EPOCH=$(get_current_epoch "$FOLD_DIR/checkpoint_best.pth")
        if [ "$BEST_EPOCH" = "NONE" ]; then
            log "=== STOPPING: could not read checkpoint_best.pth's current_epoch. Needs manual review. ==="
            break
        fi
        BEST_EPOCH_IDX=$((BEST_EPOCH - 1))
        log "attempt $attempt: promoting checkpoint_best.pth (epoch_idx=$BEST_EPOCH_IDX) to checkpoint_latest.pth, truncating CSV"
        cp "$FOLD_DIR/training_metrics.csv" "$FOLD_DIR/training_metrics_collapse_restart${restart_count}_archive.csv"
        awk -F, -v e="$BEST_EPOCH_IDX" 'NR==1 || $1+0<=e' "$FOLD_DIR/training_metrics.csv" > "$FOLD_DIR/training_metrics_tmp.csv"
        mv "$FOLD_DIR/training_metrics_tmp.csv" "$FOLD_DIR/training_metrics.csv"
        cp "$FOLD_DIR/checkpoint_best.pth" "$FOLD_DIR/checkpoint_latest.pth"
        continue
    fi

    if [ $EXIT_CODE -eq 0 ]; then
        log "=== STOPPING: process exited cleanly (code 0) but did not reach target epoch -- unexpected, needs manual review. ==="
        break
    else
        log "=== STOPPING: process exited with code $EXIT_CODE, NOT a recognized collapse-halt -- unexpected error, needs manual review (check $LOGFILE). ==="
        break
    fi
done

log "=== supervisor exited ==="
