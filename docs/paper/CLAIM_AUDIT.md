# Manuscript claim audit

Audited on 27 August 2026 against the preserved training logs, evaluation JSON, final trainer and
container code, the official AutoPET V repository at revision
`4a2026866bfacc812492cfc7e6a8c54ac3c4f703`, and the official challenge description.

## Material corrections made

- The organizer baseline was not trained with empty scribble channels. It used precomputed static
  foreground and background scribbles generated from ground-truth labels. Our contribution is
  model-error-derived corrective training, not teaching a previously unguided model what scribbles
  mean.
- The final nnU-Net trainers used 33% foreground patch oversampling. The earlier 67% value belonged
  to a small prototype and was not the final training configuration.
- Official ranking is based on separate AUC-Dice and AUC-DMM ranks, combined with equal weight. It
  is not a direct scalar average of the two AUC values.
- Interactive DMM tables now report mean per-case DMM reconstructed from the saved case-level JSON.
  The 323-case baseline comparison retains pooled lesion F1 and labels it as descriptive rather
  than the official challenge AUC-DMM.
- The lesion-free correction experiment differs from the released reference loop. Our harness
  allowed background corrections to false positives; the reference loop skips new corrections
  when ground truth is empty. The manuscript now presents this as a separate exploratory analysis.
- The fold-1 ensemble comparison uses a solo best checkpoint but two final checkpoints in the
  ensemble. Its improvement cannot be attributed solely to logit averaging, and the text now says
  so explicitly.
- Two shared-gradient organ-head runs produced all-background lesion predictions. This is an
  observed association, not proof that organ gradients alone caused the collapse. The submitted
  network detaches the auxiliary head and discards it at inference, so it is not organ-aware.

## Quantitative claims tied to preserved evidence

- Dataset: 1,611 studies, comprising 1,014 FDG and 597 PSMA studies; 513 FDG studies are
  lesion-free (50.6%).
- TotalSegmentator processing: 1,591 completed cases and 20 cases that did not finish within the
  configured time limit.
- Corrected fold-0 comparison, 323 cases: DSC 0.3351 to 0.6621; pooled DMM 0.5662 to 0.6509;
  TP 2,815 to 3,873; FP 1,590 to 2,490; FN 2,723 to 1,665.
- Fold-0 interactive pool, 123 cases: 75 lesion-positive and 48 lesion-free. Positive-case DSC
  rises from 0.6500 to 0.7447 and mean per-case DMM from 0.6098 to 0.6926. AUC-Dice is 3.5893 and
  AUC-DMM is 3.3150.
- Fold-1 validation, 322 cases: 218 lesion-positive and 104 lesion-free. Solo DSC rises from 0.6067
  to 0.6550 and mean per-case DMM from 0.5887 to 0.6277.
- Fold-1 pool ensemble: DSC 0.6294 to 0.6948 and mean per-case DMM 0.6106 to 0.6598. Near-perfect
  positive cases increase from 11 for the solo best checkpoint to 22 for the final-checkpoint
  ensemble, subject to the checkpoint and fold-overlap caveats above.
- Container-path latency: approximately 26 seconds for one model and 32 seconds for the ensemble.
- Realized cloud-compute expenditure: approximately US$220, as reported by the participant.

## Claims deliberately not made

- No leaderboard or hidden test-set performance is claimed.
- No clean ablation separates corrective training from tracer-specific loss weighting.
- No unbiased estimate of ensemble benefit is available because each model trained on the other
  fold's validation cases.
- Simulated corrections are not evidence of performance with real clinician scribbles.
- The auxiliary organ experiment did not improve the submitted lesion segmenter.

## Reference and typesetting checks

- Added primary references for nnU-Net, TotalSegmentator, the official AutoPET V baseline, and the
  official challenge ranking procedure.
- Checked the cited AutoPET III and IV paper metadata and the 2:1 PSMA Dice-to-cross-entropy claim.
- BibTeX completes without missing or duplicate citations. LaTeX has no undefined references and
  no overfull boxes. Remaining underfull-box warnings occur only in long bibliography URLs.
