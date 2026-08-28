# Model weights

The final ensemble uses:

| File | Training endpoint | SHA-256 |
|---|---:|---|
| `checkpoint_final.pth` | Fold 0, epoch 750 | `80ed35069dd488938e823b9a754e5d8186ff916aed09ca4106796ca7be06fe66` |
| `checkpoint_fold1_final.pth` | Fold 1, epoch 1850 | `469e62e5239dec494de049114c72627058d781bc3dd93fde5f921e7ed496af35` |

The binary files are distributed through the project release rather than ordinary Git history.
After downloading them, place both under `container/build_artifacts/`. The required `dataset.json`
and `nnUNetPlans.json` are already tracked in that directory.
