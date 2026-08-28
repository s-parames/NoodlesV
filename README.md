# NoodlesV

NoodlesV is Santiago Paramés-Estévez's submission to the AutoPET V challenge. It segments tumour
lesions in whole-body PET/CT and responds to foreground and background corrective scribbles. The
submitted model averages voxel logits from two nnU-Net models: a fold 0 model fine-tuned from the
challenge baseline and a fold 1 model trained from random initialization.

The project also evaluated anatomical supervision derived from TotalSegmentator pseudo-labels.
That branch was useful as a controlled experiment but did not improve the final validation score;
the submitted ensemble therefore uses the lesion-segmentation checkpoints described in the paper.

## Repository contents

- `container/`: Grand Challenge inference entry point, Dockerfile and organizer-like test harness
- `src/organ_supervision/`: organ pseudo-label generation and multi-task prototypes
- `src/training/`: dataset preparation, trainer, evaluation and ensemble scripts
- `src/interactive/`: corrective-example generation and interactive evaluation
- `evaluation/`: scripts used to generate the reported figures
- `results/`: compact JSON results for the final fold 0, fold 1 and ensemble comparisons
- `docs/paper/`: final manuscript, bibliography and cited figures
- `weights/`: checkpoint download and integrity information

Raw clinical data, generated volumes, private development notes and failed experimental artifacts
are intentionally excluded.

## Final container

The submitted container embeds both final checkpoints and performs a fresh ensemble prediction at
each interaction round using all accumulated foreground and background points.

To rebuild it, first place the files listed in `weights/README.md` under
`container/build_artifacts/`, together with the accompanying `dataset.json` and
`nnUNetPlans.json`, then run:

```bash
docker build -f container/Dockerfile -t noodlesv:latest .
```

The released challenge archive has SHA-256:

```text
b61ae68f5cedc431e91f6ba21080b3fed5fbfaa5914b0d10b6886e9a838e3046
```

## Results and scope

All reported numbers are internal validation results, not hidden challenge-test results. The paper
describes the split definitions, interactive simulation, limitations and selection of the final
ensemble. In particular, lesion-free scans remained the main error mode in internal evaluation.

## Manuscript

The final manuscript is available at `docs/paper/paper_draft.pdf`. It can be rebuilt from
`paper_draft.tex` with the included LNCS class and BibTeX style.

## License

Code is released under the MIT License. Dataset access and third-party software remain subject to
their respective terms.

## Citation

See `CITATION.cff`.
