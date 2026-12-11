# Experiment protocol

## Dataset filtration

The [data recipe](scripts/reproduce.sh) generates v3 Fact2VQA questions from the first 500 CT-RATE validation reports, adds present- and missing-anatomy identification questions, keeps the first 50 reports intact, and samples the rest with seed 42.

| Filter | `--filtration-condition` | CT input (condition) | Retained judgments |
| --- | --- | --- | --- |
| Blank-image filtering | `blank_image` | Volume filled with its minimum (`blank_image`) | Incorrect or abstention |
| Correct-answer filtering | `correct_answer` | Original volume (`no_mask`) | Correct or abstention |

Each model votes once per filter. The shared cohort requires a strict majority (τ = ⌊M/2⌋ + 1) independently in each filter, or six votes with ten models. Present- and missing-anatomy identification questions bypass filtration.

## PROBE

Each VQA pair contributes one score per condition, using the union of its referenced anatomy masks. Per-anatomy tables count a VQA pair under each referenced anatomy.

| Intervention | Code | Setting |
| --- | --- | --- |
| No masking (reference) | `no_mask` | Full volume |
| Background masking / anatomy masking | `background_masking` / `anatomy_masking` | Keep / remove target anatomy |
| Gaussian noise | `noise` | 450 HU standard deviation |
| Motion artifact | `motion` | Shift `(50, 3, 4)` voxels, weight 0.5 |
| Partial volume artifact | `partial_volume` | Thickness 25 on axis 2 |
| Gaussian blurring | `gaussian_blur` | Sigma `(50.5, 50.5, 0)` |
| Cupping artifact | `cupping` | 1050 HU |
| Slice shuffling | `slice_shuffling` | Axial permutation |

The [configured set](src/bench/run_masked_vqa.py) includes controls and CT artifacts applied to the isolated target anatomy (isolated anatomy perturbation), to the target anatomy within the full CT (anatomy perturbation), or to the full volume (full-image perturbation). Combined effects apply after masking and only to the visible region. Inference uses seed 0. Preview with `python -m src.probe --help`.

## Experiments

After `infer` and `judge`, run:

```bash
bash scripts/reproduce.sh experiment_inputs
bash scripts/reproduce.sh experiments
bash scripts/reproduce.sh judge_experiments
bash scripts/reproduce.sh report_experiments
```

The [experiment runner](scripts/run_experiments.sh) covers random masking at 20%, 50%, and 80% (Sec. 3.3; 0% and 100% are the no-mask and blank-image conditions), contralateral masking (Sec. 3.3), 10% anatomy mask expansion (Supp. Sec. 5) and the [skill prompt](prompts/benchmarking/skill_prompt.txt) (Supp. Sec. 7). The `cohorts` phase runs the basic random and anatomy-aware random baselines (Sec. 3.1).

## Judging

The default is OpenAI Decisions with `gpt-6-luna`. Batch size is 10 for dataset filtration and 50 for main judging. Set `JUDGE_PROVIDER` and `JUDGE_MODEL` together to change providers or models. See [metrics and paired analysis](src/evaluation/README.md).
