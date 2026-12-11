<div align="center">

# Phantom Anatomy: Who Needs a Scan When You Have Priors? Probing Visual Understanding in Medical MLLMs

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/full_paper.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://aneesurhashmi.github.io/projects/phantom-anatomy/)

</div>

Official code for *Phantom Anatomy*. Medical MLLMs often answer anatomy questions about a chest CT correctly even when that anatomy has been masked out of the scan, which shows they lean on priors rather than visual evidence.

## Overview

<p align="center"><img src="assets/fig2.png" alt="Phantom Anatomy framework: Fact2VQA, anatomical segmentation, PROBE perturbations and MLLM evaluation" width="100%"></p>
<p align="center"><em>Phantom Anatomy framework: Fact2VQA turns CT reports into VQA pairs, PROBE perturbs the segmented anatomy, and the MLLMs answer on the perturbed volume.</em></p>

The framework has three parts:

- [Fact2VQA](src/vqa/fact2vqa/README.md): an agentic pipeline that builds anatomy-specific VQA pairs from CT reports.
- [PROBE](src/probe/perturb.py) (PeRturbing anatOmy-Based Evidence): anatomy-targeted visual interventions (anatomy masking, background masking, slice shuffling and CT artifacts).
- Benchmarking of ten 2D and 3D MLLMs on six chest CT VQA tasks: anatomy status, findings grounding, laterality, sub-anatomy localization, and present- and missing-anatomy identification.

See [Naming](#naming) for how the paper's terms map to identifiers in the code.

## Dataset

[`dataset/vqa_sample.jsonl`](dataset/README.md) has 60 VQA pairs, 10 from each task, in the same format as the full benchmark. **The full dataset (3,568 VQA pairs) will be released soon.**

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set credentials and paths in `.env`. Python loads it automatically. For shell scripts, run `set -a; source .env; set +a`. By default, `DATA_ROOT` is `workspace/`.

## Data

Request [CT-RATE access](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE), set `HF_TOKEN`, and follow the dataset terms when using hosted models.

```bash
python -m src.data.ct_rate.download_ctrate --split valid --asset reports
python -m src.data.ct_rate.download_ctrate --split valid --asset volumes
```

Use `--revision` to pin the dataset and `--start-at` to resume downloads. Generate the [combined organ masks](src/segmentation/README.md) with:

```bash
python -m src.segmentation.reproduce
```

## Benchmark

<p align="center"><img src="assets/fig1.png" alt="Model answers on a chest CT with the target anatomy kept alone (background masking) or removed (anatomy masking)" width="100%"></p>
<p align="center"><em>Sub-anatomy localization with the target lung kept alone (background masking, left) or removed (anatomy masking, right). Nine of the ten models still give the correct lobe after the lung is masked out.</em></p>

Set up [model environments and API keys](src/models/README.md). Run each command with the same model list. The default uses all ten study models.

```bash
bash scripts/reproduce.sh data
bash scripts/reproduce.sh dataset_filtration
bash scripts/reproduce.sh cohorts
bash scripts/reproduce.sh infer
bash scripts/reproduce.sh judge
bash scripts/reproduce.sh report
```

To try the benchmark on the [sample cohort](dataset/README.md) instead of rebuilding it, replace `data`, `dataset_filtration` and `cohorts` with:

```bash
bash scripts/reproduce.sh sample_cohort
```

This reads the 60 sample VQA pairs from `dataset/vqa_sample.jsonl`, writes them where `infer` reads its input and runs the random baselines. CT volumes and masks still come from the [Data](#data) steps.

Blank-image filtering and correct-answer filtering each require a strict majority. Rerun `cohorts` to apply that rule to an existing run. For a trial, set `REPORT_LIMIT=2` for `data` and append `gpt6.1sol` to the remaining commands. Use a separate `BENCHMARK_ROOT` for trials or different judge settings.

Predictions and judgments go to `$BENCHMARK_ROOT/experiments/`. Tables and figures go to `$BENCHMARK_ROOT/results/`. The default benchmark root is `$DATA_ROOT/benchmarking/our_v3_qa_level`.

[Experiment protocol](experiments.md) · [Evaluation](src/evaluation/README.md)

## Naming

Code identifiers, condition names and output filenames follow the paper.

| Paper | Code |
| --- | --- |
| Fact2VQA (extractor, verifier, generator, judge agents) | `src/vqa/fact2vqa` (`extract`, `fact-judge`/`verify_facts`, `generate`, `qa-judge`/`audit`) |
| PROBE | `src/probe` |
| Dataset filtration: blank-image / correct-answer filtering | `run_dataset_filtration --filtration-condition blank_image` / `correct_answer` |
| Blank-image input | `blank_image` |
| No-mask setting (full clean volume, reference) | `no_mask` |
| Anatomy masking / background masking | `anatomy_masking` / `background_masking` |
| Full-image perturbation | `<artifact>`: `noise`, `motion`, `partial_volume`, `gaussian_blur`, `cupping` |
| Anatomy perturbation | `anatomy_perturbation,<artifact>` |
| Isolated anatomy perturbation | `background_masking,<artifact>` |
| Slice shuffling | `slice_shuffling` |
| Random masking (0–100%) | `run_random_masking_vqa`, `random_masking` |
| Contralateral masking | `run_contralateral_vqa`, `contralateral_masking` |
| Anatomy mask expansion (10%) | `anatomy_masking_expand_10pct`, `mask_expansion_table` |
| Skill prompt | `run_skill_prompt`, `skill_prompt` |
| Basic random / anatomy-aware random baselines | `run_random_baselines` (`basic_random`) / `--anatomy-aware` (`anatomy_aware_random`) |
| Present- / missing-anatomy identification | `anatomy_identification-present` / `anatomy_identification-missing` |

| Paper table | Module in `src/results` |
| --- | --- |
| S-1 Clean accuracy | `no_mask_table` |
| S-2 Random prediction baselines | `random_prediction_table` |
| S-3 Masking | `masking_table` |
| S-4 Contralateral masking | `contralateral_masking_table` |
| S-5 Slice shuffling | `slice_shuffling_table` |
| S-7 Full-image perturbation | `full_image_perturbation_table` |
| S-8 Target-anatomy versus full-image perturbation | `anatomy_vs_full_image_perturbation_table` |
| S-9 Isolated anatomy perturbation | `isolated_anatomy_perturbation_table` |
| S-10 Skill prompt | `skill_prompt_table` |
