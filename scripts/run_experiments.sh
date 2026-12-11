#!/usr/bin/env bash
# Control experiments run on subsets of the shared cohort (paper Sec. 3.3, Supp. Sec. 5 and 7).
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PHANTOM_ANATOMY_ROOT"
phase="$1"
shift
models=("$@")
qa_dir="$SHARED_COHORT_DIR/qa_facts"
shared="$SHARED_INPUT"
contralateral="${shared%.jsonl}_contralateral.jsonl"
skill="$qa_dir/skill_prompt_1000_cohort.jsonl"
results="$BENCHMARK_ROOT/results/shared_cohort"
figures="$results/figures"
stem="shared_cohort_intersection_all_experiments"
conditions=(contralateral_masking mask_expansion_10pct random_masking skill_prompt_1000)

case "$phase" in
  experiment_inputs)
    "$PYTHON" -m src.bench.build_contralateral_cohort --input "$shared" --output "$contralateral"
    "$PYTHON" -m src.bench.run_skill_prompt prepare --models "${models[@]}" --output "$skill" --seed 42
    ;;
  experiments)
    for model in "${models[@]}"; do
      interpreter="$(model_python "$model")"
      output="$BENCHMARK_ROOT/experiments/$model/qa_facts/$stem"
      "$interpreter" -m src.bench.run_contralateral_vqa --model "$model" --input "$contralateral" \
        --output "${output}_contralateral_masking.jsonl" --skip-cohort-write
      "$interpreter" -m src.bench.run_masked_vqa --model "$model" --input "$shared" \
        --output "${output}_mask_expansion_10pct.jsonl" --perturbations anatomy_masking_expand_10pct
      "$interpreter" -m src.bench.run_random_masking_vqa --model "$model" --input "$shared" --output "${output}_random_masking.jsonl"
      "$interpreter" -m src.bench.run_skill_prompt run --model "$model" --input "$skill" --output "${output}_skill_prompt_1000.jsonl"
    done
    ;;
  judge_experiments)
    for model in "${models[@]}"; do
      for condition in "${conditions[@]}"; do
        input="$BENCHMARK_ROOT/experiments/$model/qa_facts/${stem}_$condition.jsonl"
        "$PYTHON" -m src.evaluation.llm_judge --provider "${JUDGE_PROVIDER:-openai}" \
          --model "${JUDGE_MODEL:-gpt-6-luna}" --batch-size 50 --input "$input"
      done
    done
    ;;
  report_experiments)
    export MPLBACKEND="${MPLBACKEND:-Agg}"
    "$PYTHON" -m src.results.masking_table --cohort shared --models "${models[@]}" \
      --include-averages --exclude-acc-ans --use-colors --color-by-difference
    "$PYTHON" -m src.plotting.export_mask_expansion_transitions --models "${models[@]}"
    "$PYTHON" -m src.results.skill_prompt_table --models "${models[@]}" --exclude-acc-ans --use-colors
    "$PYTHON" -m src.results.contralateral_masking_table --models "${models[@]}" \
      --include-averages --exclude-acc-ans --use-colors --color-by-difference
    "$PYTHON" -m src.plotting.export_radar_radial --results-dir "$results/csv" --tables contralateral_masking_table
    "$PYTHON" -m src.probe.preview_random_masking --input "$shared" --output "$figures/random_masking_preview.pdf"
    ;;
  *) echo "Unknown experiment command: $phase" >&2; exit 2 ;;
esac
