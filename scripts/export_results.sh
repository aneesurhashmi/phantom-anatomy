#!/usr/bin/env bash
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PHANTOM_ANATOMY_ROOT"
export MPLBACKEND="${MPLBACKEND:-Agg}"
models=("$@")
results="$BENCHMARK_ROOT/results/shared_cohort"
model_flags=()
if (( ${#models[@]} )); then model_flags=(--models "${models[@]}"); fi
table_flags=(--include-averages --exclude-acc-ans)
color_flags=(--use-colors --color-by-difference)

# Table S-1: clean accuracy; S-2: random prediction baselines.
"$PYTHON" -m src.results.no_mask_table --cohort shared "${model_flags[@]}" "${table_flags[@]}"
"$PYTHON" -m src.results.random_prediction_table --baseline both --use-colors "${model_flags[@]}"
# Tables S-3, S-7, S-8, S-9 and S-5.
for table in masking_table full_image_perturbation_table anatomy_vs_full_image_perturbation_table \
    isolated_anatomy_perturbation_table slice_shuffling_table; do
  "$PYTHON" -m "src.results.$table" --cohort shared "${model_flags[@]}" "${table_flags[@]}" "${color_flags[@]}"
done

"$PYTHON" -m src.plotting.export_radar_radial --results-dir "$results/csv"
"$PYTHON" -m src.plotting.export_radar_radial --results-dir "$results/csv" --tables anatomy_vs_full_image_perturbation_table
"$PYTHON" -m src.plotting.export_cohort_plots
"$PYTHON" -m src.plotting.export_anatomy_identification "${model_flags[@]}"
"$PYTHON" -m src.plotting.export_answer_diversity
"$PYTHON" -m src.plotting.export_answer_diversity --by-task
"$PYTHON" -m src.plotting.export_answer_diversity --ground-truth
"$PYTHON" -m src.results.plot_mask_size_behavior --experiments-root "$BENCHMARK_ROOT/experiments" \
  --judge-model "${JUDGE_MODEL:-gpt-6-luna}" --judge-provider "${JUDGE_PROVIDER:-openai}" \
  --output-dir "$results/analysis" "${model_flags[@]}"
