#!/usr/bin/env bash
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "$PHANTOM_ANATOMY_ROOT"

usage() {
  cat <<'HELP'
Usage: bash scripts/reproduce.sh PHASE [MODEL ...]

Phases in order: data, dataset_filtration, cohorts, infer, judge, report
Sample cohort: sample_cohort replaces data, dataset_filtration and cohorts
Experiment commands: experiment_inputs, experiments, judge_experiments, report_experiments
Defaults to all ten study models. See README.md for setup.
HELP
}

phase="${1:---help}"
if [[ "$phase" == --help || "$phase" == -h ]]; then
  usage
  exit 0
fi
shift
models=("$@")
if (( ${#models[@]} == 0 )); then
  models=(m3d merlin radfm gpt6.1sol med3dvlm medgemma nv_reason_ct ctchat vila_m3 lingshu)
fi

qa_dir="$DATA_ROOT/outputs/agentic_v3"
qa_source="$qa_dir/qa_facts.jsonl"
shared_input="$SHARED_INPUT"
stem="shared_cohort_intersection_all_experiments"
judge_provider="${JUDGE_PROVIDER:-openai}"
judge_model="${JUDGE_MODEL:-gpt-6-luna}"

judge() {
  "$PYTHON" -m src.evaluation.llm_judge --provider "$judge_provider" \
    --model "$judge_model" --batch-size 50 "$@"
}

case "$phase" in
  data)
    reports="${REPORTS_FILE:-$DATA_ROOT/data/ct_rate/dataset/radiology_text_reports/validation_reports.csv}"
    generated="$qa_dir/qa_facts_report_only.jsonl"
    "$PYTHON" -m src.vqa.fact2vqa --reports-file "$reports" \
      --output-file "$generated" --N "${REPORT_LIMIT:-500}" --workers 4 --save-every 5
    "$PYTHON" -m src.vqa.rule_based.qa_file --merge-input "$generated" \
      --output "$qa_source" --seed 0
    ;;
  dataset_filtration)
    judge_python="$(command -v "$PYTHON")"
    for model in "${models[@]}"; do
      interpreter="$(model_python "$model")"
      for condition in blank_image correct_answer; do
        "$interpreter" -m src.bench.run_dataset_filtration --model "$model" --input "$qa_source" \
          --output-dir "$FILTRATION_ROOT/$model/qa_facts" --filtration-condition "$condition" \
          --judge-python "$judge_python" --judge-model "$judge_model" --judge-provider "$judge_provider" \
          --seed 0
      done
    done
    ;;
  cohorts)
    vote_options=()
    if [[ -n "${CORRECT_ANSWER_MIN_VOTES:-}" ]]; then
      vote_options+=(--correct-answer-min-votes "$CORRECT_ANSWER_MIN_VOTES")
    fi
    "$PYTHON" -m src.bench.build_shared_cohort --source-input "$qa_source" --output "$shared_input" \
      --models "${models[@]}" "${vote_options[@]}"
    "$PYTHON" -m src.bench.run_random_baselines --input "$shared_input" --seed 0
    "$PYTHON" -m src.bench.run_random_baselines --input "$shared_input" --seed 0 --anatomy-aware
    ;;
  sample_cohort)
    "$PYTHON" -m src.bench.load_cohort --output "$shared_input"
    "$PYTHON" -m src.bench.run_random_baselines --input "$shared_input" --seed 0
    "$PYTHON" -m src.bench.run_random_baselines --input "$shared_input" --seed 0 --anatomy-aware
    ;;
  infer|judge)
    # The sample cohort ships without the full Fact2VQA source; check against it only when present.
    qa_source_option=()
    if [[ -f "$qa_source" ]]; then
      qa_source_option=(--qa-source "$qa_source")
    fi
    for model in "${models[@]}"; do
      filtration="$FILTRATION_ROOT/$model/qa_facts"
      input="$shared_input"
      output="$BENCHMARK_ROOT/experiments/$model/qa_facts/$stem.jsonl"
      if [[ "$phase" == infer ]]; then
        interpreter="$(model_python "$model")"
        "$interpreter" -m src.bench.run_masked_vqa --model "$model" --input "$input" \
          "${qa_source_option[@]}" --output "$output" --experiment-set configured --seed 0 \
          --reuse-from "$filtration/blank_image_predictions.jsonl" --reuse-from "$filtration/correct_answer_predictions.jsonl"
      else
        judge --input "$output" --output "${output%.jsonl}_llm.jsonl" \
          --reuse-from "$filtration/blank_image_judged.jsonl" --reuse-from "$filtration/correct_answer_judged.jsonl"
      fi
    done
    if [[ "$phase" == judge ]]; then
      judge --input "$BENCHMARK_ROOT/experiments/basic_random/qa_facts/shared_cohort_basic_random.jsonl"
      judge --input "$BENCHMARK_ROOT/experiments/anatomy_aware_random/qa_facts/shared_cohort_anatomy_aware_random.jsonl"
    fi
    ;;
  report)
    bash scripts/export_results.sh "${models[@]}"
    ;;
  experiment_inputs|experiments|judge_experiments|report_experiments)
    bash scripts/run_experiments.sh "$phase" "${models[@]}"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
