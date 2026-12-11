#!/usr/bin/env bash
# Shared shell defaults. Export overrides before invoking a launcher.
PHANTOM_ANATOMY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export DATA_ROOT="${DATA_ROOT:-$PHANTOM_ANATOMY_ROOT/workspace}"
export BENCHMARK_ROOT="${BENCHMARK_ROOT:-$DATA_ROOT/benchmarking/our_v3_qa_level}"
export MODEL_ROOT="${MODEL_ROOT:-$DATA_ROOT/models/mllms}"
export ENV_ROOT="${ENV_ROOT:-$DATA_ROOT/envs}"
export SEGMENTATION_MODEL_ROOT="${SEGMENTATION_MODEL_ROOT:-$DATA_ROOT/segmentations}"
export PYTHON="${PYTHON:-python}"
SHARED_COHORT_DIR="$BENCHMARK_ROOT/cohorts/shared_cohort"

model_python() {
  local environment
  case "$1" in
    ctchat) environment=ctchat_vlm ;;
    m3d|merlin|radfm) environment="${1}_vlm" ;;
    lingshu) environment=medevalkit_vlm ;;
    medgemma) environment=medgemma_vlm ;;
    med3dvlm|nv_reason_ct|vila_m3) environment="$1" ;;
    gpt6.1sol) command -v "$PYTHON"; return ;;
    *) echo "Unknown model: $1" >&2; return 2 ;;
  esac
  local interpreter="$ENV_ROOT/$environment/bin/python"
  if [[ ! -x "$interpreter" ]]; then
    echo "Missing model environment: $interpreter. See src/models/README.md." >&2
    return 1
  fi
  printf '%s\n' "$interpreter"
}

FILTRATION_ROOT="$BENCHMARK_ROOT/dataset_filtration"
SHARED_INPUT="$SHARED_COHORT_DIR/qa_facts/03_blank_image_correct_answer_majority_full_input.jsonl"
