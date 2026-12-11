"""Shared cohort conventions and results output paths."""

from pathlib import Path
from src.bench.cohort_paths import DEFAULT_BENCHMARK_ROOT

BENCHMARK_ROOT = DEFAULT_BENCHMARK_ROOT
COHORT_FILES = {
    "shared": "shared_cohort_intersection_all_experiments_llm.jsonl",
}
COHORT_DIRS = {
    "shared": "shared_cohort",
}


def csv_output_dir(cohort, benchmark_root=BENCHMARK_ROOT, output_dir=None):
    """Return <results-root>/<cohort-directory>/csv."""
    results_root = (Path(output_dir).expanduser() if output_dir is not None
                    else Path(benchmark_root) / "results")
    return results_root / COHORT_DIRS[cohort] / "csv"
