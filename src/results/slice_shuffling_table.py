"""Standalone slice shuffling minus the full image (no_mask), without masking or CT artifacts.

Run: python src/results/slice_shuffling_table.py --models m3d ctchat --cohort shared
Saves results/{cohort}_cohort/csv/slice_shuffling_table.csv under the benchmark root.
Each cell is metric % (difference in percentage points), using matched samples.
Shuffled slice positions differ by design, so slice_indices is excluded from
matching; QA, image, mask, run, and evaluator still match. This does not establish
identical sampled content for adapters that subsample slices.
Differences measure sensitivity to the runner's volume slice-order intervention.
"""

import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import (
    MATCH_FIELDS, build_comparison_table, format_slice_shuffling_latex_table,
    format_table, run_cli,
    save_model_table as _save_model_table,
)

TABLE_NAME = "slice_shuffling_table"
EXCLUDED_QUESTION_TYPES = ("anatomy_identification-missing", "anatomy_identification-present")
SLICE_MATCH_FIELDS = tuple(field for field in MATCH_FIELDS if field != "slice_indices")


def reference_for(condition):
    return "no_mask" if condition == "slice_shuffling" else None


build_perturbation_table = partial(build_comparison_table, reference_for=reference_for,
                                 match_fields=SLICE_MATCH_FIELDS,
                                 exclude_question_types=EXCLUDED_QUESTION_TYPES)
save_model_table = partial(_save_model_table, table_name=TABLE_NAME, reference_for=reference_for,
                           match_fields=SLICE_MATCH_FIELDS,
                           exclude_question_types=EXCLUDED_QUESTION_TYPES,
                           latex_formatter=format_slice_shuffling_latex_table)


if __name__ == "__main__":
    run_cli(__doc__, save_model_table)
