"""Background masking plus perturbation minus clean background masking.

Run: python src/results/isolated_anatomy_perturbation_table.py --models m3d ctchat --cohort shared
Saves results/{cohort}_cohort/csv/isolated_anatomy_perturbation_table.csv under the benchmark root.
Each cell is metric % (difference in percentage points), using matched samples.
The CT artifact is applied inside the retained target anatomy, with background masking throughout (isolated anatomy perturbation).
"""

import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import (
    build_comparison_table, format_isolated_anatomy_perturbation_latex_table,
    format_table, run_cli, save_model_table as _save_model_table,
)

TABLE_NAME = "isolated_anatomy_perturbation_table"
# Exclude masking/control markers and slice order, which has its own table.
EXCLUDED_STEPS = frozenset({
    "background_masking", "anatomy_masking", "no_mask", "anatomy_perturbation",
    "blank_image", "blank_image", "full_mask", "slice_shuffling", "",
})


def perturbation_steps(condition, prefix):
    steps = condition.split(",")
    if steps[0] != prefix or len(steps) < 2 or any(step in EXCLUDED_STEPS for step in steps[1:]):
        return None
    return ",".join(steps[1:])


def reference_for(condition):
    return "background_masking" if perturbation_steps(condition, "background_masking") else None


build_perturbation_table = partial(build_comparison_table, reference_for=reference_for)
save_model_table = partial(
    _save_model_table, table_name=TABLE_NAME, reference_for=reference_for,
    latex_formatter=format_isolated_anatomy_perturbation_latex_table,
)


if __name__ == "__main__":
    run_cli(__doc__, save_model_table)
