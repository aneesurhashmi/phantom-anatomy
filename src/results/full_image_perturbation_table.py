"""Full-image perturbation without masking minus the full image (no_mask), by model and VQA task.

Run: python src/results/full_image_perturbation_table.py --models m3d ctchat --cohort shared
Saves results/{cohort}_cohort/csv/full_image_perturbation_table.csv under the benchmark root.
Each cell is metric % (difference in percentage points), using matched samples.
Slice shuffling is reported separately in slice_shuffling_table.py.
"""

import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import (
    build_comparison_table, format_table, run_cli, save_model_table as _save_model_table,
)

TABLE_NAME = "full_image_perturbation_table"
# Standalone operations in the current runner; keep aliases separate.
FULL_IMAGE_PERTURBATIONS = (
    "noise", "motion", "partial_volume", "gaussian_blur", "cupping",
    "noise_global", "motion_blur_global", "partial_volume_global", "blur_global",
    "cupping_global",
)


def reference_for(condition):
    return "no_mask" if condition in FULL_IMAGE_PERTURBATIONS else None


build_perturbation_table = partial(build_comparison_table, reference_for=reference_for)
save_model_table = partial(_save_model_table, table_name=TABLE_NAME, reference_for=reference_for)


if __name__ == "__main__":
    run_cli(__doc__, save_model_table)
