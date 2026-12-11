"""Compare anatomy perturbation and full-image perturbation on matched CT VQA questions.

Run: python -m src.results.anatomy_vs_full_image_perturbation_table --models m3d ctchat --cohort shared
Each cell gives the anatomy perturbation score and the difference from the full-image perturbation.
"""

import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import build_comparison_table, format_latex_table, run_cli
from src.results.comparison_table import save_model_table as _save_model_table
from src.results.table_conventions import condition_label

TABLE_NAME = "anatomy_vs_full_image_perturbation_table"
ROI_PREFIX = "anatomy_perturbation"
EXCLUDED_QUESTION_TYPES = ("anatomy_identification-present", "anatomy_identification-missing")
FULL_IMAGE_REFERENCES = {
    f"{ROI_PREFIX},{operation}": operation
    for operation in ("noise", "motion", "partial_volume", "gaussian_blur", "cupping")
}


def format_anatomy_vs_full_image_latex_table(table, **display_options):
    caption = (
        "Target-anatomy versus full-image perturbations across VQA tasks. Both "
        "conditions retain the entire CT without masking. Each cell shows the target-anatomy "
        "percentage and its change in percentage points relative to the same "
        "perturbation applied to the full image on matched judged questions. "
        "Acc: accuracy; Acc ans: accuracy among answered questions; Abst: abstention rate. "
        "Dashes indicate unavailable values."
    )
    return format_latex_table(
        table, label="tab:anatomy-vs-full-image-perturbation", caption=caption,
        condition_display=lambda condition: condition_label(condition.removeprefix(f"{ROI_PREFIX},")),
        **display_options,
    )


build_perturbation_table = partial(
    build_comparison_table, reference_for=FULL_IMAGE_REFERENCES.get,
    exclude_question_types=EXCLUDED_QUESTION_TYPES,
)
save_model_table = partial(
    _save_model_table, table_name=TABLE_NAME, reference_for=FULL_IMAGE_REFERENCES.get,
    exclude_question_types=EXCLUDED_QUESTION_TYPES, latex_formatter=format_anatomy_vs_full_image_latex_table,
)


if __name__ == "__main__":
    run_cli(__doc__, save_model_table)
