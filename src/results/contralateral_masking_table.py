"""Compare contralateral masking with anatomy masking on matched questions."""

from functools import partial

from src.results.comparison_table import MATCH_FIELDS, format_latex_table, run_cli, save_model_table


save_contralateral_table = partial(
    save_model_table,
    table_name="contralateral_masking_table",
    reference_for={"contralateral_masking": "anatomy_masking"}.get,
    match_fields=tuple(field for field in MATCH_FIELDS if field not in {"anatomy", "mask_path"}),
    supplemental_condition="contralateral_masking",
    latex_formatter=partial(
        format_latex_table,
        label="tab:contralateral-masking",
        condition_label="Masking",
        condition_display=lambda _: "Contralateral masking",
        caption=(
            "Contralateral masking versus anatomy masking on matched CT questions "
            "with the same slice selection. Each cell shows the percentage and change "
            "in percentage points relative to anatomy masking."
        ),
    ),
)


if __name__ == "__main__":
    run_cli(__doc__, save_contralateral_table)
