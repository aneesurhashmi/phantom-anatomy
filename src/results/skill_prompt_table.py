"""Compare masked CT responses with and without the skill prompt on paired judgments.

Run: python src/results/skill_prompt_table.py
Exports a numeric CSV and a LaTeX table for the shared skill cohort.
"""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import MATCH_FIELDS, build_comparison_table
from src.results.masking_table import MASKS, format_latex_table, load_judgments
from src.results.output_paths import BENCHMARK_ROOT, csv_output_dir
from src.results.table_colors import add_comparison_color_arguments
from src.results.table_conventions import AVERAGE_LABEL, MODEL_LABELS
from src.results.table_scores import COUNT_COLUMNS, REFERENCE_COUNT_COLUMNS, with_scores

import pandas as pd


TABLE_NAME = "skill_prompt_table"
JUDGMENT_FILENAME = "shared_cohort_intersection_all_experiments_skill_prompt_1000_llm.jsonl"
REFERENCES = {f"{mask}_skill": mask for mask in MASKS}
MASK_LABELS = {"background_masking": "Background", "anatomy_masking": "Anatomy"}
POOLED_TASK = "All tasks"


def build_skill_table(rows, models):
    """Score each skill condition against its no-skill equivalent, then pool by mask."""
    table = build_comparison_table(
        rows, REFERENCES.get, match_fields=(*MATCH_FIELDS, "perturbation_seed"),
    )
    count_columns = ["N", *COUNT_COLUMNS, *REFERENCE_COUNT_COLUMNS]
    index = pd.MultiIndex.from_product([models, REFERENCES], names=["model", "perturbation"])
    pooled = (table.groupby(["model", "perturbation"])[count_columns].sum()
              .reindex(index, fill_value=0).reset_index().assign(question_type=POOLED_TASK))
    table = pd.concat([table, with_scores(pooled, comparison=True)], ignore_index=True)
    averages = (table.groupby(["perturbation", "question_type"], as_index=False)[count_columns]
                .sum().assign(model=AVERAGE_LABEL))
    table = pd.concat([table, with_scores(averages, comparison=True)], ignore_index=True)
    table["reference_perturbation"] = table["perturbation"].map(REFERENCES)
    columns = ["model", "perturbation", "reference_perturbation", "question_type", *count_columns]
    return table.loc[:, [*columns, *table.columns.difference(columns, sort=False)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS),
                        help="Models to include (default: all ten benchmark models)")
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT,
                        help="Benchmark directory containing experiments/")
    parser.add_argument("--output-dir", type=Path,
                        help="Results root (default: <benchmark-root>/results)")
    parser.add_argument("--exclude-acc-ans", action="store_true",
                        help="Hide accuracy among answered questions in the LaTeX table")
    add_comparison_color_arguments(parser)
    args = parser.parse_args()

    models = list(dict.fromkeys(args.models))
    rows = []
    for model in models:
        path = args.benchmark_root / "experiments" / model / "qa_facts" / JUDGMENT_FILENAME
        if not path.is_file():
            print(f"Unavailable judgments for {model}: {path}")
            continue
        model_rows = load_judgments([path])
        if any(row["model"] != model for row in model_rows):
            raise ValueError(f"Judgment file contains rows for a model other than {model}: {path}")
        rows.extend(model_rows)

    table = build_skill_table(rows, models)
    output = csv_output_dir("shared", args.benchmark_root, args.output_dir)
    csv_path = output / f"{TABLE_NAME}.csv"
    latex_path = output.parent / "latex" / f"{TABLE_NAME}.tex"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex_table(
        table.rename(columns={"reference_perturbation": "masking"}), label="tab:skill-prompt",
        mask_labels=MASK_LABELS, summary_task=POOLED_TASK,
        caption=("Masked CT VQA with the skill prompt. Each cell shows the skill-prompt percentage "
                 "with the change in percentage points below it. The comparison uses the same mask "
                 "without the skill prompt. "
                 "Both scores use the same judged questions. The All tasks column pools those pairs "
                 "within each masking setting. Average rows pool matched pairs across models. "
                 "Acc: accuracy; Acc ans: accuracy among answered "
                 "questions; Abst: abstention rate. Dashes indicate unavailable scores."),
        use_colors=args.use_colors, color_by_difference=args.color_by_difference,
        exclude_acc_ans=args.exclude_acc_ans,
    ), encoding="utf-8")

    summary = table.loc[table["question_type"].eq(POOLED_TASK), [
        "model", "reference_perturbation", "N", "reference accuracy (%)", "accuracy (%)", "Δ accuracy (pp)",
    ]].rename(columns={"reference_perturbation": "masking", "N": "judged pairs",
                       "reference accuracy (%)": "no-skill accuracy (%)", "accuracy (%)": "skill accuracy (%)"})
    summary["masking"] = summary["masking"].map(MASK_LABELS)
    print(summary.to_string(index=False, float_format="%.1f", na_rep="—"))
    print(f"Saved: {csv_path}")
    print(f"Saved: {latex_path}")


if __name__ == "__main__":
    main()
