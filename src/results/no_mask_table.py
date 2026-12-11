"""Performance on the full clean volumes (no masking) by model and VQA task (Table S-1).

Run: python src/results/no_mask_table.py --cohort shared
By default, include all model directories under experiments/. Missing judgment
files produce empty model rows. Use --models to select which results to load.
All tables retain the complete model roster, with dashes for unavailable results.
Writes no_mask_table.csv and no_mask_table.tex from all unique valid no_mask judgments.
"""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.results.comparison_table import MATCH_FIELDS, matching_key
from src.results.masking_table import MODEL_LABELS, _latex_escape, load_judgments
from src.results.output_paths import BENCHMARK_ROOT, COHORT_DIRS, COHORT_FILES
import pandas as pd

from src.results.table_colors import color_prefix, ABSOLUTE_COLOR_CAPTION

from src.results.table_conventions import (
    AVERAGE_LABEL, TASK_LABELS, ordered_tasks, full_model_order, ordered_models,
)
from src.results.table_display import (
    add_averages, add_display_arguments, latex_model_rule, latex_tabular_header,
    metric_caption, visible_metrics,
)
from src.results.table_scores import COUNT_COLUMNS, METRICS, judgment_counts, with_scores


TABLE_NAME = "no_mask_table"
CONDITION = "no_mask"


def build_no_mask_table(rows):
    observations = []
    for row in rows:
        if row["perturbation"].strip() != CONDITION:
            continue
        observations.append({
            "model": row["model"], "question_type": row["question_type"],
            "key": matching_key(row, MATCH_FIELDS),
            "label": row.get("judge_label") if not row.get("error") and
                     row.get("evaluation_status") != "skipped_model_error" else None,
        })
    frame = pd.DataFrame(observations, columns=["model", "question_type", "key", "label"])
    # Follow the comparison tables' policy for ambiguous duplicate inputs.
    frame = frame.drop_duplicates("key", keep=False)
    frame = frame.loc[frame["label"].isin(["correct", "incorrect", "abstention"])]
    results = []
    for (model, task), group in frame.groupby(["model", "question_type"]):
        results.append({"model": model, "question_type": task, "N": len(group),
                        **judgment_counts(group["label"])})
    columns = ["model", "question_type", "N", *COUNT_COLUMNS]
    return with_scores(pd.DataFrame(results, columns=columns))


def task_order(table):
    return ordered_tasks(set(list(TASK_LABELS)[:4]) | set(table["question_type"]))


def format_table(table, models, *, include_averages=False, exclude_acc_ans=False):
    models = full_model_order(set(models) | set(table["model"]))
    tasks = task_order(table)
    if include_averages:
        table = add_averages(table)
        tasks.append(AVERAGE_LABEL)
        models.append(AVERAGE_LABEL)
    metrics = visible_metrics(exclude_acc_ans)
    columns = pd.MultiIndex.from_product([tasks, metrics], names=["QA type", "Metric"])
    view = table.rename(columns={f"{metric} (%)": metric for metric in METRICS})
    wide = view.pivot(index="model", columns="question_type", values=list(metrics))
    wide = wide.swaplevel(0, 1, axis="columns").reindex(index=models, columns=columns)
    return wide.apply(lambda column: column.map(
        lambda value: "—" if pd.isna(value) else f"{value:.1f}")).reset_index()


def format_latex_table(table, models, use_colors=False, *,
                       include_averages=False, exclude_acc_ans=False):
    models = full_model_order(set(models) | set(table["model"]))
    tasks = task_order(table)
    if include_averages:
        table = add_averages(table)
        tasks.append(AVERAGE_LABEL)
        models.append(AVERAGE_LABEL)
    metrics = visible_metrics(exclude_acc_ans)
    ranked_models = table.loc[table["model"].isin(models) & table["model"].ne(AVERAGE_LABEL)]
    rank_styles = {}
    for task, group in ranked_models.groupby("question_type"):
        for metric in metrics:
            values = {f"{value:.1f}" for value in group[f"{metric} (%)"].dropna()}
            ordered = sorted(values, key=float, reverse=metric != "abstention_rate")
            rank_styles[task, metric] = dict(zip(ordered, (r"\textbf", r"\underline")))
    caption = "Performance of each model on the full clean volumes across VQA tasks. "
    label = CONDITION
    caption += "Acc: accuracy; Acc ans: accuracy among answered questions; Abst: abstention rate."
    caption = metric_caption(caption, exclude_acc_ans)
    if use_colors:
        caption += ABSOLUTE_COLOR_CAPTION
    lines = [r"\begin{table}[H]", r"\centering",
             r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.8}",
             rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             r"\resizebox{\textwidth}{!}{%"]
    lines.extend(latex_tabular_header(
        ["Model"], tasks, metrics, _latex_escape, metric_sample=r"\textbf{100.0}",
    ))
    for index, model in enumerate(models):
        cells = [_latex_escape(MODEL_LABELS.get(model, model))]
        for task in tasks:
            matches = table.loc[table["model"].eq(model) & table["question_type"].eq(task)]
            accuracy = matches.iloc[0]["accuracy (%)"] if not matches.empty else float("nan")
            for metric in metrics:
                value = matches.iloc[0][f"{metric} (%)"] if not matches.empty else float("nan")
                if pd.isna(value):
                    cells.append("--")
                    continue
                score = f"{value:.1f}"
                command = rank_styles[task, metric].get(score) if model != AVERAGE_LABEL else None
                if command:
                    score = rf"{command}{{{score}}}"
                cells.append(color_prefix(value, accuracy - 50, "accuracy", use_colors) + score)
        lines.append(" & ".join(cells) + r" \\")
        if index < len(models) - 1:
            lines.append(latex_model_rule(models[index + 1]))
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def save_model_table(models, cohort, benchmark_root=BENCHMARK_ROOT,
                     exclude_anatomies=(), output_dir=None, *, use_colors=False,
                     **display_options):
    models = [models] if isinstance(models, str) else list(dict.fromkeys(models))
    root = Path(benchmark_root)
    results_root = Path(output_dir).expanduser() if output_dir is not None else root / "results"
    input_root = root / "experiments"
    input_name = COHORT_FILES[cohort]
    result_dir = results_root / COHORT_DIRS[cohort]
    table_name = TABLE_NAME
    rows = []
    for model in models:
        path = input_root / model / "qa_facts" / input_name
        if not path.is_file():
            print(f"Unavailable judgments for {model}: {path}")
            continue
        model_rows = load_judgments([path], exclude_anatomies, report_exclusions=True)
        if any(row["model"] != model for row in model_rows):
            raise ValueError(f"Judgment file contains rows for a model other than {model}")
        rows.extend(model_rows)
    table = build_no_mask_table(rows)
    output = result_dir / "csv" / f"{table_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    format_table(table, models, **display_options).to_csv(output, index=False)
    latex_output = result_dir / "latex" / f"{table_name}.tex"
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    latex_output.write_text(
        format_latex_table(table, models, use_colors=use_colors, **display_options),
        encoding="utf-8",
    )
    return table, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--cohort", choices=COHORT_FILES, default="shared")
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--exclude-anatomies", nargs="+", default=[])
    parser.add_argument("--use-colors", action="store_true",
                        help="Shade LaTeX cells by absolute performance (requires xcolor[table])")
    add_display_arguments(parser)
    args = parser.parse_args()
    models = args.models
    if models is None:
        available = sorted(path.name for path in (args.benchmark_root / "experiments").iterdir()
                           if path.is_dir())
        models = [model for model in MODEL_LABELS if model in available]
        models += [model for model in available if model not in models]
    if not models:
        parser.error("No model directories found for the selected cohort")
    _, output = save_model_table(models, args.cohort, args.benchmark_root,
                                 args.exclude_anatomies, args.output_dir, use_colors=args.use_colors,
                                 include_averages=args.include_averages,
                                 exclude_acc_ans=args.exclude_acc_ans)
    print(f"Saved: {output}")
    print(f"Saved: {output.parent.parent / 'latex' / output.with_suffix('.tex').name}")


if __name__ == "__main__":
    main()
