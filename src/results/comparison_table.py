"""Shared matched comparisons and CLI for perturbation tables."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

# Allow both direct execution and python -m src.results.comparison_table.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.bench.masked_vqa_models import model_input_type
from src.results.output_paths import COHORT_DIRS, csv_output_dir
from src.results.masking_table import (
    BENCHMARK_ROOT, COHORT_FILES, MATCH_FIELDS as QA_MATCH_FIELDS,
    MODEL_LABELS, _latex_escape, _masking_latex_score as _latex_score, load_judgments,
    format_metric_table,
)
import pandas as pd

from src.results.table_conventions import (
    AVERAGE_LABEL, TASK_LABELS, ordered_tasks, full_model_order, ordered_conditions,
    condition_label as display_condition_label,
)
from src.results.table_display import (
    add_averages, add_display_arguments, latex_model_rule, latex_tabular_header,
    metric_caption, visible_metrics,
)
from src.results.table_scores import (
    COUNT_COLUMNS, METRICS as METRICS, REFERENCE_COUNT_COLUMNS, judgment_counts, with_scores,
)

from src.results.table_colors import (
    add_comparison_color_arguments, color_prefix, comparison_accuracy_delta,
    comparison_color_caption,
)

# Keep the source anatomy mask path fixed across paired conditions.
MATCH_FIELDS = QA_MATCH_FIELDS + ("mask_path",)


def matching_key(row, match_fields=MATCH_FIELDS):
    """Hold QA, image, mask, slices, run, and evaluator fixed across conditions."""
    inputs = {field: row.get(field) for field in match_fields}
    inputs["subtype"] = row.get("subtype") or ""
    return json.dumps(inputs, sort_keys=True)


def build_comparison_table(rows, reference_for, match_fields=MATCH_FIELDS,
                           exclude_question_types=()):
    """Compare each selected condition against its own reference on unique valid pairs.

    Pool judgment counts before computing rates. Seeds and inference signatures
    are excluded from matching, as in the masking table.
    """
    rows = [row for row in rows if row["question_type"] not in exclude_question_types]
    comparisons = {}
    for row in rows:
        condition = ",".join(step.strip() for step in row["perturbation"].split(","))
        reference = reference_for(condition)
        if reference is not None:
            comparisons[condition] = reference
    conditions = set(comparisons) | set(comparisons.values())
    observations = []
    for row in rows:
        perturbation = ",".join(step.strip() for step in row["perturbation"].split(","))
        if perturbation not in conditions:
            continue
        observations.append({
            "model": row["model"], "perturbation": perturbation,
            "question_type": row["question_type"],
            "key": matching_key(row, match_fields),
            "label": row.get("judge_label") if not row.get("error") and
                     row.get("evaluation_status") != "skipped_model_error" else None,
        })
    frame = pd.DataFrame(observations, columns=["model", "perturbation", "question_type", "key", "label"])
    frame = frame.drop_duplicates(["perturbation", "key"], keep=False)
    frame = frame.loc[frame["label"].isin(["correct", "incorrect", "abstention"])]
    results = []
    perturbed = frame.loc[frame["perturbation"].isin(comparisons)]
    for (model, perturbation, task), group in perturbed.groupby(["model", "perturbation", "question_type"]):
        references = frame.loc[frame["perturbation"].eq(comparisons[perturbation]), ["key", "label"]]
        pairs = group.merge(references, on="key", suffixes=("", "_reference"), validate="one_to_one")
        results.append({
            "model": model, "perturbation": perturbation, "question_type": task, "N": len(pairs),
            **judgment_counts(pairs["label"]), **judgment_counts(pairs["label_reference"], "reference_"),
        })
    columns = ["model", "perturbation", "question_type", "N", *COUNT_COLUMNS, *REFERENCE_COUNT_COLUMNS]
    return with_scores(pd.DataFrame(results, columns=columns), comparison=True)


def format_table(table, include_missing_models=True, **display_options):
    return format_metric_table(table, "perturbation", include_missing_models=include_missing_models,
                               **display_options)


LATEX_TASKS = tuple(TASK_LABELS.items())
LATEX_CAPTION = (
    "Effect of different perturbations on models' performance across VQA tasks. Each cell shows the percentage metric value and difference w.r.t. the no-perturbation configuration. Acc: accuracy; Acc ans: accuracy among answered questions; Abst: abstention rate."
)
ANATOMY_LATEX_CAPTION = (
    "Effect of different perturbations within the retained anatomy region on "
    "models' performance across VQA tasks. Each cell shows the percentage "
    "metric value and difference w.r.t. the background masking configuration "
    "as ``value (difference)''. Acc: accuracy; Acc ans: accuracy among "
        "answered questions; Abst: abstention rate. For abstention, lower "
        "values indicate improvement. Dashes indicate unavailable values."
)


def _perturbation_latex_score(value, delta, metric, use_colors=False, *, accuracy_delta):
    """Keep value and difference on one line in perturbation tables."""
    if pd.isna(value):
        return "--"
    difference = "—" if pd.isna(delta) else f"{0.0 if abs(delta) < 0.05 else delta:+.1f}"
    return (color_prefix(value, accuracy_delta, "accuracy", use_colors) +
            f"{value:.1f} ({difference})")


def format_latex_table(table, label="tab:perturbation", caption=None,
                       condition_label="Perturbation", condition_display=None, use_colors=False, *,
                       include_averages=False, exclude_acc_ans=False, color_by_difference=True):
    """Render compact perturbation comparisons; requires adjustbox in the preamble."""
    tasks = ordered_tasks(table["question_type"].dropna().astype(str))
    model_order = full_model_order(table["model"].dropna().astype(str))
    condition_order = ordered_conditions(table["perturbation"].dropna().astype(str))
    if include_averages:
        table = add_averages(table, "perturbation")
        tasks.append(AVERAGE_LABEL)
        model_order.append(AVERAGE_LABEL)
    metrics = visible_metrics(exclude_acc_ans)
    caption = metric_caption(caption or LATEX_CAPTION, exclude_acc_ans)
    if use_colors:
        caption += comparison_color_caption(color_by_difference)
    ncols = 2 + len(metrics) * len(tasks)
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{2pt}", r"\renewcommand{\arraystretch}{1.0}",
        rf"\caption{{{caption or LATEX_CAPTION}}}", rf"\label{{{_latex_escape(label)}}}",
        r"\begin{adjustbox}{width=\textwidth}",
    ]
    lines.extend(latex_tabular_header(
        ["Model", condition_label], tasks, metrics, _latex_escape, metric_sample="100.0 (+100.0)",
    ))

    for model_index, model in enumerate(model_order):
        model_rows = table.loc[table["model"].astype(str).eq(model)]
        for condition_index, condition in enumerate(condition_order):
            row = model_rows.loc[model_rows["perturbation"].eq(condition)]
            cells = []
            cells.append(rf"\multirow[c]{{{len(condition_order)}}}{{*}}{{{_latex_escape(MODEL_LABELS.get(model, model))}}}"
                         if condition_index == 0 else "")
            display_condition = (condition_display(condition) if condition_display
                                 else display_condition_label(condition))
            if "\n" in display_condition:
                label_lines = [_latex_escape(part) for part in display_condition.split("\n")]
                cells.append(r"\makecell[l]{" + r"\\".join(label_lines) + "}")
            else:
                cells.append(_latex_escape(display_condition))
            for task in tasks:
                matches = row.loc[row["question_type"].eq(task)]
                for metric in metrics:
                    if matches.empty:
                        cells.append("--")
                    else:
                        result = matches.iloc[0]
                        cells.append(_perturbation_latex_score(result[f"{metric} (%)"],
                                                  result[f"Δ {metric} (pp)"], metric,
                                                  use_colors=use_colors,
                                                  accuracy_delta=comparison_accuracy_delta(
                                                      result, color_by_difference)))
            lines.append(" & ".join(cells) + r" \\")
            if condition_index < len(condition_order) - 1:
                lines.append(rf"\cmidrule[0.2pt](lr){{2-{ncols}}}")
        if model_index < len(model_order) - 1:
            lines.append(latex_model_rule(model_order[model_index + 1]))
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\medskip", r"\end{table}"])
    return "\n".join(lines) + "\n"


def format_isolated_anatomy_perturbation_latex_table(table, use_colors=False, **display_options):
    """Render anatomy-region perturbations with their background-mask baseline."""
    def operation_names(condition):
        prefix = "background_masking,"
        return display_condition_label(condition[len(prefix):] if condition.startswith(prefix) else condition)

    return format_latex_table(
        table, label="tab:anatomy-perturbation", caption=ANATOMY_LATEX_CAPTION,
        condition_label="Anatomy perturbation", condition_display=operation_names,
        use_colors=use_colors, **display_options,
    )


def format_slice_shuffling_latex_table(table, use_colors=False, *,
                                       include_averages=False, exclude_acc_ans=False,
                                       color_by_difference=True):
    """Render slice-shuffling results grouped by model input type."""
    tasks = ordered_tasks(
        set(list(TASK_LABELS)[:4]) |
        set(table["question_type"].dropna().astype(str)))
    model_order = sorted(full_model_order(table["model"].dropna().astype(str)),
                         key=lambda model: model_input_type(model) or "—")
    table = table.loc[table["perturbation"].eq("slice_shuffling")]
    sections = []
    for group, models in groupby(model_order, key=model_input_type):
        models = list(models)
        section = table.loc[table["model"].isin(models)]
        if include_averages:
            section = add_averages(section, "perturbation")
            if group in ("2D", "3D"):
                models.append(AVERAGE_LABEL)
        sections.append((group, models, section))
    if include_averages:
        tasks.append(AVERAGE_LABEL)
        sections.append((None, [AVERAGE_LABEL], add_averages(table, "perturbation")))
    metrics = visible_metrics(exclude_acc_ans)
    caption = (
        "Effect of slice shuffling on models' performance across VQA tasks. "
        "Each cell shows the percentage metric value and difference w.r.t. the "
        "no-perturbation configuration as ``value (difference)''. Acc: accuracy; "
        "Acc ans: accuracy among answered questions; Abst: abstention rate. "
        "For abstention, lower values indicate improvement. Dashes indicate "
        "unavailable values. The section headings identify models that use 2D axial slices or 3D volumes. "
        "VILA-M3 uses a volumetric segmentation "
        "expert and receives slice images for VQA."
    )
    if include_averages:
        caption += " Average rows pool matched questions across the models they summarize."
    caption = metric_caption(caption, exclude_acc_ans)
    if use_colors:
        caption += comparison_color_caption(color_by_difference)
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{2.2}",
        rf"\caption{{{caption}}}",
        r"\resizebox{\textwidth}{!}{%",
    ]
    lines.extend(latex_tabular_header(
        ["Model"], tasks, metrics, _latex_escape,
        metric_sample=_latex_score(100, 100, "accuracy", accuracy_delta=100),
    ))

    ncols = 1 + len(tasks) * len(metrics)
    for section_index, (group, models, section) in enumerate(sections):
        if section_index:
            lines.append(latex_model_rule(models[0]))
        if group in ("2D", "3D"):
            lines.append(rf"\multicolumn{{{ncols}}}{{c}}{{\textbf{{{group}}}}} \\")
            lines.append(r"\midrule")
        for model_index, model in enumerate(models):
            if model_index:
                lines.append(r"\midrule")
            model_rows = section.loc[section["model"].astype(str).eq(model)]
            label = MODEL_LABELS.get(model, model)
            if model == AVERAGE_LABEL and group in ("2D", "3D"):
                label = f"{group} average"
            cells = [_latex_escape(label)]
            for task in tasks:
                matches = model_rows.loc[model_rows["question_type"].eq(task)]
                for metric in metrics:
                    if matches.empty:
                        cells.append("--")
                    else:
                        result = matches.iloc[0]
                        cells.append(_latex_score(
                            result[f"{metric} (%)"], result[f"Δ {metric} (pp)"], metric,
                            use_colors=use_colors,
                            accuracy_delta=comparison_accuracy_delta(result, color_by_difference),
                        ))
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", r"\medskip", r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def save_model_table(model, cohort, benchmark_root=BENCHMARK_ROOT, exclude_anatomies=(),
                     output_dir=None, *, table_name, reference_for, match_fields=MATCH_FIELDS,
                     latex_formatter=format_latex_table, exclude_question_types=(), use_colors=False,
                     color_by_difference=True, supplemental_condition=None, **display_options):
    models = [model] if isinstance(model, str) else list(dict.fromkeys(model))
    include_missing_models = True
    rows = []
    for model_name in models:
        inference_dir = Path(benchmark_root) / "experiments" / model_name / "qa_facts"
        paths = [inference_dir / COHORT_FILES[cohort]]
        if supplemental_condition:
            stem = paths[0].name.removesuffix("_llm.jsonl")
            paths.append(inference_dir / f"{stem}_{supplemental_condition}_llm.jsonl")
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            print(f"Unavailable judgments for {model_name}: {', '.join(missing)}")
            continue
        model_rows = load_judgments(paths, exclude_anatomies, report_exclusions=True)
        if any(row["model"] != model_name for row in model_rows):
            raise ValueError(f"Judgment file contains rows for a model other than {model_name}")
        rows.extend(model_rows)
    table = build_comparison_table(rows, reference_for, match_fields, exclude_question_types)
    output = csv_output_dir(cohort, benchmark_root, output_dir) / f"{table_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    format_table(table, include_missing_models=include_missing_models, **display_options).to_csv(
        output, index=False)
    results_root = (Path(output_dir).expanduser() if output_dir is not None
                    else Path(benchmark_root) / "results")
    latex_output = results_root / COHORT_DIRS[cohort] / "latex" / f"{table_name}.tex"
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    color_options = {} if color_by_difference else {"color_by_difference": False}
    latex_output.write_text(
        latex_formatter(table, use_colors=use_colors, **color_options, **display_options),
        encoding="utf-8",
    )
    return table, output


def run_cli(description, save_table):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models", nargs="+", default=["m3d"], help="Model names (default: m3d)")
    parser.add_argument("--cohort", choices=COHORT_FILES, default="shared", help="Cohort (default: shared)")
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT,
                        help="Benchmark root containing experiments/ (or set BENCHMARK_ROOT)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Results root (default: <benchmark-root>/results); contains cohort/csv directories")
    parser.add_argument("--exclude-anatomies", nargs="+", default=[], metavar="ANATOMY",
                        help="Anatomy names to exclude before matching (case-insensitive; quote names with spaces)")
    add_comparison_color_arguments(parser)
    add_display_arguments(parser)
    args = parser.parse_args()
    display_options = dict(include_averages=args.include_averages, exclude_acc_ans=args.exclude_acc_ans)
    table, output = save_table(args.models, args.cohort, args.benchmark_root,
                               args.exclude_anatomies, args.output_dir, use_colors=args.use_colors,
                               color_by_difference=args.color_by_difference, **display_options)
    print(format_table(table, **display_options).to_string(index=False))
    print(f"Saved: {output}")
    results_root = (Path(args.output_dir).expanduser() if args.output_dir is not None
                    else Path(args.benchmark_root) / "results")
    print(f"Saved: {results_root / COHORT_DIRS[args.cohort] / 'latex' / (save_table.keywords['table_name'] + '.tex')}")
