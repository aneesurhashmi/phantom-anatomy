"""Shared display options for the results-table exports."""

import pandas as pd

from src.results.table_conventions import AVERAGE_LABEL, EXCLUDED_MODELS, TASK_LABELS
from src.results.table_scores import COUNT_COLUMNS, METRICS, REFERENCE_COUNT_COLUMNS, with_scores


LATEX_METRICS = (("accuracy", "Acc"), ("accuracy_answer", r"\makecell{Acc\\ans}"),
                 ("abstention_rate", "Abst"))


def add_display_arguments(parser):
    parser.add_argument("--include-averages", action="store_true",
                        help="Show sample-weighted summaries across VQA types and models within each condition")
    parser.add_argument("--exclude-acc-ans", action="store_true",
                        help="Hide accuracy among answered questions in the exported tables")


def visible_metrics(exclude_acc_ans):
    return tuple(metric for metric in METRICS if not exclude_acc_ans or metric != "accuracy_answer")


def add_averages(table, condition=None):
    """Pool judgments across tasks, models, or both within each condition."""
    observed = table.loc[~table["model"].isin(EXCLUDED_MODELS)]
    if observed.empty:
        return table
    conditions = [condition] if condition else []
    count_columns = list(COUNT_COLUMNS)
    if conditions:
        # Masking can report observed scores for groups without matched references.
        # Those observations contribute to the score but cannot contribute to the delta.
        matched = observed[count_columns].where(observed["N"].gt(0), 0).add_prefix("matched_")
        observed = pd.concat([observed, matched], axis=1)
        count_columns.extend([*REFERENCE_COUNT_COLUMNS, *matched.columns])
    count_columns.append("N")

    def pooled_scores(keys):
        totals = (observed.groupby(keys, as_index=False)[count_columns].sum() if keys else
                  observed[count_columns].sum().to_frame().T)
        return with_scores(totals, comparison=bool(conditions),
                           matched_prefix="matched_").reindex(columns=table.columns)

    return pd.concat([
        table,
        pooled_scores(["model", *conditions]).assign(question_type=AVERAGE_LABEL),
        pooled_scores([*conditions, "question_type"]).assign(model=AVERAGE_LABEL),
        pooled_scores(conditions).assign(model=AVERAGE_LABEL, question_type=AVERAGE_LABEL),
    ], ignore_index=True)


def latex_tabular_header(leading_labels, tasks, metrics, escape, *, metric_sample,
                         task_heading_font="", show_metric_headings=True, summary_task=AVERAGE_LABEL):
    width = len(metrics)
    labels = dict(LATEX_METRICS)
    task_headings = [
        rf"\makecell{{{TASK_LABELS.get(task, escape(task))}}}" for task in tasks
    ]
    if task_heading_font:
        task_headings = [rf"{{{task_heading_font} {heading}}}" for heading in task_headings]
    lines = [
        r"\setlength{\arrayrulewidth}{0.1pt}",
        # Close the gaps around horizontal rules where they meet the body dividers.
        r"\setlength{\aboverulesep}{0pt}",
        r"\setlength{\belowrulesep}{0pt}",
    ]
    if tasks:
        # Fit one metric cell or an equal share of the widest task heading.
        metric_stack = r"\\".join([metric_sample, *(labels[metric] for metric in metrics)])
        task_stack = r"\\".join(task_headings)
        lines.extend([
            rf"\settowidth{{\dimen2}}{{\shortstack{{{metric_stack}}}}}%",
            rf"\settowidth{{\dimen0}}{{\shortstack{{{task_stack}}}}}%",
            rf"\dimen0=\dimexpr\dimen0/{width}\relax",
            r"\ifdim\dimen0>\dimen2 \dimen2=\dimen0\fi",
            r"\edef\VQAMetricWidth{\the\dimen2}%",
        ])
    metric_column = r"w{c}{\VQAMetricWidth}"
    columns = "l" * len(leading_labels)
    for index, task in enumerate(tasks):
        if index:
            columns += (r"!{\vrule width \arrayrulewidth\kern\doublerulesep\vrule width 0.4pt}"
                        if task == summary_task else "|")
        columns += metric_column * width
    lines.extend([
        rf"\begin{{tabular}}{{{columns}}}",
        r"\specialrule{\heavyrulewidth}{\abovetopsep}{0.65ex}",
    ])
    groups = [rf"\multicolumn{{{width}}}{{c}}{{{heading}}}" for heading in task_headings]
    lines.append(" & ".join([*leading_labels, *groups]) + r" \\")
    if not show_metric_headings:
        lines.append(r"\specialrule{\lightrulewidth}{0.4ex}{0pt}")
        return lines
    if tasks:
        lines.append(r"\addlinespace[0.4ex]")
    for index, _ in enumerate(tasks):
        start = len(leading_labels) + 1 + width * index
        lines.append(rf"\cmidrule(lr){{{start}-{start + width - 1}}}")
    if tasks:
        lines.append(r"\addlinespace[0.65ex]")
    metric_cells = [""] * len(leading_labels) + [
        rf"\multicolumn{{1}}{{c}}{{{labels[metric]}}}"
        for _ in tasks for metric in metrics
    ]
    lines.extend([" & ".join(metric_cells) + r" \\",
                  r"\specialrule{\lightrulewidth}{0.4ex}{0pt}"])
    return lines


def latex_model_rule(next_model):
    if next_model == AVERAGE_LABEL:
        return "\\midrule\n\\midrule[\\heavyrulewidth]"
    return r"\midrule"


def metric_caption(caption, exclude_acc_ans):
    if exclude_acc_ans:
        return caption.replace(" Acc ans: accuracy among answered questions;", "")
    return caption
