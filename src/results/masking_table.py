"""Compare masking with no masking on clean images only, holding recorded inputs fixed.

Run: python src/results/masking_table.py --models m3d ctchat --cohort shared
Optional: --exclude-anatomies Lungs Heart (quote names containing spaces).
Exclusions match full anatomy names case-insensitively on both sides before pairing.
Cohort: shared. Defaults: m3d, shared.
Exports masking_table and masking_transitions under results/{cohort}_cohort/
in the csv and latex directories. Shared-cohort transitions also include the
separately judged 10% expanded anatomy mask.
The shared-cohort mask_expansion_table compares that mask with the standard
anatomy mask on matched questions.
The two-mask comparison exports use only questions judged in all three settings.
The direct standard-to-expanded comparison needs judgments under both masks.
Both expanded-mask comparisons follow the experiment's recorded slice selections.
Use --output-dir to override the results root.
Use --use-colors for optional red/green LaTeX cell backgrounds (xcolor[table]).

For each model / mask / QA type:
1. Keep only standalone no-mask (no_mask), background masking (background_masking),
   and anatomy masking (anatomy_masking) rows.
2. Pair each clean masked row with no_mask on the explicit MATCH_FIELDS below.
3. Pool each side's judgment counts, compute rates, then subtract.

All perturbation compositions, anatomy-perturbation settings, full masking, and slice
shuffling are excluded. Values and differences use matched clean samples. With no valid pairs, show
the observed masked score and leave its reference and difference undefined.
The underlying numeric table retains pair counts (N); zero pairs means Δ is —.
Each displayed/exported cell is value % (difference in percentage points).
Inference signatures, perturbation seeds, and provenance are not matching fields.
"""

import os
os.environ['OPENBLAS_NUM_THREADS'] = "1"
os.environ['OMP_NUM_THREADS'] = "1"
import argparse
import json
from pathlib import Path

import pandas as pd

import sys

# Allow both direct execution and python -m src.results.masking_table.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.bench.qa_anatomy import anatomy_names, anatomy_identity

from src.results.output_paths import (
    BENCHMARK_ROOT, COHORT_DIRS, COHORT_FILES, csv_output_dir,
)

from src.results.table_conventions import (
    AVERAGE_LABEL, TASK_LABELS, MODEL_LABELS, ordered_tasks, ordered_models,
    ordered_conditions, full_model_order,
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

TABLE_NAME = "masking_table"
EXPANDED_TABLE_NAME = "mask_expansion_table"
TRANSITION_TABLE_NAME = "masking_transitions"

MASKS = ("background_masking", "anatomy_masking")
EXPANDED_MASK = "anatomy_masking_expand_10pct"
TRANSITION_MASKS = (*MASKS, EXPANDED_MASK)
BACKGROUND_VS_ANATOMY = "masking_transitions_background_vs_anatomy"
ANATOMY_VS_EXPANDED = "masking_transitions_anatomy_vs_expanded"
ANATOMY_TO_EXPANDED = "masking_transitions_anatomy_to_expanded"
TRANSITION_COMPARISONS = {
    BACKGROUND_VS_ANATOMY: (MASKS, "Background mask versus anatomy mask"),
    ANATOMY_VS_EXPANDED: (("anatomy_masking", EXPANDED_MASK),
                         "Anatomy mask versus 10% expanded anatomy mask"),
}
# Explicit comparison inputs. Edit this list to change what must remain fixed.
# QA/image identity, slice selection, repeated runs, and the evaluator are held fixed.
# Signatures, seeds, fact links, outputs, timestamps, and provenance are excluded.
MATCH_FIELDS = (
    "model", "report_id", "qa_id", "question_type", "question", "answer",
    "anatomy", "subtype", "image_path", "slice_indices", "run_id",
    "judge_model", "judge_provider",
)

LATEX_TASKS = tuple(TASK_LABELS.items())
MASK_LABELS = {
    "background_masking": "Background\\\\masking",
    "anatomy_masking": "Anatomy\\\\masking",
}
LATEX_METRIC_LABELS = ("Acc", "Acc\\\\ans", "Abst")


def load_judgments(paths, exclude_anatomies=(), report_exclusions=False):
    """Read JSONL judgments, excluding named anatomies from scores and references."""
    excluded = {name.strip().casefold() for name in exclude_anatomies}
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    filtered = [row for row in rows
                if not ({name.casefold() for name in anatomy_names(row)} & excluded)]
    if excluded and report_exclusions:
        print(f"Excluded {len(rows) - len(filtered):,} of {len(rows):,} judgment rows "
              f"for anatomies {sorted(excluded)}; kept {len(filtered):,}.")
    return filtered


def matching_key(row, *, match_slice_indices=True):
    """Hold MATCH_FIELDS fixed between clean masked and no_mask samples."""
    inputs = {field: row.get(field) for field in MATCH_FIELDS}
    if not match_slice_indices:
        inputs.pop("slice_indices")
    inputs["anatomy"] = anatomy_identity(row)
    inputs["subtype"] = row.get("subtype") or ""
    return json.dumps(inputs, sort_keys=True)


def _masking_groups(rows, masks=MASKS, *, reference="no_mask", match_slice_indices=True):
    """Yield each model, mask, and task group with its judged reference pairs."""
    observations = []
    for row in rows:
        condition = row["perturbation"].strip()
        if condition not in (reference, *masks):
            continue  # No noise, blur, shuffle, or other composed experiments.
        observations.append({
            "model": row["model"], "masking": condition,
            "question_type": row["question_type"],
            "key": matching_key(row, match_slice_indices=match_slice_indices),
            "label": row.get("judge_label") if not row.get("error") and
                     row.get("evaluation_status") != "skipped_model_error" else None,
        })
    frame = pd.DataFrame(observations, columns=["model", "masking", "question_type", "key", "label"])
    # Ambiguous duplicate inputs cannot establish a unique sample pair.
    frame = frame.drop_duplicates(["masking", "key"], keep=False)
    frame = frame.loc[frame["label"].isin(COUNT_COLUMNS)]
    references = frame.loc[frame["masking"].eq(reference), ["key", "label"]]
    masked = frame.loc[frame["masking"].isin(masks)]
    for keys, group in masked.groupby(["model", "masking", "question_type"]):
        pairs = group.merge(references, on="key", suffixes=("", "_reference"), validate="one_to_one")
        yield keys, group, pairs


def _expanded_mask_groups(rows):
    return _masking_groups(rows, (EXPANDED_MASK,), reference="anatomy_masking",
                           match_slice_indices=False)


def build_mask_expansion_table(rows):
    """Score the expanded anatomy mask on questions judged under both masks."""
    return _masking_scores(group for group in _expanded_mask_groups(rows) if not group[2].empty)


def _masking_scores(groups):
    results = []
    for (model, mask, task), group, pairs in groups:
        # An absent reference prevents a difference, not an observed score.
        scored = pairs["label"] if not pairs.empty else group["label"]
        results.append({
            "model": model, "masking": mask, "question_type": task, "N": len(pairs),
            **judgment_counts(scored), **judgment_counts(pairs["label_reference"], "reference_"),
        })
    columns = ["model", "masking", "question_type", "N", *COUNT_COLUMNS, *REFERENCE_COUNT_COLUMNS]
    return with_scores(pd.DataFrame(results, columns=columns), comparison=True)


TRANSITION_OUTCOMES = {
    "correct": "stayed_correct",
    "incorrect": "became_incorrect",
    "abstention": "abstained",
}
TRANSITION_LABELS = {
    "stayed_correct": "Full-volume correct → Masked correct",
    "became_incorrect": "Full-volume correct → Masked incorrect",
    "abstained": "Full-volume correct → Masked abstention",
}


def _masking_transitions(groups, *, include_expanded=False, models=()):
    keys = ["model", "masking"]
    count_columns = ["matched_questions", "reference_correct", *TRANSITION_OUTCOMES.values(),
                     "became_correct"]
    results = []
    for (model, mask, _), _, pairs in groups:
        initially_correct = pairs["label_reference"].eq("correct")
        counts = judgment_counts(pairs.loc[initially_correct, "label"])
        results.append({
            "model": model, "masking": mask,
            "matched_questions": len(pairs), "reference_correct": initially_correct.sum(),
            **{outcome: counts[label] for label, outcome in TRANSITION_OUTCOMES.items()},
            "became_correct": (~initially_correct & pairs["label"].eq("correct")).sum(),
        })
    table = pd.DataFrame(results, columns=[*keys, *count_columns])
    table = table.groupby(keys)[count_columns].sum(numeric_only=False)
    observed = table.index
    masks = TRANSITION_MASKS if include_expanded or EXPANDED_MASK in observed.get_level_values("masking") else MASKS
    index = pd.MultiIndex.from_product([ordered_models(set(models) | set(observed.get_level_values("model"))), masks],
                                       names=keys)
    table = table.reindex(index, fill_value=0).astype("Int64")
    unavailable = (index.get_level_values("masking") == EXPANDED_MASK) & ~index.isin(observed)
    table.loc[unavailable, count_columns] = pd.NA
    table = table.reset_index()
    denominator = table["reference_correct"].where(table["reference_correct"].ne(0))
    for outcome in TRANSITION_OUTCOMES.values():
        table[f"{outcome}_pct"] = (100 * table[outcome] / denominator).round(1)
    initially_not_correct = table["matched_questions"] - table["reference_correct"]
    table["became_correct_pct"] = (100 * table["became_correct"] /
                                   initially_not_correct.where(initially_not_correct.ne(0))).round(1)
    net_correct = table["became_correct"] - table["became_incorrect"] - table["abstained"]
    matched = table["matched_questions"]
    table["net_correct_pp"] = (100 * net_correct / matched.where(matched.ne(0))).round(1)
    return table


def _compare_masking_transitions(groups, masks):
    """Compare both masks on the same full-volume questions within each model."""
    keys_by_mask = [
        {key for (_, condition, _), _, pairs in groups if condition == mask for key in pairs["key"]}
        for mask in masks
    ]
    shared_keys = set.intersection(*keys_by_mask)
    shared_groups = (
        (keys, group, pairs.loc[pairs["key"].isin(shared_keys)])
        for keys, group, pairs in groups if keys[1] in masks
    )
    table = _masking_transitions(shared_groups, include_expanded=EXPANDED_MASK in masks)
    table = table.loc[table["masking"].isin(masks)].copy()
    no_matches = table["matched_questions"].fillna(0).eq(0)
    table.loc[no_matches, table.columns.difference(["model", "masking"])] = pd.NA
    return table


def format_metric_table(table, setting, include_missing_models=False, *,
                        include_averages=False, exclude_acc_ans=False, conditions=None):
    """Group columns by QA type, then by the displayed value (difference) metrics."""
    metrics = visible_metrics(exclude_acc_ans)
    tasks = ordered_tasks(table["question_type"].unique())
    if conditions is None:
        conditions = MASKS if setting == "masking" else ordered_conditions(table[setting])
    indices = [(model, condition) for model in ordered_models(table["model"])
               for condition in ordered_conditions(table.loc[table["model"].eq(model), setting])]
    if include_missing_models:
        indices = [(model, condition) for model in full_model_order(table["model"])
                   for condition in conditions]
    if include_averages:
        table = add_averages(table, setting)
        tasks.append(AVERAGE_LABEL)
        indices.extend((AVERAGE_LABEL, condition) for condition in conditions)
    view = table[["model", setting, "question_type"]].copy()
    for metric in metrics:
        view[metric] = [
            "—" if pd.isna(score) else
            f"{score:.1f} (—)" if pd.isna(delta) else
            f"{score:.1f} ({0.0 if abs(delta) < 0.05 else delta:+.1f})"
            for score, delta in zip(table[f"{metric} (%)"], table[f"Δ {metric} (pp)"])
        ]
    wide = view.pivot(index=["model", setting], columns="question_type", values=list(metrics))
    wide = wide.swaplevel(0, 1, axis="columns")
    columns = pd.MultiIndex.from_product(
        [tasks, metrics], names=["QA type", "Metric"])
    index = pd.MultiIndex.from_tuples(indices, names=["model", setting])
    return wide.reindex(index=index, columns=columns).fillna("—").reset_index()


def format_table(table, **display_options):
    return format_metric_table(table, "masking", include_missing_models=True, **display_options)


def _latex_escape(value):
    """Escape plain text for LaTeX table labels."""
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def _latex_score(value, delta, metric, *, delta_command=""):
    """Format a percentage and difference on separate lines in one cell."""
    if pd.isna(value):
        return "--"
    value_text = f"{value:.1f}"
    delta_text = "—" if pd.isna(delta) else f"{0.0 if abs(delta) < 0.05 else delta:+.1f}"
    difference = f"({delta_text})"
    if delta_command:
        difference = rf"{delta_command}{{{difference}}}"
    return rf"\makecell{{{value_text}\\{difference}}}"


def _masking_latex_score(value, delta, metric, use_colors=False, *,
                         accuracy_delta=None, delta_command=""):
    """Use the selected accuracy change to shade every metric cell."""
    if accuracy_delta is None:
        accuracy_delta = delta if metric == "accuracy" else float("nan")
    return (color_prefix(value, accuracy_delta, "accuracy", use_colors)
            + _latex_score(value, delta, metric, delta_command=delta_command))


def format_latex_table(table, caption=None, label="tab:masking", use_colors=False, *,
                       include_averages=False, exclude_acc_ans=False, color_by_difference=True,
                       masks=MASKS, mask_heading="Masking", mask_labels=MASK_LABELS,
                       summary_task=AVERAGE_LABEL):
    """Render the numeric masking results as a paper-ready LaTeX table.

    The document preamble should load float, graphicx, booktabs, makecell, and
    multirow. Colored output also requires xcolor with its table option.
    """
    caption = caption or (
        "Effect of masking on models' performance across VQA tasks. Each cell shows the percentage metric value and difference w.r.t. the no-masking configuration. Acc: accuracy; Acc ans: accuracy among answered questions; Abst: abstention rate. For abstention."
    )
    caption = metric_caption(caption, exclude_acc_ans)
    if use_colors:
        color_caption = comparison_color_caption(color_by_difference)
        if exclude_acc_ans:
            color_caption = color_caption.replace("all three metric cells", "both metric cells")
        caption += color_caption
    tasks = ordered_tasks(table["question_type"].dropna().astype(str))
    models = table["model"].dropna().astype(str)
    model_order = full_model_order(models[models.ne(AVERAGE_LABEL)])
    if include_averages:
        table = add_averages(table, "masking")
        tasks.append(AVERAGE_LABEL)
    if include_averages or models.eq(AVERAGE_LABEL).any():
        model_order.append(AVERAGE_LABEL)
    metrics = visible_metrics(exclude_acc_ans)
    headings = ["Model", mask_heading] if mask_heading is not None else ["Model"]
    ncols = len(headings) + len(metrics) * len(tasks)
    lines = [
        r"\begin{table}[H]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{0.75pt}", r"\renewcommand{\arraystretch}{2.2}",
        rf"\caption{{{caption}}}", rf"\label{{{_latex_escape(label)}}}",
        r"\resizebox{\textwidth}{!}{%", r"\LARGE",
        r"\newcommand{\MaskingDelta}[1]{%",
        r"  \settowidth{\dimen0}{#1}%",
        r"  \ifdim\dimen0>\VQAMetricWidth\relax",
        r"    \resizebox{\VQAMetricWidth}{\height}{#1}%",
        r"  \else #1\fi",
        r"}%",
    ]
    lines.extend(latex_tabular_header(
        headings, tasks, metrics, _latex_escape,
        metric_sample="100.0", task_heading_font=r"\large", summary_task=summary_task,
    ))

    for model_index, model in enumerate(model_order):
        model_rows = table.loc[table["model"].astype(str).eq(model)]
        for mask_index, mask in enumerate(masks):
            row = model_rows.loc[model_rows["masking"].eq(mask)]
            cells = []
            model_label = _latex_escape(MODEL_LABELS.get(model, model))
            if len(masks) > 1:
                model_label = (rf"\multirow[c]{{{len(masks)}}}{{*}}{{{model_label}}}"
                               if mask_index == 0 else "")
            cells.append(model_label)
            if mask_heading is not None:
                cells.append(rf"\makecell[l]{{{mask_labels[mask]}}}")
            for task in tasks:
                matches = row.loc[row["question_type"].eq(task)]
                for metric in metrics:
                    if matches.empty:
                        cells.append("--")
                    else:
                        result = matches.iloc[0]
                        cells.append(_masking_latex_score(
                            result[f"{metric} (%)"], result[f"Δ {metric} (pp)"], metric,
                            use_colors=use_colors,
                            accuracy_delta=comparison_accuracy_delta(result, color_by_difference),
                            delta_command=r"\MaskingDelta",
                        ))
            lines.append(" & ".join(cells) + r" \\")
            if mask_index < len(masks) - 1:
                lines.append(rf"\cmidrule[0.2pt](lr){{2-{ncols}}}")
        if model_index < len(model_order) - 1:
            lines.append(latex_model_rule(model_order[model_index + 1]))
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", r"\medskip", r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def export_latex_table(table, output, use_colors=False, **display_options):
    """Write a LaTeX companion file and return its path."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(format_latex_table(table, use_colors=use_colors, **display_options),
                      encoding="utf-8")
    return output


def format_transition_csv(table, *, comparison=False):
    """Give CSV counts and percentages explicit full-volume-to-mask headers."""
    headers = {
        "model": "Model",
        "masking": "Mask",
        "matched_questions": ("Questions judged on full volume and both masks (n)" if comparison
                              else "Questions judged on both volumes (n)"),
        "reference_correct": "Paired questions correct on full volume (n)",
    }
    for outcome, label in TRANSITION_LABELS.items():
        headers[outcome] = f"{label} (n)"
        headers[f"{outcome}_pct"] = f"{label} (%)"
    headers["became_correct"] = "Full-volume incorrect or abstention → Masked correct (n)"
    return table[list(headers)].rename(columns=headers)


def format_transition_latex(table, *, cohort="shared", comparison_title=None,
                            label="tab:masking-transitions"):
    """Render the transition summary using booktabs and graphicx."""
    task_note = (
        "Pairs pool anatomy status, findings grounding, laterality, and sub-anatomy localization. "
        if cohort == "shared" else ""
    )
    expanded_note = (
        "Pairs require the same slice indices where recorded."
        if table["masking"].eq(EXPANDED_MASK).any() else ""
    )
    pairing_note = (
        f"{comparison_title}. For each model, both mask rows use the same questions, "
        "each judged on the full volume and under both masks. "
        if comparison_title else
        "Answer transitions from the full CT volume to each standalone mask. "
        "A pair contains two judged answers from the same model for the same question and CT scan, "
        "one on the full volume and one after masking. "
    )
    caption = (
        f"{pairing_note}"
        f"{task_note}"
        "Each percentage divides the transition count by the number of paired questions "
        "answered correctly on the full volume. "
        "The final column counts paired questions that were incorrect or abstained on the full volume "
        "and became correct after masking. "
        f"{expanded_note}"
    )
    match_heading = (r"\shortstack{Questions judged\\in all three settings ($n$)}" if comparison_title
                     else r"\shortstack{Questions judged\\on both volumes ($n$)}")
    headings = (
        "Model", "Mask", match_heading,
        r"\shortstack{Paired questions correct\\on full volume ($n$)}",
        r"\shortstack{Correct $\to$\\Correct}",
        r"\shortstack{Correct $\to$\\Incorrect}",
        r"\shortstack{Correct $\to$\\Abstention}",
        r"\shortstack{Incorrect or abstention\\$\to$ Correct ($n$)}",
    )
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}", r"\toprule",
        r" & & & & \multicolumn{4}{c}{Full volume $\to$ Masked volume} \\",
        r"\cmidrule(lr){5-8}",
        " & ".join(headings) + r" \\", r"\midrule",
    ]
    mask_labels = {**MASK_LABELS, EXPANDED_MASK: r"Anatomy masking\\10\% expansion"}
    for row in table.itertuples(index=False):
        model_cell = _latex_escape(MODEL_LABELS.get(row.model, row.model))
        mask_cell = rf"\shortstack{{{mask_labels[row.masking]}}}"
        if pd.isna(row.matched_questions):
            missing = "No shared judged questions" if comparison_title else "Judgments unavailable"
            lines.append(" & ".join([model_cell, mask_cell, rf"\multicolumn{{6}}{{c}}{{{missing}}}"])
                         + r" \\")
            continue
        outcome_cells = []
        for outcome in TRANSITION_OUTCOMES.values():
            percentage = getattr(row, f"{outcome}_pct")
            outcome_cells.append("--" if pd.isna(percentage)
                                 else rf"{getattr(row, outcome):,} ({percentage:.1f}\%)")
        cells = [
            model_cell, mask_cell,
            f"{row.matched_questions:,}", f"{row.reference_correct:,}",
            *outcome_cells, f"{row.became_correct:,}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _percentage_transition_csv(table, *, direct):
    source, target = ("Standard-mask", "Expanded-mask") if direct else ("Full-volume", "Masked")
    headers = {"model": "Model"}
    if not direct:
        headers["masking"] = "Mask"
    for outcome, before, after in (
        ("stayed_correct", "correct", "correct"),
        ("became_incorrect", "correct", "incorrect"),
        ("abstained", "correct", "abstention"),
        ("became_correct", "incorrect or abstention", "correct"),
    ):
        headers[f"{outcome}_pct"] = f"{source} {before} → {target} {after} (%)"
    headers["net_correct_pp"] = f"Net correctness change, {source} → {target} (pp)"
    return table[list(headers)].rename(columns=headers)


def _transition_sample_note(table):
    samples = table[["model", "matched_questions"]].drop_duplicates()
    notes = []
    for count, group in samples.groupby("matched_questions", sort=False):
        names = [MODEL_LABELS.get(model, model) for model in group["model"]]
        if len(names) > 2:
            notes.append(f"{len(names)} models had {count:,} matched questions each.")
        else:
            each = " each" if len(names) > 1 else ""
            notes.append(f"{' and '.join(names)} had {count:,} matched questions{each}.")
    missing = [MODEL_LABELS.get(model, model) for model in
               samples.loc[samples["matched_questions"].isna(), "model"]]
    if missing:
        notes.append(f"{', '.join(missing)} had no matched judgments.")
    return " ".join(notes)


def _percentage_transition_latex(table, *, direct, label):
    """Render conditional transition percentages with sample counts in the caption."""
    baseline = "standard anatomy mask" if direct else "full volume"
    pairing = (
        "Standard anatomy mask to 10% expanded anatomy mask. Questions are paired across both masks."
        if direct else
        "Standard and 10% expanded anatomy masks compared with the full volume. For each model, "
        "both mask rows use the same questions, judged in all three settings."
    )
    caption = (
        f"{pairing} Questions come from the expanded-mask experiment. "
        f"The first three percentages are among answers judged correct on the {baseline}. "
        f"The transition to correct uses questions with an incorrect answer or an abstention on the {baseline}. "
        "Net correctness change is the difference in the percentage of all matched questions answered "
        "correctly between the destination and starting settings, in percentage points (pp). "
        f"{_transition_sample_note(table)}"
    )
    headings = ["Model", *([] if direct else ["Mask"]),
                r"\shortstack{Correct $\to$\\Correct}",
                r"\shortstack{Correct $\to$\\Incorrect}",
                r"\shortstack{Correct $\to$\\Abstention}",
                r"\shortstack{Incorrect or abstention\\$\to$ Correct}",
                r"\shortstack{Net correctness\\change (pp)}"]
    columns = "lrrrrr" if direct else "llrrrrr"
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{{_latex_escape(caption)}}}", rf"\label{{{label}}}",
        r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        " & ".join(headings) + r" \\", r"\midrule",
    ]
    mask_labels = {
        "anatomy_masking": "Standard",
        EXPANDED_MASK: r"Expanded (10\%)",
    }
    for row in table.itertuples(index=False):
        cells = [_latex_escape(MODEL_LABELS.get(row.model, row.model))]
        if not direct:
            cells.append(mask_labels[row.masking])
        percentages = (row.stayed_correct_pct, row.became_incorrect_pct, row.abstained_pct,
                       row.became_correct_pct)
        cells.extend("--" if pd.isna(value) else rf"{value:.1f}\%" for value in percentages)
        change = row.net_correct_pp
        cells.append("--" if pd.isna(change) else "0.0" if change == 0 else f"{change:+.1f}")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _transition_exports(rows, groups, cohort):
    yield TRANSITION_TABLE_NAME, _masking_transitions(groups, include_expanded=cohort == "shared"), None
    masks, title = TRANSITION_COMPARISONS[BACKGROUND_VS_ANATOMY]
    yield BACKGROUND_VS_ANATOMY, _compare_masking_transitions(groups, masks), title
    if cohort == "shared":
        masks, title = TRANSITION_COMPARISONS[ANATOMY_VS_EXPANDED]
        expanded_groups = list(_masking_groups(rows, masks, match_slice_indices=False))
        comparison = _compare_masking_transitions(expanded_groups, masks)
        yield ANATOMY_VS_EXPANDED, comparison, title
        direct = _masking_transitions(_expanded_mask_groups(rows), include_expanded=True,
                                      models=comparison["model"])
        yield ANATOMY_TO_EXPANDED, direct.loc[direct["masking"].eq(EXPANDED_MASK)], None


def save_model_table(model, cohort, benchmark_root=BENCHMARK_ROOT, exclude_anatomies=(),
                     output_dir=None, *, use_colors=False, color_by_difference=True, **display_options):
    """Save both masking result tables for the selected cohort and models."""
    models = [model] if isinstance(model, str) else list(dict.fromkeys(model))
    main_file = COHORT_FILES[cohort]
    sources = [(main_file, ("no_mask", *MASKS))]
    if cohort == "shared":
        expanded_file = main_file.replace("_llm.jsonl", "_mask_expansion_10pct_llm.jsonl")
        sources.append((expanded_file, (EXPANDED_MASK,)))
    rows = []
    for model_name in models:
        inference_dir = Path(benchmark_root) / "experiments" / model_name / "qa_facts"
        for filename, conditions in sources:
            path = inference_dir / filename
            if not path.is_file():
                print(f"Unavailable judgments for {model_name}: {path}")
                continue
            model_rows = load_judgments([path], exclude_anatomies, report_exclusions=True)
            if any(row["model"] != model_name for row in model_rows):
                raise ValueError(f"Judgment file contains rows for a model other than {model_name}")
            rows.extend(row for row in model_rows if row["perturbation"].strip() in conditions)
    groups = list(_masking_groups(rows, TRANSITION_MASKS))
    table = _masking_scores(group for group in groups if group[0][1] in MASKS)
    output = csv_output_dir(cohort, benchmark_root, output_dir) / f"{TABLE_NAME}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    format_table(table, **display_options).to_csv(output, index=False)
    results_root = (Path(output_dir).expanduser() if output_dir is not None
                    else Path(benchmark_root) / "results")
    latex_output = results_root / COHORT_DIRS[cohort] / "latex" / f"{TABLE_NAME}.tex"
    export_latex_table(table, latex_output, use_colors=use_colors,
                       color_by_difference=color_by_difference, **display_options)
    if cohort == "shared":
        expanded = build_mask_expansion_table(rows)
        format_metric_table(
            expanded, "masking", include_missing_models=True, conditions=(EXPANDED_MASK,),
            **display_options,
        ).to_csv(output.with_name(f"{EXPANDED_TABLE_NAME}.csv"), index=False)
        caption = (
            r"Effect of expanding the anatomy mask by 10\% across VQA tasks. "
            "Each cell shows the score under the expanded mask and the percentage-point "
            "difference from the standard anatomy mask on the same judged questions. "
            "Acc: accuracy; Acc ans: accuracy among answered questions; Abst: abstention rate."
        )
        latex_output.with_name(f"{EXPANDED_TABLE_NAME}.tex").write_text(
            format_latex_table(
                expanded, caption=caption, label="tab:expanded-masking", use_colors=use_colors,
                color_by_difference=color_by_difference, masks=(EXPANDED_MASK,),
                mask_heading=None, **display_options,
            ),
            encoding="utf-8",
        )
    for name, transitions, title in _transition_exports(rows, groups, cohort):
        label = f"tab:{name.replace('_', '-')}"
        if name in (ANATOMY_VS_EXPANDED, ANATOMY_TO_EXPANDED):
            direct = name == ANATOMY_TO_EXPANDED
            transition_csv = _percentage_transition_csv(transitions, direct=direct)
            transition_latex = _percentage_transition_latex(transitions, direct=direct, label=label)
        else:
            transition_csv = format_transition_csv(transitions, comparison=title is not None)
            transition_latex = format_transition_latex(
                transitions, cohort=cohort, comparison_title=title, label=label)
        transition_csv.to_csv(output.with_name(f"{name}.csv"), index=False)
        latex_output.with_name(f"{name}.tex").write_text(transition_latex, encoding="utf-8")
    return table, output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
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
    table, output = save_model_table(args.models, args.cohort, args.benchmark_root,
                                     args.exclude_anatomies, args.output_dir,
                                     use_colors=args.use_colors, color_by_difference=args.color_by_difference,
                                     **display_options)
    print(format_table(table, **display_options).to_string(index=False))
    results_root = (Path(args.output_dir).expanduser() if args.output_dir is not None
                    else Path(args.benchmark_root) / "results")
    latex_dir = results_root / COHORT_DIRS[args.cohort] / "latex"
    names = (TABLE_NAME, TRANSITION_TABLE_NAME, BACKGROUND_VS_ANATOMY)
    if args.cohort == "shared":
        names += (EXPANDED_TABLE_NAME, ANATOMY_VS_EXPANDED, ANATOMY_TO_EXPANDED)
    for name in names:
        print(f"Saved: {output.with_name(name + '.csv')}")
        print(f"Saved: {latex_dir / (name + '.tex')}")
