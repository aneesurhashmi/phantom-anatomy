"""Compare model accuracy in task reference conditions with random predictions."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.bench.run_random_baselines import ANATOMY_EXPERIMENT, EXPERIMENT
from src.results.comparison_table import matching_key
from src.results.masking_table import _latex_escape, load_judgments
from src.results.output_paths import BENCHMARK_ROOT, COHORT_FILES, csv_output_dir
from src.results.table_colors import color_prefix
from src.results.table_conventions import AVERAGE_LABEL, MODEL_LABELS, TASK_LABELS, full_model_order
from src.results.table_display import latex_model_rule, latex_tabular_header

TABLE_NAME = "random_prediction"
BASELINE_MODES = {
    "anatomy-aware": (ANATOMY_EXPERIMENT,),
    "basic": (EXPERIMENT,),
    "both": (ANATOMY_EXPERIMENT, EXPERIMENT),
}
BASELINE_LABELS = {
    ANATOMY_EXPERIMENT: "Anatomy-aware random",
    EXPERIMENT: "Basic random",
}
TASKS = tuple(TASK_LABELS)
MODEL_CONDITIONS = dict.fromkeys(TASKS, "no_mask")
MODEL_CONDITIONS.update({
    "anatomy_identification-present": "background_masking",
    "anatomy_identification-missing": "anatomy_masking",
})
MATCH_FIELDS = ("report_id", "qa_id", "question_type", "question", "answer",
                "judge_model", "judge_provider")
LABELS = {"correct", "incorrect", "abstention"}


def scores(rows, conditions):
    """Keep unique valid judgments keyed by QA and evaluator."""
    observations = [
        (matching_key(row, MATCH_FIELDS), row["question_type"], row)
        for row in rows
        if row["perturbation"] == conditions.get(row["question_type"])
    ]
    frame = pd.DataFrame(observations, columns=["key", "question_type", "row"])
    frame = frame.drop_duplicates("key", keep=False)
    valid = frame["row"].map(lambda row: row.get("judge_label") in LABELS
                             and not row.get("error")
                             and row.get("evaluation_status") != "skipped_model_error").astype(bool)
    frame = frame.loc[valid].set_index("key").copy()
    frame["correct"] = frame.pop("row").map(lambda row: int(row["judge_label"] == "correct"))
    return frame


def summarize(frame, values):
    return {
        **(100 * values.groupby(frame["question_type"]).mean()).to_dict(),
        AVERAGE_LABEL: 100 * values.mean(),
    }


def display_score(value, precision):
    if pd.isna(value):
        return "--"
    return format(0.0 if abs(value) < 0.05 else value, precision)


def build_table(baseline_rows, model_rows):
    baseline_frames = {
        experiment: scores(rows, dict.fromkeys(TASKS, experiment))
        for experiment, rows in baseline_rows.items()
    }
    task = next(iter(baseline_frames.values()))["question_type"]
    baseline = pd.concat([
        task,
        *(frame["correct"].rename(experiment) for experiment, frame in baseline_frames.items()),
    ], axis=1, join="inner")
    if baseline.empty:
        raise ValueError("No questions with valid judgments for all selected random baselines")

    columns = [*TASKS, AVERAGE_LABEL]
    accuracies = [summarize(baseline, baseline[experiment]) for experiment in baseline_frames]
    results = [{
        "Model": " / ".join(BASELINE_LABELS[experiment] for experiment in baseline_frames),
        **{column: "/".join(display_score(values.get(column), ".1f") for values in accuracies)
           for column in columns},
    }]

    for model in full_model_order(model_rows):
        reference = scores(model_rows.get(model, ()), MODEL_CONDITIONS)
        pairs = reference.join(baseline[list(baseline_frames)], how="inner")
        differences = [
            summarize(pairs, pairs["correct"] - pairs[experiment]) for experiment in baseline_frames
        ]
        results.append({
            "Model": model,
            **{column: "/".join(display_score(values.get(column), "+.1f") for values in differences)
               for column in columns},
        })
    return pd.DataFrame(results, columns=["Model", *columns])


def format_latex(table, baseline_mode="anatomy-aware", *, use_colors=False):
    caption = (
        "Random prediction. The baseline row shows accuracy in percent. "
        "Model rows show model accuracy minus baseline accuracy in percentage points "
        "on matched judged questions. Anatomy present uses background-masked predictions, "
        "missing anatomy uses anatomy masking predictions, and the other tasks use full-image predictions."
        " The Average column gives equal weight to each question across tasks."
    )
    if baseline_mode == "both":
        caption += " Paired values show the anatomy-aware baseline first and the basic baseline second."
    if use_colors:
        caption += (
            " Model cells are shaded by the difference from anatomy-aware random. Green marks higher"
            " accuracy and red marks lower accuracy. Tint strength is 1 percent per percentage point,"
            " capped at 50 percent. Zero or unavailable differences are unshaded."
        )
    lines = [
        r"\begin{table}[H]", r"\centering",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.8}",
        rf"\caption{{{caption}}}",
        r"\label{tab:random_prediction}",
        r"\resizebox{\textwidth}{!}{%",
    ]
    lines.extend(latex_tabular_header(
        ["Model"], [*TASKS, AVERAGE_LABEL], ("accuracy",), _latex_escape,
        metric_sample="+100.0/+100.0" if baseline_mode == "both" else "+100.0",
        show_metric_headings=False,
    ))
    rows = list(table.itertuples(index=False, name=None))
    for index, row in enumerate(rows):
        model, *values = row
        label = _latex_escape(MODEL_LABELS.get(model, model))
        if index == 0:
            label = (label.replace(" / ", r" /\\") if baseline_mode == "both"
                     else label.replace(" random", r"\\random"))
            label = rf"\makecell[l]{{{label}}}"
        elif use_colors:
            shaded_values = []
            for value in values:
                anatomy_value = value.partition("/")[0]
                change = float(anatomy_value) if anatomy_value != "--" else float("nan")
                shaded_values.append(color_prefix(change, change, "accuracy", True) + value)
            values = shaded_values
        cells = [label, *values]
        lines.append(" & ".join(cells) + r" \\")
        if index + 1 < len(rows):
            lines.append(latex_model_rule(rows[index + 1][0]))
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS))
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--baseline", choices=BASELINE_MODES, default="anatomy-aware",
        help="Random baseline to compare against (default: anatomy-aware). "
             "Both shows anatomy-aware/basic values on the same matched questions.",
    )
    parser.add_argument(
        "--use-colors", action="store_true",
        help="Shade LaTeX cells by their anatomy-aware accuracy difference (requires xcolor[table]).",
    )
    args = parser.parse_args()
    if args.use_colors and args.baseline == "basic":
        parser.error("--use-colors requires --baseline anatomy-aware or both")

    experiments = args.benchmark_root / "experiments"
    baseline_rows = {}
    for experiment in BASELINE_MODES[args.baseline]:
        path = experiments / experiment / "qa_facts" / f"shared_cohort_{experiment}_llm.jsonl"
        if not path.is_file():
            parser.error(f"Missing judgments for {BASELINE_LABELS[experiment]}: {path}")
        baseline_rows[experiment] = load_judgments([path])
    model_rows = {}
    for model in args.models:
        path = experiments / model / "qa_facts" / COHORT_FILES["shared"]
        if path.is_file():
            model_rows[model] = [row for row in load_judgments([path])
                                 if row["model"] == model
                                 and row["perturbation"] == MODEL_CONDITIONS.get(row["question_type"])]
        else:
            print(f"Unavailable judgments for {model}: {path}")
            model_rows[model] = []
    table = build_table(baseline_rows, model_rows)

    csv_path = csv_output_dir("shared", args.benchmark_root, args.output_dir) / f"{TABLE_NAME}.csv"
    latex_path = csv_path.parent.parent / "latex" / f"{TABLE_NAME}.tex"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    latex_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    latex_path.write_text(format_latex(table, args.baseline, use_colors=args.use_colors), encoding="utf-8")
    print(f"Saved: {csv_path}")
    print(f"Saved: {latex_path}")


if __name__ == "__main__":
    main()
