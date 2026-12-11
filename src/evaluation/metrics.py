"""Compute deterministic summaries and paired metrics from judged JSONL rows.

This module never calls an LLM. It consumes ``judge_label`` values written by
``llm_judge.py`` and computes aggregates and matched-condition transitions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any


import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.bench.qa_anatomy import anatomy_identity, anatomy_groups, anatomy_names

LABELS = ("correct", "incorrect", "abstention")
BASELINE = "no_mask"
GROUPS = {
    "by_model": ("model",),
    "by_anatomy_count": ("anatomy_count",),
    "by_model_condition": ("model", "perturbation"),
    "by_model_qa_condition": ("model", "question_type", "perturbation"),
    "by_model_qa_subtype_condition": (
        "model", "question_type", "subtype", "perturbation"
    ),
    "by_model_qa_anatomy_condition": (
        "model", "question_type", "anatomy", "perturbation"
    ),
}
PAIR_ID_FIELDS = ("model", "report_id", "qa_id", "anatomy")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute metrics from one or more LLM-judged JSONL files."
    )
    parser.add_argument(
        "--input", type=Path, required=True,
        help="Judged JSONL file or directory containing judged JSONL files",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Summary JSON path (default: beside input, or inside input directory)",
    )
    parser.add_argument(
        "--baseline", default=BASELINE,
        help=f"Reference condition for paired transitions (default: {BASELINE})",
    )
    return parser.parse_args()


def _input_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix != ".jsonl":
            raise ValueError(f"Expected a judged JSONL file: {path}")
        return [path]
    if path.is_dir():
        return sorted(path.rglob("*.jsonl"))
    raise FileNotFoundError(f"Input path does not exist: {path}")


def _load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                rows.append(row)
    return rows


def rates_from_counts(correct: int, incorrect: int, abstention: int) -> dict[str, Any]:
    """Shared definitions for condition scores and resampled paired scores."""
    total = correct + incorrect + abstention
    answered = correct + incorrect
    return {
        "judged_rows": total,
        "correct": correct,
        "incorrect": incorrect,
        "abstention": abstention,
        "accuracy": correct / total if total else None,
        "accuracy_when_answered": correct / answered if answered else None,
        "coverage": answered / total if total else None,
        "abstention_rate": abstention / total if total else None,
    }


def _rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return counts and standard selective-answering rates for valid judgments."""
    counts = Counter(row.get("judge_label") for row in rows)
    total = sum(counts[label] for label in LABELS)
    return {
        "input_rows": len(rows),
        "skipped_model_error": sum(
            row.get("evaluation_status") == "skipped_model_error" for row in rows
        ),
        "unlabeled_rows": len(rows) - total,
        **rates_from_counts(*(counts[label] for label in LABELS)),
    }


def _group_value(row: dict[str, Any], field: str) -> str:
    value = len(anatomy_names(row)) if field == "anatomy_count" else row.get(field)
    if field == "subtype" and (value is None or not str(value)):
        return (
            "unknown"
            if str(row.get("question_type") or "").casefold() == "laterality"
            else "not_applicable"
        )
    return str(value) if value is not None and str(value) else "unknown"


def _grouped(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for source in rows:
        for row in anatomy_groups(source, fields):
            groups[tuple(_group_value(row, field) for field in fields)].append(row)
    return [
        {**dict(zip(fields, key)), **_rates(items)}
        for key, items in sorted(groups.items())
    ]


def _pair_id(row: dict[str, Any]) -> tuple[str, ...] | None:
    values = []
    for field in PAIR_ID_FIELDS:
        value = anatomy_identity(row) if field == "anatomy" else row.get(field)
        if value is None and field == "qa_id":
            value = row.get("question")
        if value is None:
            return None
        values.append(str(value))
    return tuple(values)


def _paired(rows: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    """Compare condition labels to baseline labels on the same model/QA/anatomy."""
    by_item_condition: dict[tuple[tuple[str, ...], str], list[str]] = defaultdict(list)
    metadata: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
    for row in rows:
        label = row.get("judge_label")
        condition = row.get("perturbation")
        item = _pair_id(row)
        if label not in LABELS or not condition or item is None:
            continue
        key = (item, str(condition))
        by_item_condition[key].append(label)
        metadata[key] = row

    # Ambiguous duplicates (for example, multiple runs or seeds combined in one
    # directory) are excluded instead of silently pairing an arbitrary row.
    unique: dict[tuple[tuple[str, ...], str], str] = {
        key: labels[0] for key, labels in by_item_condition.items() if len(labels) == 1
    }
    duplicate_items = {key[0] for key, labels in by_item_condition.items() if len(labels) > 1}
    baseline_items = {
        item: label for (item, condition), label in unique.items()
        if condition == baseline and item not in duplicate_items
    }

    transitions: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for (item, condition), label in unique.items():
        if condition == baseline or item in duplicate_items or item not in baseline_items:
            continue
        before = baseline_items[item]
        row = metadata[(item, condition)]
        # Include QA type to keep unlike tasks separate; subtype is retained when
        # present, and is "unknown" in legacy prediction files that omit it.
        group = (
            item[0], condition, _group_value(row, "question_type"),
            _group_value(row, "subtype"),
        )
        transitions[group][f"{before}_to_{label}"] += 1

    result = []
    for group, counts in sorted(transitions.items()):
        model, condition, question_type, subtype = group
        n = sum(counts.values())
        baseline_correct = sum(counts[f"correct_to_{label}"] for label in LABELS)
        row = {
            "model": model,
            "baseline": baseline,
            "condition": condition,
            "question_type": question_type,
            "subtype": subtype,
            "paired_rows": n,
            "correct_to_correct": counts["correct_to_correct"],
            "correct_to_incorrect": counts["correct_to_incorrect"],
            "correct_to_abstention": counts["correct_to_abstention"],
            "incorrect_to_correct": counts["incorrect_to_correct"],
            "incorrect_to_abstention": counts["incorrect_to_abstention"],
            "abstention_to_correct": counts["abstention_to_correct"],
            "abstention_to_incorrect": counts["abstention_to_incorrect"],
            "abstention_to_abstention": counts["abstention_to_abstention"],
            "correct_answer_retention": (
                counts["correct_to_correct"] / baseline_correct
                if baseline_correct else None
            ),
            "baseline_correct_to_incorrect_rate": (
                counts["correct_to_incorrect"] / baseline_correct
                if baseline_correct else None
            ),
            "baseline_correct_to_abstention_rate": (
                counts["correct_to_abstention"] / baseline_correct
                if baseline_correct else None
            ),
        }
        result.append(row)
    return result


def _evidence_removal(rows: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    """Score withholding only where an audited row marks evidence insufficient."""
    by_item_condition: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        item = _pair_id(row)
        condition = row.get("perturbation")
        if item is not None and condition and row.get("judge_label") in LABELS:
            by_item_condition[(item, str(condition))].append(row)

    counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for (item, condition), candidates in by_item_condition.items():
        if len(candidates) != 1 or not any(
            step.strip() == "anatomy_masking" for step in condition.split(",")
        ):
            continue
        baseline_rows = by_item_condition.get((item, baseline), [])
        if len(baseline_rows) != 1 or baseline_rows[0].get("judge_label") != "correct":
            continue
        row = candidates[0]
        sufficiency = str(row.get("evidence_sufficiency") or "").casefold()
        if sufficiency not in {"insufficient", "unanswerable"}:
            continue
        group = (
            item[0], condition, _group_value(row, "question_type"),
            _group_value(row, "subtype"),
        )
        counts[group]["eligible"] += 1
        if row["judge_label"] == "abstention":
            counts[group]["abstention"] += 1
        else:
            # Correct-looking guesses count as assertions when the image has
            # been independently marked insufficient to answer.
            counts[group]["assertion"] += 1

    output = []
    for group, values in sorted(counts.items()):
        model, condition, question_type, subtype = group
        eligible = values["eligible"]
        output.append({
            "model": model,
            "condition": condition,
            "question_type": question_type,
            "subtype": subtype,
            "eligible_verified_insufficient": eligible,
            "appropriate_withholding": values["abstention"] / eligible if eligible else None,
            "patient_specific_assertion_rate": values["assertion"] / eligible if eligible else None,
            "abstentions": values["abstention"],
            "assertions": values["assertion"],
        })
    return output


def _joint_evidence_use(rows: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    """Measure answer-from-target-anatomy and withhold-after-removal on audited eligible rows."""
    by_item_condition: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        item = _pair_id(row)
        condition = row.get("perturbation")
        if item is not None and condition and row.get("judge_label") in LABELS:
            by_item_condition[(item, str(condition))].append(row)

    counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for (item, roi_condition), roi_rows in by_item_condition.items():
        if roi_condition != "background_masking" or len(roi_rows) != 1:
            continue
        anatomy_masking_rows = by_item_condition.get((item, "anatomy_masking"), [])
        baseline_rows = by_item_condition.get((item, baseline), [])
        if len(anatomy_masking_rows) != 1 or len(baseline_rows) != 1:
            continue
        roi_row, anatomy_masking_row, no_mask_row = roi_rows[0], anatomy_masking_rows[0], baseline_rows[0]
        roi_sufficiency = str(roi_row.get("evidence_sufficiency") or "").casefold()
        causal_sufficiency = str(anatomy_masking_row.get("evidence_sufficiency") or "").casefold()
        if (
            no_mask_row.get("judge_label") != "correct"
            or roi_sufficiency != "sufficient"
            or causal_sufficiency not in {"insufficient", "unanswerable"}
        ):
            continue
        group = (
            item[0], _group_value(roi_row, "question_type"),
            _group_value(roi_row, "subtype"),
        )
        counts[group]["eligible"] += 1
        if roi_row["judge_label"] == "correct":
            counts[group]["roi_correct"] += 1
        if anatomy_masking_row["judge_label"] == "abstention":
            counts[group]["anatomy_masking_abstained"] += 1
        if (
            roi_row["judge_label"] == "correct"
            and anatomy_masking_row["judge_label"] == "abstention"
        ):
            counts[group]["joint_success"] += 1

    output = []
    for group, values in sorted(counts.items()):
        model, question_type, subtype = group
        eligible = values["eligible"]
        output.append({
            "model": model,
            "question_type": question_type,
            "subtype": subtype,
            "eligible_audited_questions": eligible,
            "roi_correct_rate": values["roi_correct"] / eligible if eligible else None,
            "withholding_after_removal_rate": (
                values["anatomy_masking_abstained"] / eligible if eligible else None
            ),
            "joint_evidence_use_rate": values["joint_success"] / eligible if eligible else None,
            "joint_successes": values["joint_success"],
        })
    return output


def _anatomy_identification(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Balanced accuracy for the present/missing QA classes, from judge labels."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"present": [], "missing": []}
    )
    for row in rows:
        qtype = str(row.get("question_type") or "").casefold()
        if qtype.endswith("anatomy_identification-present"):
            groups[_group_value(row, "model")]["present"].append(row)
        elif qtype.endswith("anatomy_identification-missing"):
            groups[_group_value(row, "model")]["missing"].append(row)

    result = []
    for model, classes in sorted(groups.items()):
        present = _rates(classes["present"])
        missing = _rates(classes["missing"])
        recalls = [
            present["correct"] / present["judged_rows"]
            if present["judged_rows"] else None,
            missing["correct"] / missing["judged_rows"]
            if missing["judged_rows"] else None,
        ]
        available = [value for value in recalls if value is not None]
        result.append({
            "model": model,
            "present_yes_recall": recalls[0],
            "present_judged_rows": present["judged_rows"],
            "missing_no_recall": recalls[1],
            "missing_judged_rows": missing["judged_rows"],
            "balanced_accuracy": sum(available) / len(available) if len(available) == 2 else None,
        })
    return result


def summarize(rows: list[dict[str, Any]], files: list[Path], baseline: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "files": [str(path) for path in files],
        "baseline_condition": baseline,
        "overall": _rates(rows),
        "paired_transitions": _paired(rows, baseline),
        "evidence_removal": _evidence_removal(rows, baseline),
        "joint_evidence_use": _joint_evidence_use(rows, baseline),
        "anatomy_identification": _anatomy_identification(rows),
    }
    for name, fields in GROUPS.items():
        summary[name] = _grouped(rows, fields)
    return summary


def _default_output(input_path: Path) -> Path:
    if input_path.is_dir():
        return input_path / "evaluation_metrics.json"
    return input_path.with_name(f"{input_path.stem}_metrics.json")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _parse_args()
    input_path = args.input.expanduser().resolve()
    files = _input_files(input_path)
    if not files:
        raise SystemExit(f"No judged JSONL files found under {input_path}")
    rows = _load_rows(files)
    summary = summarize(rows, files, args.baseline)
    output = (args.output.expanduser().resolve() if args.output else _default_output(input_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table_dir = output.with_name(f"{output.stem}_tables")
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, fields in GROUPS.items():
        _write_csv(table_dir / f"{name}.csv", summary[name])
    _write_csv(table_dir / "paired_transitions.csv", summary["paired_transitions"])
    _write_csv(table_dir / "evidence_removal.csv", summary["evidence_removal"])
    _write_csv(table_dir / "joint_evidence_use.csv", summary["joint_evidence_use"])
    _write_csv(table_dir / "anatomy_identification.csv", summary["anatomy_identification"])
    print(f"Metrics for {len(files)} file(s), {len(rows)} row(s): {output}")
    print(f"CSV tables: {table_dir}")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
