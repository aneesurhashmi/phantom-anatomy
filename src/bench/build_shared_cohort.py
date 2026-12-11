#!/usr/bin/env python3
"""Build a shared cohort using separate blank-image and correct-answer filtering votes.

For each report/QA sample, count how many models retain it after the
standalone blank-image filter and how many retain it after the standalone correct-answer
condition. Keep it when both counts meet the configured threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bench.qa_anatomy import anatomy_names
from src.bench.cohort_paths import filtration_cohort_input, read_filtration_root, shared_cohort_path

from src.bench.run_dataset_filtration import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_INPUT,
    _fact_anatomy,
    _id,
    _qa_identity,
    _read_rows,
    _write_filtered_input,
)


SampleKey = tuple[Optional[str], Optional[str], tuple[str, ...]]
DEFAULT_FILTRATION_ROOT = read_filtration_root()
DEFAULT_BLANK_IMAGE_NAME = "03_blank_image_full_input.jsonl"
DEFAULT_CORRECT_ANSWER_NAME = "03_correct_answer_full_input.jsonl"


def _sample_keys(path: Path) -> set[SampleKey]:
    """Extract unique report/QA keys from a filtration report JSONL."""
    selected: set[SampleKey] = set()
    for record in _read_rows(path):
        report_id = _id(record.get("report_id"))
        facts = {
            str(fact["fact_id"]): fact
            for fact in record.get("facts", [])
            if isinstance(fact, dict) and fact.get("fact_id") is not None
        }
        for qa in record.get("vqa_pairs", []):
            if not isinstance(qa, dict):
                continue
            anatomies = {
                _fact_anatomy(facts[str(fact_id)])
                for fact_id in qa.get("fact_ids", [])
                if str(fact_id) in facts
            } - {None}
            selected.add((report_id, _qa_identity(qa), anatomy_names(anatomies)))
    return selected


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", required=True,
        help="Model directory names; each supplies one vote per selected sample",
    )
    parser.add_argument(
        "--filtration-root", type=Path, default=DEFAULT_FILTRATION_ROOT,
        help=f"Parent directory containing filtration model folders (default: {DEFAULT_FILTRATION_ROOT})",
    )
    parser.add_argument(
        "--blank_image-name", default=DEFAULT_BLANK_IMAGE_NAME,
        help=f"Standalone blank-image filtering selected-input filename (default: {DEFAULT_BLANK_IMAGE_NAME})",
    )
    parser.add_argument(
        "--correct_answer-name", default=DEFAULT_CORRECT_ANSWER_NAME,
        help=f"Standalone correct-answer filtering selected-input filename (default: {DEFAULT_CORRECT_ANSWER_NAME})",
    )
    parser.add_argument(
        "--source-input", type=Path, default=DEFAULT_INPUT,
        help=f"Original report-oriented JSONL used to rebuild the shared cohort (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Shared cohort JSONL (default: cohorts/shared_cohort/qa_facts/03_blank_image_correct_answer_majority_full_input.jsonl)",
    )
    parser.add_argument(
        "--min-votes", type=int, default=None,
        help="Default minimum votes for both conditions; default is strict majority of --models",
    )
    for condition in ("blank_image", "correct_answer"):
        parser.add_argument(
            f"--{condition.replace('_', '-')}-min-votes", type=int,
            help=f"Minimum {condition.replace('_', '-')} filtering votes; overrides --min-votes for this filter",
        )
    parser.add_argument(
        "--votes-csv", type=Path,
        help="Vote audit CSV (default: beside the shared cohort JSONL)",
    )
    return parser.parse_args()


def _write_vote_manifest(
    path: Path,
    blank_image_votes: dict[SampleKey, set[str]],
    correct_answer_votes: dict[SampleKey, set[str]],
    models: list[str],
    threshold: int,
    correct_answer_threshold: int | None = None,
) -> None:
    correct_answer_threshold = threshold if correct_answer_threshold is None else correct_answer_threshold
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "report_id", "qa_id", "anatomies", "model_count",
        "blank_image_votes", "blank_image_vote_fraction", "blank_image_models",
        "correct_answer_votes", "correct_answer_vote_fraction", "correct_answer_models",
        "joint_votes", "joint_models", "threshold_per_condition",
        "blank_image_threshold", "correct_answer_threshold", "selected",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        all_keys = set(blank_image_votes) | set(correct_answer_votes)
        for key in sorted(
            all_keys, key=lambda item: (item[0] or "", item[1] or "", item[2])
        ):
            blank_image_models = blank_image_votes.get(key, set())
            correct_answer_models = correct_answer_votes.get(key, set())
            joint_models = blank_image_models & correct_answer_models
            blank_image_count = len(blank_image_models)
            correct_answer_count = len(correct_answer_models)
            writer.writerow({
                "report_id": key[0] or "",
                "qa_id": key[1] or "",
                "anatomies": json.dumps(key[2], ensure_ascii=False),
                "model_count": len(models),
                "blank_image_votes": blank_image_count,
                "blank_image_vote_fraction": blank_image_count / len(models),
                "blank_image_models": ";".join(sorted(blank_image_models)),
                "correct_answer_votes": correct_answer_count,
                "correct_answer_vote_fraction": correct_answer_count / len(models),
                "correct_answer_models": ";".join(sorted(correct_answer_models)),
                "joint_votes": len(joint_models),
                "joint_models": ";".join(sorted(joint_models)),
                "threshold_per_condition": threshold if threshold == correct_answer_threshold else "",
                "blank_image_threshold": threshold,
                "correct_answer_threshold": correct_answer_threshold,
                "selected": blank_image_count >= threshold and correct_answer_count >= correct_answer_threshold,
            })


def _qa_counts(path: Path) -> dict:
    records = _read_rows(path)
    types = Counter(str(qa.get("question_type") or "unknown")
                    for record in records for qa in record.get("vqa_pairs", []))
    return {"reports": len(records), "qas": sum(types.values()),
            "question_types": dict(sorted(types.items()))}


def main() -> None:
    args = _parse_args()
    models = list(dict.fromkeys(args.models))
    if len(models) != len(args.models):
        raise SystemExit("--models must not contain duplicates; each model casts one vote.")
    if any(Path(model).name != model or model in {".", ".."} for model in models):
        raise SystemExit("Each --models value must be a simple model directory name.")
    threshold = args.min_votes if args.min_votes is not None else len(models) // 2 + 1
    if args.min_votes is not None and not 1 <= threshold <= len(models):
        raise SystemExit(f"--min-votes must be between 1 and {len(models)}.")
    thresholds = {}
    for condition in ("blank_image", "correct_answer"):
        value = getattr(args, f"{condition}_min_votes")
        thresholds[condition] = threshold if value is None else value
        if not 1 <= thresholds[condition] <= len(models):
            raise SystemExit(f"--{condition.replace('_', '-')}-min-votes must be between 1 and {len(models)}.")

    filtration_root = args.filtration_root.expanduser().resolve()
    source_path = args.source_input.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else shared_cohort_path(filtration_root.parent)
    )
    votes_csv = (
        args.votes_csv.expanduser().resolve()
        if args.votes_csv
        else output_path.with_name(f"{output_path.stem}_votes.csv")
    )
    if not source_path.is_file():
        raise SystemExit(f"Source input not found: {source_path}")

    blank_image_votes: dict[SampleKey, set[str]] = defaultdict(set)
    correct_answer_votes: dict[SampleKey, set[str]] = defaultdict(set)
    input_counts: dict[str, dict[str, int]] = {}
    input_paths = {}
    for model in models:
        model_dir = filtration_root / model / "qa_facts"
        blank_image_path = filtration_cohort_input(model_dir, args.blank_image_name)
        correct_answer_path = filtration_cohort_input(model_dir, args.correct_answer_name)
        if not blank_image_path.is_file():
            raise SystemExit(f"Blank-image filtering selected input for model {model!r} not found: {blank_image_path}")
        if not correct_answer_path.is_file():
            raise SystemExit(f"Correct-answer filtering selected input for model {model!r} not found: {correct_answer_path}")
        model_blank_image_keys = _sample_keys(blank_image_path)
        model_correct_answer_keys = _sample_keys(correct_answer_path)
        input_counts[model] = {
            "blank_image": len(model_blank_image_keys),
            "correct_answer": len(model_correct_answer_keys),
        }
        input_paths[model] = {"blank_image": str(blank_image_path), "correct_answer": str(correct_answer_path)}
        for key in model_blank_image_keys:
            blank_image_votes[key].add(model)
        for key in model_correct_answer_keys:
            correct_answer_votes[key].add(model)

    candidate_keys = set(blank_image_votes) | set(correct_answer_votes)
    selected = {
        key for key in candidate_keys
        if len(blank_image_votes.get(key, set())) >= thresholds["blank_image"]
        and len(correct_answer_votes.get(key, set())) >= thresholds["correct_answer"]
    }
    if not selected:
        raise SystemExit(
            f"No samples met blank-image {thresholds['blank_image']}/{len(models)} and "
            f"correct_answer {thresholds['correct_answer']}/{len(models)} vote thresholds; "
            "no shared cohort was written."
        )

    missing_source_keys = selected - _sample_keys(source_path)
    if missing_source_keys:
        raise SystemExit(
            f"{len(missing_source_keys)} voted samples are absent from the source input; "
            "check that all model files and --source-input come from the same QA export."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_count = _write_filtered_input(source_path, output_path, selected)
    _write_vote_manifest(votes_csv, blank_image_votes, correct_answer_votes, models,
                         thresholds["blank_image"], thresholds["correct_answer"])
    summary_path = output_path.with_name(f"{output_path.stem}_summary.json")
    log_path = output_path.with_suffix(".log")
    condition_pass_counts = {
        condition: sum(len(votes.get(key, set())) >= thresholds[condition] for key in candidate_keys)
        for condition, votes in (("blank_image", blank_image_votes), ("correct_answer", correct_answer_votes))
    }
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": models, "model_count": len(models), "thresholds": thresholds,
        "source_input": str(source_path), "filtration_root": str(filtration_root),
        "output": str(output_path), "votes_csv": str(votes_csv),
        "condition_input_paths": input_paths, "model_retained_qas": input_counts,
        "candidate_qas": len(candidate_keys), "condition_passing_qas": condition_pass_counts,
        "selected_unique_qas": len(selected),
        "source_counts": _qa_counts(source_path), "cohort_counts": _qa_counts(output_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"Created: {summary['created_at']}", f"Models voting: {', '.join(models)}",
             f"Thresholds: blank-image {thresholds['blank_image']}/{len(models)}; correct-answer {thresholds['correct_answer']}/{len(models)}"]
    for model in models:
        lines.append(
            f"{model} retained samples — blank-image: {input_counts[model]['blank_image']}; "
            f"correct_answer: {input_counts[model]['correct_answer']}"
        )
    lines.extend([
        f"Source counts: {json.dumps(summary['source_counts'], sort_keys=True)}",
        f"Unique samples retained under either condition: {len(candidate_keys)}",
        f"Samples meeting blank-image threshold: {condition_pass_counts['blank_image']}",
        f"Samples meeting correct-answer threshold: {condition_pass_counts['correct_answer']}",
        f"Samples meeting both thresholds: {len(selected)}",
        f"Report/QA samples written: {selected_count}",
        f"Cohort counts: {json.dumps(summary['cohort_counts'], sort_keys=True)}",
        f"Shared input: {output_path}", f"Vote manifest: {votes_csv}",
        f"Summary: {summary_path}", f"Log: {log_path}",
    ])
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
