"""Run blank-image filtering and correct-answer filtering, then prepare remaining inputs.

Filters: ``blank_image`` runs on blank volumes; ``correct_answer`` runs on the original CT (``no_mask``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import DATA_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = DATA_ROOT
DEFAULT_INPUT = DEFAULT_DATA_ROOT / "outputs/agentic_v3/qa_facts.jsonl"
from src.bench.qa_anatomy import anatomy_names
from src.bench.cohort_paths import DEFAULT_BENCHMARK_ROOT, model_cohort_dir

DEFAULT_JUDGE_PYTHON = Path(sys.executable)


def _id(value: Any) -> str | None:
    return None if value is None else str(value)


def _qa_identity(qa: dict[str, Any]) -> str | None:
    return _id(qa.get("qa_id") if qa.get("qa_id") is not None else qa.get("question"))


def _sample_key(row: dict[str, Any]) -> tuple[str | None, str | None, tuple[str, ...]]:
    qa_id = row.get("qa_id") if row.get("qa_id") is not None else row.get("question")
    return _id(row.get("report_id")), _id(qa_id), anatomy_names(row)


def _fact_anatomy(fact: dict[str, Any]) -> str | None:
    data = fact.get("candidate", fact)
    anatomy = data.get("anatomical_object") or data.get("anatomy")
    return str(anatomy).strip() if anatomy and str(anatomy).strip() else None


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _write_filtered_input(
    source_path: Path,
    output_path: Path,
    selected: set[tuple[str | None, str | None, tuple[str, ...]]],
) -> int:
    """Keep complete selected QAs and their facts; never prune one target organ."""
    selected = {(report_id, qa_id, anatomy_names(anatomies))
                for report_id, qa_id, anatomies in selected}
    kept_samples = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open(encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            report_id = _id(record.get("report_id"))
            facts = record.get("facts") or []
            facts_by_id = {str(f["fact_id"]): f for f in facts if f.get("fact_id") is not None}
            kept_qas = []
            kept_fact_ids = set()
            for qa in record.get("vqa_pairs") or []:
                fact_ids = [str(fid) for fid in qa.get("fact_ids") or []]
                anatomies = anatomy_names([_fact_anatomy(facts_by_id[fid])
                                          for fid in fact_ids if fid in facts_by_id])
                if (report_id, _qa_identity(qa), anatomies) not in selected:
                    continue
                kept_qas.append(qa)
                kept_fact_ids.update(fact_ids)
                kept_samples += 1
            if kept_qas:
                filtered = dict(record, vqa_pairs=kept_qas,
                                facts=[f for f in facts if str(f.get("fact_id")) in kept_fact_ids])
                target.write(json.dumps(filtered, ensure_ascii=False) + "\n")
    return kept_samples


def _run(command: list[str]) -> None:
    print("+", " ".join(repr(part) for part in command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _inference_command(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
    experiment: str | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "src/bench/run_masked_vqa.py"),
        "--model", args.model,
        "--input", str(input_path),
        "--output", str(output_path),
        "--seed", str(args.seed),
    ]
    if args.limit is not None:
        command.extend(("--limit", str(args.limit)))
    if args.image_root:
        command.extend(("--image-root", str(args.image_root)))
    if args.mask_root:
        command.extend(("--mask-root", str(args.mask_root)))
    if args.model_path:
        command.extend(("--model-path", args.model_path))
    if args.model_dir:
        command.extend(("--model-dir", args.model_dir))
    for source in args.reuse_from:
        command.extend(("--reuse-from", str(source)))
    command.extend(("--device", args.device))
    if experiment is not None:
        command.extend(("--perturbations", experiment))
    else:
        command.extend(("--experiment-set", args.full_experiment_set))
    return command


def _judge(
    prediction_path: Path,
    judged_path: Path,
    *,
    model: str,
    judge_python: Path,
    judge_model: str | None,
    batch_size: int,
    judge_provider: str = "openai",
) -> list[dict[str, Any]]:
    prediction_rows = _read_rows(prediction_path)
    if not prediction_rows:
        judged_path.write_text("", encoding="utf-8")
        return []
    if not judge_python.is_file():
        raise FileNotFoundError(f"Judge Python not found: {judge_python}")
    command = [
        str(judge_python),
        str(REPO_ROOT / "src/evaluation/llm_judge.py"),
        "--input", str(prediction_path),
        "--output", str(judged_path),
        "--evaluated-model", model,
        "--batch-size", str(batch_size),
        "--provider", judge_provider,
    ]
    if judge_model:
        command.extend(("--model", judge_model))
    # Inference resumption can reorder rows. Never reuse judgments at stale indices.
    if judged_path.exists():
        for row in _read_rows(judged_path):
            index = row.get("_evaluation_index")
            if (not isinstance(index, int) or not 0 <= index < len(prediction_rows)
                    or (row.get("judge_label") not in {"correct", "incorrect", "abstention"}
                        and row.get("evaluation_status") != "skipped_model_error")
                    or any(row.get(key) != value for key, value in prediction_rows[index].items())):
                command.append("--overwrite")
                break
    _run(command)
    # Resumed judge runs append replacement rows for inference failures. Use
    # the latest result for each input row so an old skipped-error row cannot
    # keep a subsequently successful sample in the failure set.
    latest_by_index: dict[int, dict[str, Any]] = {}
    unindexed_rows: list[dict[str, Any]] = []
    for row in _read_rows(judged_path):
        index = row.get("_evaluation_index")
        if isinstance(index, int):
            latest_by_index[index] = row
        else:
            unindexed_rows.append(row)
    return [*unindexed_rows, *(latest_by_index[i] for i in sorted(latest_by_index))]


def _run_condition(args, input_path, prediction_path, judged_path, experiment, expected_keys):
    """Retry unresolved inference/judging and require complete results before filtering."""
    for attempt in range(1, 4):
        try:
            _run(_inference_command(args, input_path, prediction_path, experiment))
            predictions = {_sample_key(row): row for row in _read_rows(prediction_path)}
            unresolved = {
                key for key in expected_keys
                if key not in predictions or predictions[key].get("error")
                or predictions[key].get("prediction") is None
            }
            if unresolved:
                raise RuntimeError(f"{len(unresolved)} samples lack successful inference")
            judged = _judge(
                prediction_path, judged_path, model=args.model,
                judge_python=args.judge_python.expanduser(),
                judge_model=args.judge_model, batch_size=args.judge_batch_size,
                judge_provider=getattr(args, "judge_provider", "openai"),
            )
            valid = {
                _sample_key(row) for row in judged
                if not row.get("error")
                and row.get("evaluation_status") != "skipped_model_error"
                and row.get("judge_label") in {"correct", "incorrect", "abstention"}
            }
            unresolved = expected_keys - valid
            if unresolved:
                raise RuntimeError(f"{len(unresolved)} samples lack valid judgments")
            return judged
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            if attempt == 3:
                raise RuntimeError(
                    f"Dataset filtration {experiment} incomplete after 3 attempts. "
                    "resolve the errors and rerun to resume. No filtered input was generated."
                ) from exc
            print(f"Dataset filtration {experiment} attempt {attempt}/3 failed ({exc}), retrying", flush=True)


def _discarded_sample_keys(
    rows: list[dict[str, Any]], condition: str,
) -> set[tuple[str | None, str | None, tuple[str, ...]]]:
    """Discard only correct blank-image answers or incorrect original-CT answers."""
    discard_label = {"blank_image": "correct", "correct_answer": "incorrect"}[condition]
    return {
        _sample_key(row) for row in rows
        if not row.get("error")
        and row.get("evaluation_status") != "skipped_model_error"
        and row.get("judge_label") == discard_label
    }


def _split_filtration_keys(input_path: Path, limit: int | None):
    """Partition QA samples within the original report limit."""
    filtration_keys = set()
    bypass_keys = set()
    for record in _read_rows(input_path)[:limit]:
        facts = {str(fact["fact_id"]): fact for fact in record.get("facts", [])}
        for qa in record.get("vqa_pairs", []):
            anatomies = {
                _fact_anatomy(facts[str(fid)])
                for fid in qa.get("fact_ids", []) if str(fid) in facts
            } - {None}
            destination = bypass_keys if qa.get("question_type") in {
                "anatomy_identification-present", "anatomy_identification-missing"
            } else filtration_keys
            destination.add((_id(record.get("report_id")), _qa_identity(qa), anatomy_names(anatomies)))
    return filtration_keys, bypass_keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        help="Merged report-oriented VQA JSONL (default: outputs/agentic_v3/qa_facts.jsonl)",
    )
    parser.add_argument("--output-dir", type=Path, help="Output directory; reruns resume successful work")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--mask-root", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--model-dir")
    parser.add_argument(
        "--reuse-from", type=Path, action="append", default=[],
        help="Reuse matching successful predictions from a JSONL file; repeat for multiple sources",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--judge-python", type=Path, default=DEFAULT_JUDGE_PYTHON)
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-provider", choices=("openai", "openai-responses"),
                        default="openai")
    parser.add_argument("--judge-batch-size", type=int, default=10)
    parser.add_argument(
        "--filtration-condition", choices=("blank_image", "correct_answer"), required=True,
        help="Blank-image filtering (blank_image) or correct-answer filtering (correct_answer)",
    )
    parser.add_argument("--full-experiment-set", choices=("configured", "all"), default="all")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not 1 <= args.judge_batch_size <= 100:
        parser.error("--judge-batch-size must be between 1 and 100")
    return args


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input JSONL not found: {input_path}")
    if args.output_dir:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        output_dir = (
            DEFAULT_BENCHMARK_ROOT / "dataset_filtration" / args.model
            / input_path.stem
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort_dir = model_cohort_dir(output_dir)
    cohort_dir.mkdir(parents=True, exist_ok=True)
    print(f"Filtration run output: {output_dir}", flush=True)

    filtration_keys, bypass_keys = _split_filtration_keys(input_path, args.limit)
    print(f"Anatomy-identification samples bypassing dataset filtration: {len(bypass_keys)}", flush=True)

    # Each filter evaluates the entire non-anatomy-identification input.
    # Filter-specific names allow independent runs in one directory.
    condition = args.filtration_condition
    condition_input = output_dir / f"{condition}_input.jsonl"
    condition_count = _write_filtered_input(input_path, condition_input, filtration_keys)
    prediction_path = output_dir / f"{condition}_predictions.jsonl"
    judged_path = output_dir / f"{condition}_judged.jsonl"
    experiment = "blank_image" if condition == "blank_image" else "no_mask"
    if condition_count:
        judged_rows = _run_condition(
            args, condition_input, prediction_path, judged_path, experiment, filtration_keys,
        )
    else:
        prediction_path.write_text("", encoding="utf-8")
        judged_path.write_text("", encoding="utf-8")
        judged_rows = []
    discarded_keys = _discarded_sample_keys(judged_rows, condition)
    remaining_keys = (filtration_keys - discarded_keys) | bypass_keys
    full_input = cohort_dir / f"03_{condition}_full_input.jsonl"

    remaining_count = _write_filtered_input(input_path, full_input, remaining_keys)
    print(f"Samples left for full inference: {remaining_count}", flush=True)

    print(
        f"Dataset filtration complete for {args.filtration_condition}. Remaining input: {full_input}",
        flush=True,
    )


if __name__ == "__main__":
    main()
