import json
import csv
from collections import Counter
from pathlib import Path
from src.bench.qa_anatomy import anatomy_names, anatomy_fields

FILTER_LABELS = {"blank_image": "blank-image", "correct_answer": "correct-answer"}


def _vote_anatomies(vote):
    if "anatomies" in vote:
        return anatomy_names(json.loads(vote["anatomies"])) or ("no anatomy",)
    return anatomy_names(vote) or ("no anatomy",)


def _infer_cohort_source(path):
    """Find the agentic QA source paired with a versioned our_vN cohort."""
    path = Path(path)
    for cohort_root in path.parents:
        if (cohort_root.name.startswith("our_v")
                and cohort_root.parent.name == "benchmarking"):
            version = cohort_root.name.removeprefix("our_").split("_", 1)[0]
            candidate = (
                cohort_root.parent.parent / "outputs" / f"agentic_{version}"
                / "qa_facts.jsonl"
            )
            if candidate.exists():
                return candidate
    return None


def _load_qa_metadata(metadata_sources):
    metadata = {}
    for metadata_source in metadata_sources:
        with Path(metadata_source).open(encoding="utf-8") as stream:
            source_records = (json.loads(line) for line in stream if line.strip())
            for record in source_records:
                facts_by_id = {
                    str(fact["fact_id"]): fact
                    for fact in record.get("facts", [])
                    if isinstance(fact, dict) and fact.get("fact_id") is not None
                }
                for qa in record.get("vqa_pairs", []):
                    if not isinstance(qa, dict):
                        continue
                    qa_id = qa.get("qa_id") or qa.get("question")
                    anatomies = set()
                    for fact_id in qa.get("fact_ids", []):
                        fact = facts_by_id.get(str(fact_id), {})
                        data = fact.get("candidate", fact)
                        anatomy = data.get("anatomical_object") or data.get("anatomy")
                        if anatomy:
                            anatomies.add(str(anatomy).strip())
                    metadata.setdefault((str(record.get("report_id") or ""), str(qa_id or "")), qa)
                    for anatomy in anatomies or {None}:
                        metadata.setdefault(
                            (str(record.get("report_id") or ""),
                             str(qa_id or ""), anatomy or ""),
                            qa,
                        )
    return metadata


def count_cohort_votes(cohort_path, cohort_csv_path, *, exclude=None):
    """Count anatomy and VQA tasks passing blank-image, correct-answer, and both filters.

    Returns a mapping for ``blank_image``, ``correct_answer``, and ``total`` (passes both).
    Each value contains ``anatomy`` and ``qa_type`` Counters. ``exclude`` may
    be a question-type prefix such as ``"anatomy_identification"``.
    """
    cohort_path = Path(cohort_path)
    cohort_csv_path = Path(cohort_csv_path)
    source_path = _infer_cohort_source(cohort_path)
    metadata_sources = [cohort_path]
    if source_path is not None:
        metadata_sources.append(source_path)
    metadata = _load_qa_metadata(metadata_sources)

    excluded_prefixes = (exclude,) if isinstance(exclude, str) else tuple(exclude or ())
    counts = {
        condition: {"anatomy": Counter(), "qa_type": Counter()}
        for condition in ("blank_image", "correct_answer", "total")
    }
    counted_questions = {condition: set() for condition in counts}
    with cohort_csv_path.open(encoding="utf-8", newline="") as stream:
        for vote in csv.DictReader(stream):
            key = (
                vote.get("report_id", ""),
                vote.get("qa_id", ""),
                vote.get("anatomy", ""),
            )
            qa = metadata.get(key[:2], {})
            qa_type = str(qa.get("question_type") or "unknown")
            if any(qa_type.startswith(prefix) for prefix in excluded_prefixes):
                continue

            blank_image_threshold = int(vote.get("blank_image_threshold") or vote.get("threshold_per_condition") or vote.get("threshold_per_stage") or 1)
            correct_answer_threshold = int(vote.get("correct_answer_threshold") or vote.get("threshold_per_condition") or vote.get("threshold_per_stage") or 1)
            passes_blank_image = int(vote.get("blank_image_votes") or 0) >= blank_image_threshold
            passes_correct_answer = int(vote.get("correct_answer_votes") or 0) >= correct_answer_threshold
            anatomies = _vote_anatomies(vote)
            for condition, passes in (
                ("blank_image", passes_blank_image),
                ("correct_answer", passes_correct_answer),
                ("total", passes_blank_image and passes_correct_answer),
            ):
                if passes:
                    counts[condition]["anatomy"].update(anatomies)
                    # A vote row is a QA-anatomy pair. Count each question only
                    # once per condition in the QA-type distribution.
                    question_id = (key[0], key[1])
                    if question_id not in counted_questions[condition]:
                        counts[condition]["qa_type"][qa_type] += 1
                        counted_questions[condition].add(question_id)
    return counts


