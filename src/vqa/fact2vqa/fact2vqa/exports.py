"""CSV report input and separate audit/training exports, with resumable checkpoints."""

import csv
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .pipeline import accepted_dataset

FACT_STAGES = {"extract", "verify_facts"}
FINAL_QA_FIELDS = ("qa_id", "fact_ids", "question_type", "question", "answer")


def _load_report_data(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return volume reports and stable in-memory IDs for exact report text."""
    reports = {}
    report_ids = {}
    supplied_ids = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"VolumeName", "Findings_EN", "Impressions_EN"}.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required column(s): {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, 2):
            report_id = (row.get("VolumeName") or "").strip()
            if not report_id:
                raise ValueError(f"Missing VolumeName in {path} at row {row_number}")
            if report_id in reports:
                raise ValueError(f"Duplicate VolumeName in {path}: {report_id}")
            findings, impressions = row.get("Findings_EN") or "", row.get("Impressions_EN") or ""
            report = f"Findings:\n{findings}\n\nImpressions:\n{impressions}"
            supplied_id = (row.get("report_id") or "").strip()
            if supplied_id:
                previous = supplied_ids.setdefault(supplied_id, report)
                if previous != report:
                    raise ValueError(
                        f"report_id {supplied_id!r} refers to different report text in {path}"
                    )
            # The content-derived ID is authoritative for deduplication, even
            # when a CSV supplies per-row IDs. Keep VolumeName as the output ID.
            content_id = hashlib.sha256(report.encode("utf-8")).hexdigest()
            reports[report_id] = report
            report_ids[report_id] = content_id
    return reports, report_ids


def load_reports(path: Path) -> dict[str, str]:
    """Use the same CSV columns and report assembly as the repository main.py."""
    return _load_report_data(path)[0]


def _copy_result_for_volume(result: dict, volume_id: str, report: str) -> dict:
    """Map one processed report back to a volume while preserving provenance."""
    copied = {**result, "report_id": volume_id, "report": report}
    if volume_id != result["report_id"]:
        copied["model_calls"] = [
            {**call, "reused_from": result["report_id"]}
            for call in result.get("model_calls", [])
        ]
    return copied


def _paths(output_dir, output_file=None):
    root = Path(output_dir)
    accepted = Path(output_file) if output_file is not None else root / "qa_facts.jsonl"
    if accepted.suffix != ".jsonl":
        raise ValueError("Output file must have a .jsonl extension")
    return (root / "generation_pipeline" / "facts.json",
            root / "generation_pipeline" / "qa.json", accepted)


def _result_hash(result):
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _accepted_record(result):
    """Keep clinical facts intact and export only the QA fields needed for use."""
    dataset = accepted_dataset(result, include_unused_facts=True)
    qas = []
    for original in dataset["vqa_pairs"]:
        qa = {key: original[key] for key in FINAL_QA_FIELDS}
        if original["subtype"]:
            qa["subtype"] = original["subtype"]
        qas.append(qa)
    return {"report_id": result["report_id"], "report": result.get("report"),
            "facts": dataset["facts"], "vqa_pairs": qas}


def _documents(results):
    facts, qas, accepted = [], [], []
    seen = set()
    for original in results:
        result = {**original, "report": original.get("report")}
        if result["report_id"] in seen:
            raise ValueError(f"Duplicate report_id in results: {result['report_id']}")
        seen.add(result["report_id"])
        common = {"report_id": result["report_id"], "result_hash": _result_hash(result)}
        facts.append({
            **common, "report": result["report"], "facts": result["facts"],
            "summary": result["summary"],
            "errors": [e for e in result["errors"] if e["stage"] in FACT_STAGES],
            "model_calls": [c for c in result["model_calls"] if c["stage"] in FACT_STAGES],
        })
        if "prompt_version" in result:
            facts[-1]["prompt_version"] = result["prompt_version"]
        # Preserve legacy fields so older checkpoint hashes still round-trip.
        if "fact_coverage" in result:
            facts[-1]["fact_coverage"] = result["fact_coverage"]
        qas.append({
            **common, "vqa_pairs": result["vqa_pairs"],
            "errors": [e for e in result["errors"] if e["stage"] not in FACT_STAGES],
            "model_calls": [c for c in result["model_calls"] if c["stage"] not in FACT_STAGES],
        })
        if "prompt_version" in result:
            qas[-1]["prompt_version"] = result["prompt_version"]
        accepted.append(_accepted_record(result))
    return facts, qas, accepted


def _legacy_accepted_records(result):
    """Recognize historical exports without changing their audit data or hashes."""
    records = [qa for qa in result["vqa_pairs"] if qa["accepted"]]
    if not records or any("retained_paraphrases" not in qa for qa in records):
        return ()
    dataset = accepted_dataset(result, include_unused_facts=True)
    full_qas = [{**qa["candidate"], "qa_id": qa["qa_id"],
                 "paraphrases": qa["retained_paraphrases"]} for qa in records]
    full = {"report_id": result["report_id"], "facts": dataset["facts"], "vqa_pairs": full_qas}
    compact_qas = []
    for original in full_qas:
        qa = {key: original[key] for key in (*FINAL_QA_FIELDS, "paraphrases")}
        if original["subtype"]:
            qa["subtype"] = original["subtype"]
        compact_qas.append(qa)
    compact = {**full, "vqa_pairs": compact_qas}
    return full, compact


def _matches_with_allowed_facts(record, expected):
    """Validate the audit projection while allowing rule-based anatomy additions."""
    if not isinstance(record, dict) or not isinstance(expected, dict):
        return False
    actual_facts, expected_facts = record.get("facts"), expected.get("facts")
    if not isinstance(actual_facts, list) or not isinstance(expected_facts, list):
        return False
    expected_ids = {
        fact.get("fact_id") for fact in expected_facts
        if isinstance(fact, dict) and isinstance(fact.get("fact_id"), str)
    }
    actual_by_id = {}
    for fact in actual_facts:
        if not isinstance(fact, dict) or not isinstance(fact.get("fact_id"), str):
            return False
        fact_id = fact["fact_id"]
        if fact_id in actual_by_id:
            return False
        actual_by_id[fact_id] = fact
        if fact_id not in expected_ids and not fact_id.startswith("anatomy_"):
            return False
    expected_by_id = {}
    for fact in expected_facts:
        if not isinstance(fact, dict) or not isinstance(fact.get("fact_id"), str):
            return False
        if fact["fact_id"] in expected_by_id:
            return False
        expected_by_id[fact["fact_id"]] = fact
    if any(actual_by_id.get(fact_id) != fact for fact_id, fact in expected_by_id.items()):
        return False
    actual_qas, expected_qas = record.get("vqa_pairs"), expected.get("vqa_pairs")
    if not isinstance(actual_qas, list) or not isinstance(expected_qas, list):
        return False
    expected_qa_ids = {qa["qa_id"] for qa in expected_qas}
    clinical_qas, seen = [], set()
    for qa in actual_qas:
        if not isinstance(qa, dict) or not isinstance(qa.get("qa_id"), str):
            return False
        qa_id = qa["qa_id"]
        if qa_id in seen:
            return False
        seen.add(qa_id)
        if qa_id in expected_qa_ids:
            clinical_qas.append(qa)
        elif not qa_id.startswith("anatomy_"):
            return False
        else:
            references = qa.get("fact_ids")
            if (not isinstance(references, list) or not references
                    or any(not isinstance(fid, str) or fid not in actual_by_id
                           for fid in references)):
                return False
    projected = {**record, "facts": expected_facts, "vqa_pairs": clinical_qas}
    # Added by the rule-based anatomy merger; not part of the generation audit.
    projected.pop("sample_path", None)
    return projected == expected


def _write_document(path, document):
    """Replace JSON/JSONL atomically so interrupted writes cannot truncate a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            if path.suffix == ".jsonl":
                for record in document:
                    json.dump(record, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    stream.write("\n")
            else:
                json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_outputs(output_dir: Path, results: list[dict], *, preserve_enrichments: bool = True,
                 output_file: Path | None = None) -> None:
    """Write JSON audit arrays and one report's accepted facts/QAs per JSONL line."""
    paths = _paths(output_dir, output_file)
    facts, qas, accepted = _documents(results)
    if preserve_enrichments and (paths[2].exists() or paths[2].with_suffix(".json").exists()):
        previous = {record["report_id"]: record for record in _read_accepted(paths[2])}
        for index, expected in enumerate(accepted):
            record = previous.get(expected["report_id"])
            if _matches_with_allowed_facts(record, expected):
                accepted[index] = record
    for path, document in zip(paths, (facts, qas, accepted)):
        _write_document(path, document)


def _read_accepted(path):
    """Prefer JSONL; read legacy JSON only when the new export is absent."""
    if not path.exists():
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path.name} line {line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path.name} line {line_number}: expected a JSON object")
            records.append(record)
    return records


def load_outputs(output_dir: Path, *, output_file: Path | None = None) -> list[dict]:
    """Reconstruct results only from a complete, mutually consistent checkpoint."""
    paths = _paths(output_dir, output_file)
    if not any(path.exists() for path in (*paths, paths[2].with_suffix(".json"))):
        return []
    try:
        facts, qas = [json.loads(path.read_text(encoding="utf-8")) for path in paths[:2]]
        accepted = _read_accepted(paths[2])
        if not all(isinstance(document, list) for document in (facts, qas, accepted)):
            raise ValueError("audit files must contain JSON arrays and the accepted export must contain report records")
        if not len(facts) == len(qas) == len(accepted):
            raise ValueError("report counts differ between output files")
        results, seen = [], set()
        for fact, qa, clean in zip(facts, qas, accepted):
            report_id = fact["report_id"]
            if report_id in seen or qa["report_id"] != report_id or clean["report_id"] != report_id:
                raise ValueError("report IDs are duplicated or inconsistent")
            if fact.get("prompt_version") != qa.get("prompt_version"):
                raise ValueError("prompt versions differ between audit files")
            seen.add(report_id)
            result = {
                "report_id": report_id, "report": fact["report"], "facts": fact["facts"],
                "vqa_pairs": qa["vqa_pairs"],
                "errors": fact["errors"] + qa["errors"],
                "model_calls": fact["model_calls"] + qa["model_calls"], "summary": fact["summary"],
            }
            if "prompt_version" in fact:
                result["prompt_version"] = fact["prompt_version"]
            if "fact_coverage" in fact:
                result["fact_coverage"] = fact["fact_coverage"]
            if fact["result_hash"] != qa["result_hash"] or fact["result_hash"] != _result_hash(result):
                raise ValueError("audit files do not describe the same unchanged result")
            accepted_record = _accepted_record(result)
            if clean != accepted_record:
                # Older exports retain full metadata and/or question variants.
                # Validate their original projection without modifying the audit.
                full = {"report_id": report_id, **accepted_dataset(result, include_unused_facts=True)}
                without_report = {key: value for key, value in accepted_record.items()
                                  if key != "report"}
                compatible_records = (accepted_record, without_report, full,
                                      *_legacy_accepted_records(result))
                if not any(_matches_with_allowed_facts(clean, compatible)
                           for compatible in compatible_records):
                    raise ValueError("accepted export does not match audit decisions")
            results.append(result)
        return results
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid checkpoint in {output_dir}: {exc}. "
                         "Use a new output directory or --overwrite.") from exc


def _run_pending(pipeline, pending, workers):
    """Yield finished reports while keeping at most workers requests in flight."""
    if workers == 1:
        for report_id, report in pending:
            yield pipeline.run(report, report_id=report_id), report
        return
    iterator = iter(pending)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fact2vqa") as executor:
        futures = {}

        def submit_next():
            item = next(iterator, None)
            if item is not None:
                report_id, report = item
                futures[executor.submit(pipeline.run, report, report_id=report_id)] = report

        for _ in range(min(workers, len(pending))):
            submit_next()
        try:
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    report = futures.pop(future)
                    yield future.result(), report
                    submit_next()
        finally:
            for future in futures:
                future.cancel()


def run_reports(pipeline, reports_file: Path, output_dir: Path, *, n: int | None = None,
                save_every: int = 25, overwrite: bool = False, workers: int = 1,
                output_file: Path | None = None) -> list[dict]:
    """Process selected rows with coordinated checkpoints in CSV order.

    With workers > 1, pipeline.run must isolate mutable model state per thread;
    the CLI's configured pipeline does this automatically.
    """
    if n is not None and n < 1:
        raise ValueError("N must be at least 1")
    if save_every < 1:
        raise ValueError("--save-every must be at least 1")
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    reports, report_ids = _load_report_data(reports_file)
    if n is not None and n > len(reports):
        raise ValueError(f"Requested {n} reports, but {reports_file} contains only {len(reports)}")
    selected = list(reports.items())[:n]
    export_options = {"output_file": output_file} if output_file is not None else {}
    results = [] if overwrite else load_outputs(output_dir, **export_options)
    requested_version = getattr(pipeline, "prompt_version", None)
    if requested_version is not None:
        for result in results:
            saved_version = result.get("prompt_version", "v1")
            if saved_version != requested_version:
                raise ValueError(f"Checkpoint uses {saved_version} prompts, but this run uses {requested_version}; "
                                 "use a new output directory or --overwrite.")
    completed = {
        result["report_id"]: result for result in results
        if not any(call.get("error") for call in result.get("model_calls", []))
    }
    for report_id, report in selected:
        saved = next((result for result in results if result["report_id"] == report_id), None)
        if saved is not None and saved["report"] != report:
            raise ValueError(f"Report text changed for {report_id}; use a new output directory or --overwrite.")
    result_by_id = {result["report_id"]: result for result in results}
    selected_groups = {}
    for volume_id, report in selected:
        content_id = report_ids[volume_id]
        group = selected_groups.setdefault(content_id, {"report": report, "volumes": []})
        if group["report"] != report:
            raise RuntimeError("SHA-256 collision while grouping report text")
        group["volumes"].append(volume_id)

    pending = []
    pending_volumes = {}
    reused = False
    all_ids_by_content = {}
    for volume_id, content_id in report_ids.items():
        all_ids_by_content.setdefault(content_id, []).append(volume_id)
    for content_id, group in selected_groups.items():
        report = group["report"]
        volumes = group["volumes"]
        # Reuse any successful matching checkpoint for this exact report text.
        source = next((completed[volume_id]
                       for volume_id in all_ids_by_content[content_id]
                       if volume_id in completed
                       and completed[volume_id].get("report") == report), None)
        if source is not None:
            for volume_id in volumes:
                if volume_id in completed:
                    continue
                old = result_by_id.get(volume_id)
                if old is not None:
                    results.remove(old)
                copied = _copy_result_for_volume(source, volume_id, report)
                results.append(copied)
                result_by_id[volume_id] = copied
                reused = True
            continue

        representative = volumes[0]
        pending.append((representative, report))
        pending_volumes[representative] = volumes
        for volume_id in volumes:
            old = result_by_id.get(volume_id)
            if old is not None:
                results.remove(old)
                result_by_id.pop(volume_id, None)

    # Failed attempts remain in the audit files until retried, then the new
    # result replaces them so each volume has one checkpoint record.
    order = {report_id: index for index, report_id in enumerate(reports)}

    def checkpoint():
        results.sort(key=lambda result: order.get(result["report_id"], len(order)))
        if overwrite:
            save_outputs(output_dir, results, preserve_enrichments=False, **export_options)
        else:
            save_outputs(output_dir, results, **export_options)

    unsaved = reused
    try:
        for index, (result, report) in enumerate(_run_pending(pipeline, pending, workers), 1):
            volumes = pending_volumes[result["report_id"]]
            for volume_id in volumes:
                mapped = _copy_result_for_volume(result, volume_id, report)
                results.append(mapped)
                result_by_id[volume_id] = mapped
            unsaved = True
            print(f"Processed {index}/{len(pending)} distinct reports for {len(volumes)} volume(s): "
                  f"{result['report_id']} ({result['summary']})")
            if index % save_every == 0:
                checkpoint()
                unsaved = False
    finally:
        if unsaved or not pending:
            checkpoint()
    print(f"Saved {len(pending)} distinct reports ({len(results)} volume records) -> {output_dir}")
    return results
