"""Analyze judged predictions with paired report bootstraps."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.bench.qa_anatomy import anatomy_identity
from src.evaluation.metrics import LABELS, rates_from_counts

METRICS = ("accuracy", "coverage", "accuracy_when_answered", "abstention_rate")
MASKS = ("background_masking", "anatomy_masking")
MASK_EXPANSION_SETTINGS = {
    "anatomy_masking_expand_10pct": ("anatomy_masking", 10),
}
EFFECT_ALIASES = {
    "noise_global": "noise", "noise_roi": "noise",
    "blur_global": "gaussian_blur", "blur_roi": "gaussian_blur",
    "partial_volume_global": "partial_volume", "partial_volume_roi": "partial_volume",
    "motion_blur_global": "motion", "motion_blur_roi": "motion",
    "cupping_roi": "cupping",
}
Row = dict[str, Any]
Item = tuple[str, ...]
Pair = tuple[Row, Row]


@dataclass(frozen=True)
class Setting:
    masking: str
    scope: str
    effects: tuple[str, ...]
    shuffled: bool


@dataclass(frozen=True, order=True)
class Contrast:
    analysis: str
    comparison_type: str
    reference: str
    comparison: str
    masking: str
    corruption_scope: str
    effect: str


def parse_setting(name: str, control: str = "no_mask") -> Setting:
    if name == control:
        if name in {*MASKS, "blank_image", "blank_image", "full_mask", "slice_shuffling",
                    "noise", "motion", "partial_volume", "gaussian_blur", "cupping", *EFFECT_ALIASES} or "," in name:
            raise ValueError("--unmasked-control must name a clean, unmasked, ordered condition.")
        return Setting("none", "none", (), False)
    if name in MASK_EXPANSION_SETTINGS:
        masking, percent = MASK_EXPANSION_SETTINGS[name]
        scope = "background" if masking == "anatomy_masking" else "roi"
        return Setting(masking, scope, (f"mask_expansion_{percent}pct",), False)
    steps = name.split(",")
    masks = [step for step in steps if step in MASKS or step in {"blank_image", "blank_image", "full_mask"}]
    if len(masks) > 1:
        raise ValueError(f"Multiple masks in one condition are not supported: {name}")
    masking = masks[0] if masks else "none"
    if masking in {"blank_image", "blank_image"}:
        masking = "full_mask"
    operations = [step for step in steps if step not in {
        *MASKS, "blank_image", "blank_image", "full_mask", "no_mask", "anatomy_perturbation", "slice_shuffling", control
    }]
    if not operations:
        scope = "none"
    elif masking == "anatomy_masking":
        scope = "background"
    elif masking == "background_masking" or "anatomy_perturbation" in steps:
        scope = "roi"
    elif all(step.endswith("_roi") or step == "cupping" for step in operations):
        scope = "roi"
    elif any(step.endswith("_roi") for step in operations):
        scope = "mixed"
    else:
        scope = "global"
    return Setting(masking, scope, tuple(EFFECT_ALIASES.get(step, step) for step in operations),
                   "slice_shuffling" in steps)


def _usable(row: Row) -> bool:
    return (row.get("judge_label") in LABELS and not row.get("error")
            and row.get("evaluation_status") != "skipped_model_error")



def _item(row: Row, run_field: str) -> Item:
    qa = row.get("qa_id")
    return (str(row["question_type"]), str(row["report_id"]),
            str(qa if qa is not None else row["question"]), anatomy_identity(row),
            str(row[run_field]) if row.get(run_field) is not None else "")


def discover(paths: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for path in paths:
        path = path.expanduser().resolve()
        if path.is_dir():
            files.update(path.rglob("*_llm.jsonl"))
        elif path.is_file() and path.suffix == ".jsonl":
            files.add(path)
        else:
            raise ValueError(f"Expected a judged JSONL file or directory: {path}")
    if not files:
        raise ValueError("No judged files found (directories select only *_llm.jsonl).")
    return sorted(files)


def load_judgments(files: list[Path], allow_incomplete: bool = False) -> tuple[list[Row], Row]:
    rows: list[Row] = []
    superseded = 0
    snapshots = []
    for path in files:
        before = path.stat()
        latest: dict[tuple[str, int], int] = {}
        local: list[Row | None] = []
        # Read only bytes present at the start, rather than following a live writer.
        with path.open("rb") as stream:
            payload = stream.read(before.st_size)
        captured_size = len(payload)
        if allow_incomplete and payload and not payload.endswith(b"\n"):
            payload = payload[:payload.rfind(b"\n") + 1]
        with io.StringIO(payload.decode("utf-8")) as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not {"judge_label", "evaluation_status"}.intersection(row):
                    raise ValueError(f"Expected a judgment object at {path}:{number}")
                for field in ("model", "report_id", "question_type", "question", "answer", "perturbation"):
                    if row.get(field) is None or (field != "answer" and not str(row[field]).strip()):
                        raise ValueError(f"Missing {field!r} at {path}:{number}")
                if row.get("judge_label") not in (*LABELS, None):
                    raise ValueError(f"Invalid judge label at {path}:{number}")
                if row.get("judge_label") is None and row.get("evaluation_status") != "skipped_model_error":
                    raise ValueError(f"Unfinished judgment at {path}:{number}")
                row = dict(row)
                row["perturbation"] = ",".join(step.strip() for step in str(row["perturbation"]).split(","))
                if any(not step for step in row["perturbation"].split(",")):
                    raise ValueError(f"Empty condition operation at {path}:{number}")
                provenance = row.get("_evaluation_input")
                index = row.get("_evaluation_index")
                if provenance is not None and isinstance(index, int) and not isinstance(index, bool):
                    key = (str(provenance), index)
                    previous = latest.get(key)
                    # Judge resumption appends replacements for inference errors.
                    if previous is not None and local[previous].get("evaluation_status") == "skipped_model_error":
                        local[previous] = None
                        superseded += 1
                    latest[key] = len(local)
                local.append(row)
        after = path.stat()
        changed = (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
        replaced = (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
        if replaced or captured_size != before.st_size or after.st_size < before.st_size or (changed and not allow_incomplete):
            raise ValueError(f"Judgment file changed while loading; wait for judging to finish: {path}")
        snapshots.append({"file": str(path), "file_size_at_start": before.st_size,
                          "captured_bytes": len(payload), "trailing_bytes_ignored": captured_size - len(payload),
                          "changed_during_load": changed, "captured_rows": sum(row is not None for row in local)})
        rows.extend(row for row in local if row is not None)
    if not rows:
        raise ValueError("Judged inputs are empty.")

    by_source: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row.get("_evaluation_input"):
            by_source[str(row["_evaluation_input"])].append(row)
    checks = []
    for source_name, judgments in sorted(by_source.items()):
        source = Path(source_name)
        if not source.is_file():
            checks.append({"source": source_name, "status": "source_unavailable"})
            continue
        expected: dict[int, Row] = {}
        with source.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                if line.strip():
                    expected[index] = json.loads(line)
        seen = set()
        for row in judgments:
            index = row.get("_evaluation_index")
            if not isinstance(index, int) or isinstance(index, bool) or index not in expected:
                raise ValueError(f"Invalid source index for {source}: {index!r}")
            if any(row.get(key) != value for key, value in expected[index].items()):
                raise ValueError(f"Judgment no longer matches source {source}, line {index + 1}.")
            seen.add(index)
        missing = len(set(expected) - seen)
        checks.append({"source": source_name, "status": "incomplete" if missing else "complete",
                       "expected_rows": len(expected), "processed_rows": len(seen), "missing_rows": missing})
        if missing and not allow_incomplete:
            raise ValueError(f"Judging is incomplete for {source}: {missing} missing rows. "
                             "Wait for completion, or use --allow-incomplete for a preview.")
    preliminary = (any(check["status"] == "incomplete" for check in checks)
                   or any(snapshot["trailing_bytes_ignored"] or snapshot["changed_during_load"] for snapshot in snapshots))
    return rows, {"source_checks": checks, "input_snapshots": snapshots, "preliminary": preliminary,
                  "allow_incomplete": allow_incomplete, "superseded_model_error_rows": superseded,
                  "rows_without_source_provenance": sum(not row.get("_evaluation_input") for row in rows)}


def discover_contrasts(names: set[str], control: str) -> list[Contrast]:
    parse_setting(control, control)
    settings = {name: parse_setting(name, control) for name in names}
    contrasts = {
        Contrast("masking", "masking", MASKS[0], MASKS[1], "background_to_causal", "none", "none"),
        *(Contrast("masking", "masking", control, mask, mask, "none", "none") for mask in MASKS),
    }
    for name, setting in sorted(settings.items()):
        if setting.masking == "full_mask":
            continue
        if setting.shuffled:
            ordered = ",".join(step for step in name.split(",") if step != "slice_shuffling") or control
            if ordered == "anatomy_perturbation" and ordered not in names:
                ordered = control
            contrasts.add(Contrast("slice_shuffling", "slice_shuffling", ordered, name,
                                   setting.masking, setting.scope, ",".join(setting.effects) or "none"))
        elif setting.effects:
            reference = setting.masking if setting.masking in MASKS else control
            if name.startswith("anatomy_perturbation,") and "anatomy_perturbation" in names:
                reference = "anatomy_perturbation"
            contrasts.add(Contrast("perturbation", "added_perturbation", reference, name,
                                   setting.masking, setting.scope, ",".join(setting.effects)))
            # Corruption extent is a separate contrast from adding corruption.
            if setting.masking == "none" and setting.scope == "roi":
                global_names = [other for other, spec in settings.items()
                                if spec == Setting("none", "global", setting.effects, False)]
                expected_global = ",".join("cupping_global" if effect == "cupping" else effect for effect in setting.effects)
                global_name = global_names[0] if len(global_names) == 1 else expected_global
                contrasts.add(Contrast("perturbation", "corruption_scope", global_name, name,
                                       "none", "global_to_roi", ",".join(setting.effects)))
    if not any(contrast.analysis == "slice_shuffling" for contrast in contrasts):
        contrasts.add(Contrast("slice_shuffling", "slice_shuffling", control, "slice_shuffling", "none", "none", "none"))
    return sorted(contrasts)


def _values(counts: list[int]) -> dict[str, float | None]:
    rates = rates_from_counts(*counts)
    return {metric: rates[metric] for metric in METRICS}


def _mean_values(values: list[dict[str, float | None]]) -> dict[str, float | None]:
    # Keep the task set fixed: an undefined task rate makes its macro rate undefined.
    return {metric: (sum(value[metric] for value in values) / len(values)
                     if values and all(value[metric] is not None for value in values) else None)
            for metric in METRICS}


def _paired_values(pairs: list[Pair], macro: bool) -> tuple[Row, Row]:
    groups: dict[str, list[list[int]]] = defaultdict(lambda: [[0, 0, 0], [0, 0, 0]])
    for before, after in pairs:
        key = before["question_type"] if macro else "all"
        groups[key][0][LABELS.index(before["judge_label"])] += 1
        groups[key][1][LABELS.index(after["judge_label"])] += 1
    return tuple(_mean_values([_values(counts[side]) for counts in groups.values()])
                 for side in (0, 1))


def _quantile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    return values[left] + (values[right] - values[left]) * (position - left)


def bootstrap_intervals(pairs: list[Pair], macro: bool, samples: int, seed: int) -> dict[str, Row]:
    reports: dict[str, dict[str, list[int]]] = defaultdict(dict)
    tasks = sorted({before["question_type"] for before, _ in pairs})
    for before, after in pairs:
        task = before["question_type"] if macro else "all"
        counts = reports[str(before["report_id"])].setdefault(task, [0] * 6)
        counts[LABELS.index(before["judge_label"])] += 1
        counts[3 + LABELS.index(after["judge_label"])] += 1
    result = {metric: {"ci_low_pp": None, "ci_high_pp": None, "ci_valid_resamples": 0,
                       "ci_status": "disabled" if not samples else "insufficient_reports"}
              for metric in METRICS}
    if not samples or len(reports) < 2:
        return result
    clusters = [reports[key] for key in sorted(reports)]
    task_set = tasks if macro else ["all"]
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for _ in range(samples):
        totals = {task: [0] * 6 for task in task_set}
        for _ in clusters:
            for task, counts in clusters[rng.randrange(len(clusters))].items():
                for i, value in enumerate(counts):
                    totals[task][i] += value
        before = _mean_values([_values(counts[:3]) for counts in totals.values()])
        after = _mean_values([_values(counts[3:]) for counts in totals.values()])
        for metric in METRICS:
            if before[metric] is not None and after[metric] is not None:
                draws[metric].append(100 * (after[metric] - before[metric]))
    for metric, values in draws.items():
        result[metric]["ci_valid_resamples"] = len(values)
        if len(values) >= max(2, math.ceil(samples * 0.8)):
            values.sort()
            result[metric].update(ci_low_pp=_quantile(values, 0.025), ci_high_pp=_quantile(values, 0.975), ci_status="ok")
        else:
            result[metric]["ci_status"] = "insufficient_defined_resamples"
    return result


def _status(a: bool, b: bool, pairs: list[Pair]) -> str:
    if not a and not b:
        return "missing_both_conditions"
    if not a:
        return "missing_reference"
    if not b:
        return "missing_comparison"
    return "ok" if pairs else "no_valid_pairs"


def _compatible(before: Row, after: Row) -> bool:
    return (str(before["question"]).strip() == str(after["question"]).strip()
            and str(before["answer"]).strip() == str(after["answer"]).strip()
            and (not before.get("judge_model") or not after.get("judge_model")
                 or before["judge_model"] == after["judge_model"]))


def build_tables(rows: list[Row], *, samples: int = 1000, seed: int = 0,
                 control: str = "no_mask", shared_cohort: bool = False,
                 run_field: str = "run_id") -> tuple[dict[str, list[Row]], Row]:
    indexed: dict[tuple[str, str], dict[Item, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        indexed[(str(row["model"]), str(row["perturbation"]))][_item(row, run_field)].append(row)
    models = sorted({str(row["model"]) for row in rows})
    names = {str(row["perturbation"]) for row in rows}
    tasks_by_model = {model: sorted({str(row["question_type"]) for row in rows if str(row["model"]) == model})
                      for model in models}
    unique = {(model, name): {item: values[0] for item, values in items.items()
                             if len(values) == 1 and _usable(values[0])}
              for (model, name), items in indexed.items()}
    cohort = "shared_across_models" if shared_cohort else "model_retained"
    if shared_cohort:
        for name in sorted(names):
            common = set.intersection(*(set(unique.get((model, name), {})) for model in models))
            common = {item for item in common if all(
                _compatible(unique[(models[0], name)][item], unique[(model, name)][item]) for model in models)}
            for model in models:
                unique[(model, name)] = {item: row for item, row in unique.get((model, name), {}).items() if item in common}

    tables: dict[str, list[Row]] = {name: [] for name in (
        "condition_metrics", "masking_effects", "perturbation_effects", "slice_shuffling_effects", "label_transitions")}
    for model, name in sorted(indexed):
        setting = parse_setting(name, control)
        items = indexed[(model, name)]
        task_names = sorted({item[0] for item in items})
        valid = unique.get((model, name), {})
        for task, aggregation in [*((task, "task") for task in task_names), ("ALL", "micro"), ("ALL", "macro")]:
            selected = {item: values for item, values in items.items() if task == "ALL" or item[0] == task}
            judged = [row for item, row in valid.items() if item in selected]
            counts = Counter(row["judge_label"] for row in judged)
            scores = rates_from_counts(*(counts[label] for label in LABELS))
            included = task_names if task == "ALL" else [task]
            if aggregation == "macro":
                task_values = []
                for qtype in included:
                    task_counts = Counter(row["judge_label"] for row in judged if row["question_type"] == qtype)
                    task_values.append(_values([task_counts[label] for label in LABELS]))
                scores.update(_mean_values(task_values))
            raw = [row for values in selected.values() for row in values]
            tables["condition_metrics"].append({
                "model": model, "question_type": task, "aggregation": aggregation, "cohort": cohort,
                "condition": name, "masking": setting.masking, "corruption_scope": setting.scope,
                "effect": ",".join(setting.effects) or "none", "slice_shuffled": setting.shuffled,
                "included_tasks": "|".join(included), "task_count": len(included),
                "input_rows": len(raw), "unique_items": len(selected), "report_count": len({row["report_id"] for row in judged}),
                "ambiguous_items": sum(len(values) > 1 for values in selected.values()),
                "model_error_rows": sum(bool(row.get("error")) or row.get("evaluation_status") == "skipped_model_error" for row in raw),
                "unlabeled_rows": sum(row.get("judge_label") not in LABELS for row in raw),
                "excluded_not_shared": sum(len(values) == 1 and _usable(values[0]) and item not in valid for item, values in selected.items()),
                **scores,
            })

    contrasts = discover_contrasts(names, control)
    for contrast in contrasts:
        per_model: dict[str, dict[str, Row]] = {}
        for model in models:
            per_task = {}
            a = indexed.get((model, contrast.reference), {})
            b = indexed.get((model, contrast.comparison), {})
            for task in tasks_by_model[model]:
                a_items = {item for item in a if item[0] == task}
                b_items = {item for item in b if item[0] == task}
                candidates = a_items & b_items
                pairs = {}
                ambiguous = invalid = incompatible = 0
                for item in sorted(candidates):
                    if len(a[item]) != 1 or len(b[item]) != 1:
                        ambiguous += 1
                    elif not _usable(a[item][0]) or not _usable(b[item][0]):
                        invalid += 1
                    elif not _compatible(a[item][0], b[item][0]):
                        incompatible += 1
                    else:
                        pairs[item] = (a[item][0], b[item][0])
                per_task[task] = {"pairs": pairs, "reference_items": len(a_items), "comparison_items": len(b_items),
                                  "missing_reference_items": len(b_items - a_items), "missing_comparison_items": len(a_items - b_items),
                                  "ambiguous_pairs": ambiguous, "invalid_judgment_pairs": invalid,
                                  "incompatible_pairs": incompatible, "excluded_not_shared": 0}
            per_model[model] = per_task
        if shared_cohort:
            tasks = sorted(set().union(*(set(value) for value in per_model.values())))
            for task in tasks:
                common = set.intersection(*(set(per_model[model].get(task, {}).get("pairs", {})) for model in models))
                common = {item for item in common if all(
                    _compatible(per_model[models[0]][task]["pairs"][item][side], per_model[model][task]["pairs"][item][side])
                    for model in models for side in (0, 1))}
                for model in models:
                    if task in per_model[model]:
                        data = per_model[model][task]
                        data["excluded_not_shared"] = len(data["pairs"]) - len(common)
                        data["pairs"] = {item: pair for item, pair in data["pairs"].items() if item in common}

        for model, per_task in per_model.items():
            supported = sorted(task for task, data in per_task.items() if data["pairs"])
            aggregates = [(task, "task", [task]) for task in per_task]
            aggregates += [("ALL", "micro", supported), ("ALL", "macro", supported)]
            for task, aggregation, included in aggregates:
                data = [per_task[qtype] for qtype in included]
                diagnostics = {field: sum(value[field] for value in data) for field in (
                    "reference_items", "comparison_items", "missing_reference_items", "missing_comparison_items",
                    "ambiguous_pairs", "invalid_judgment_pairs", "incompatible_pairs", "excluded_not_shared")}
                pairs = [pair for value in data for pair in value["pairs"].values()]
                # Overall diagnostics include unsupported tasks, so exclusions remain visible.
                if task == "ALL":
                    diagnostics = {field: sum(value[field] for value in per_task.values()) for field in diagnostics}
                has_a = any(item[0] == task for item in indexed.get((model, contrast.reference), {})) if task != "ALL" else (model, contrast.reference) in indexed
                has_b = any(item[0] == task for item in indexed.get((model, contrast.comparison), {})) if task != "ALL" else (model, contrast.comparison) in indexed
                base = {
                    "model": model, "question_type": task, "aggregation": aggregation, "cohort": cohort,
                    "comparison_type": contrast.comparison_type, "reference": contrast.reference, "comparison": contrast.comparison,
                    "masking": contrast.masking, "corruption_scope": contrast.corruption_scope, "effect": contrast.effect,
                    "included_tasks": "|".join(included), "task_count": len(included),
                    "unsupported_tasks": "|".join(sorted(set(per_task) - set(supported))) if task == "ALL" else "",
                    "paired_rows": len(pairs), "report_count": len({before["report_id"] for before, _ in pairs}),
                    "status": _status(has_a, has_b, pairs), **diagnostics,
                }
                before, after = _paired_values(pairs, aggregation == "macro")
                digest = hashlib.sha256(f"{seed}|{model}|{contrast}|{task}|{aggregation}".encode()).digest()
                intervals = bootstrap_intervals(pairs, aggregation == "macro", samples, int.from_bytes(digest[:8], "big"))
                for side, name in ((0, "reference"), (1, "comparison")):
                    counts = Counter(pair[side]["judge_label"] for pair in pairs)
                    base.update({f"{name}_{label}": counts[label] for label in LABELS})
                for metric in METRICS:
                    defined = before[metric] is not None and after[metric] is not None
                    interval = intervals[metric] if defined else {
                        "ci_low_pp": None, "ci_high_pp": None, "ci_valid_resamples": 0, "ci_status": "undefined_metric"}
                    tables[f"{contrast.analysis}_effects"].append({
                        **base, "metric": metric, "reference_value": before[metric], "comparison_value": after[metric],
                        "metric_status": "ok" if defined else ("undefined_denominator" if pairs else "unavailable_comparison"),
                        "delta_pp": 100 * (after[metric] - before[metric]) if defined else None, **interval})
                if aggregation != "macro":
                    transitions = Counter((a["judge_label"], b["judge_label"]) for a, b in pairs)
                    for label_a in LABELS:
                        denominator = sum(transitions[(label_a, label_b)] for label_b in LABELS)
                        for label_b in LABELS:
                            count = transitions[(label_a, label_b)]
                            tables["label_transitions"].append({
                                "analysis": contrast.analysis, **base, "reference_label": label_a, "comparison_label": label_b,
                                "count": count, "reference_label_count": denominator,
                                "fraction_of_pairs": count / len(pairs) if pairs else None,
                                "conditional_rate": count / denominator if denominator else None})
    return tables, {"models": models, "cohort": cohort, "bootstrap_samples": samples, "seed": seed,
                    "confidence_level": 0.95, "bootstrap_unit": "report",
                    "rate_unit": "fraction", "difference_unit": "percentage_points",
                    "unmasked_control": control, "run_field": run_field,
                    "ambiguous_item_conditions": sum(len(values) > 1 for items in indexed.values() for values in items.values()),
                    "judge_models": sorted({str(row.get("judge_model") or "unknown") for row in rows}),
                    "notes": ["Blank-image and correct-answer dataset filtration files are never discovered or imported automatically.",
                              "Overall effects use only tasks with valid matched pairs; included_tasks records that set.",
                              "Macro rates require every included task's metric to be defined; counts remain pooled counts.",
                              "Confidence intervals resample paired reports, preserving tasks and within-report dependence.",
                              "Model-specific retained cohorts are not direct cross-model comparisons; use --shared-cohort.",
                              "Rates are reference agreement, not independently verified image answerability."]}


def write_results(output: Path, tables: dict[str, list[Row]], metadata: Row) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        path = output / f"{name}.csv"
        columns = list(dict.fromkeys(key for row in records for key in row))
        if not columns:
            columns = list(tables["masking_effects"][0]) if name == "perturbation_effects" else ["status"]
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)
    summary = {**metadata, "tables": {name: len(records) for name, records in tables.items()}}
    temporary = output / "analysis_summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "analysis_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Judged files or directories selecting *_llm.jsonl only")
    parser.add_argument("--output-dir", type=Path, help="Default: <first-input-stem>_analysis beside the first input")
    parser.add_argument("--bootstrap-samples", type=int, default=1000, help="Report bootstrap draws; 0 disables intervals")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--unmasked-control", default="no_mask", help="Condition name of an explicitly supplied clean control; never imported automatically")
    parser.add_argument("--shared-cohort", action="store_true", help="Use only common compatible items across supplied models")
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow missing source indices for preliminary previews")
    parser.add_argument("--run-field", default="run_id", help="Field distinguishing repeated runs (never use condition-specific perturbation_seed)")
    args = parser.parse_args()
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be nonnegative")
    try:
        files = discover(args.input)
        rows, quality = load_judgments(files, args.allow_incomplete)
        tables, metadata = build_tables(rows, samples=args.bootstrap_samples, seed=args.seed,
                                       control=args.unmasked_control, shared_cohort=args.shared_cohort, run_field=args.run_field)
        first = args.input[0].expanduser().resolve()
        output = args.output_dir.expanduser().resolve() if args.output_dir else (
            first / "experiment_analysis" if first.is_dir() else first.with_name(f"{first.stem}_analysis"))
        write_results(output, tables, {**metadata, **quality, "files": [str(path) for path in files], "input_rows": len(rows)})
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Analysis for {len(files)} file(s), {len(rows)} judgment rows: {output}")
    print("\n".join(f"  {name}.csv: {len(records)} rows" for name, records in tables.items()))


if __name__ == "__main__":
    main()
