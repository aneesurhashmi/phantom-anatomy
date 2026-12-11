"""Sample a shared masked CT cohort and rerun it with the skill prefix."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)

import nibabel as nib
import numpy as np

from src.bench import run_masked_vqa as base
from src.bench.cohort_paths import DEFAULT_BENCHMARK_ROOT
from src.bench.jsonl import write_rows
from src.bench.qa_anatomy import anatomy_names
from src.vqa.rule_based.qa_file import THORACIC_ANATOMIES as _THORACIC_ANATOMIES


BASELINE_FILENAME = "shared_cohort_intersection_all_experiments.jsonl"
PROMPT_PATH = REPO_ROOT / "prompts/benchmarking/skill_prompt.txt"
CONDITIONS = ("anatomy_masking", "background_masking")
# Each pair gives the quotas in causal and background order.
QUOTAS = {
    "anatomy_identification-missing": (100, 0),
    "anatomy_identification-present": (0, 100),
    "anatomy_status": (100, 100),
    "findings_grounding": (100, 100),
    "laterality": (100, 100),
    "sub_anatomy_localization": (100, 100),
}
ROW_COUNT = sum(map(sum, QUOTAS.values()))
QA_COUNT = sum(map(max, QUOTAS.values()))
THORACIC_ANATOMIES = frozenset(_THORACIC_ANATOMIES)


def read_rows(path, *, allow_torn_tail=False):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if allow_torn_tail and not line.endswith("\n"):
                    return
                raise


def read_cohort(path, model):
    """Read flat cohort rows or QA metadata from the original packed manifest."""
    required = {"report_id", "question_type", "question", "answer",
                "image_path", "mask_path", "perturbation"}
    packed = False
    for index, record in enumerate(read_rows(path), 1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: cohort record {index} must be an object")
        if index == 1 and {"models", "baseline_sources"} <= record.keys():
            packed = True
            if model not in record["models"]:
                raise ValueError(f"{path}: packed manifest has no baseline entries for {model}")
            continue
        row = record.get(model) if packed else record
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError(f"{path}: invalid cohort record {index} for {model}")
        yield row


def qa_key(row):
    """Match the QA and its source image and masks across models."""
    return (
        row["report_id"], row.get("qa_id") or row["question"],
        row["question_type"], row["question"], row["answer"],
        anatomy_names(row), row["image_path"], row["mask_path"],
    )


def baseline_path(root, model):
    return root / "experiments" / model / "qa_facts" / BASELINE_FILENAME


def matching_baselines(path, model, *, wanted=None):
    seen = set()
    for row in read_rows(path):
        condition = row.get("perturbation")
        question_type = row.get("question_type")
        if (row.get("model") != model or condition not in CONDITIONS
                or question_type not in QUOTAS or not base._is_successful_result(row)
                or not str(row["prediction"]).strip()
                or not row.get("image_path") or not row.get("mask_path")
                or (model in base.SLICE_INDEX_MODELS and not row.get("slice_indices"))):
            continue
        if not QUOTAS[question_type][CONDITIONS.index(condition)]:
            continue
        key = (condition, qa_key(row))
        if wanted is not None and key not in wanted:
            continue
        if key in seen:
            raise ValueError(f"{path}: duplicate baseline row for {key}")
        seen.add(key)
        yield key, row


def sample_keys(common, seed):
    rng = random.Random(seed)
    selected = []
    for question_type, quotas in QUOTAS.items():
        required = [condition for condition, count in zip(CONDITIONS, quotas) if count]
        pools = [
            {key for variant, key in common if variant == condition and key[2] == question_type}
            for condition in required
        ]
        # Sample the shared types once and use the same QAs under both masks.
        groups = defaultdict(list)
        for key in sorted(set.intersection(*pools), key=str):
            anatomies = key[5]
            if anatomies and THORACIC_ANATOMIES.issuperset(anatomies):
                groups[anatomies].append(key)
        count = max(quotas)
        available = sum(map(len, groups.values()))
        if available < count:
            raise ValueError(
                f"{question_type}: need {count} common thoracic QAs with the required "
                f"baselines, found {available}"
            )
        anatomy_pools = list(groups.values())
        rng.shuffle(anatomy_pools)
        for group in anatomy_pools:
            rng.shuffle(group)
        sampled = []
        # Keep eligible anatomy groups as even as their availability allows.
        while len(sampled) < count:
            for group in anatomy_pools:
                if group:
                    sampled.append(group.pop())
                    if len(sampled) == count:
                        break
        selected.extend((condition, key) for condition in required for key in sampled)
    return selected


def prepare(args):
    models = list(dict.fromkeys(args.models))
    sources = {model: baseline_path(args.benchmark_root, model) for model in models}
    if args.output.resolve() in {PROMPT_PATH.resolve(), *(path.resolve() for path in sources.values())}:
        raise ValueError("--output must differ from the prompt and baseline files")
    cohort_fields = (
        "report_id", "qa_id", "question_type", "subtype", "question", "answer",
        "fact_ids", "image_path", "mask_path", "perturbation",
    )
    first, *others = models
    reference = {
        key: {**{field: row.get(field) for field in cohort_fields},
              "anatomies": list(anatomy_names(row))}
        for key, row in matching_baselines(sources[first], first)
    }
    common = set(reference)
    for model in others:
        eligible = {key for key, _ in matching_baselines(sources[model], model, wanted=common)}
        common.intersection_update(eligible)
    selected = sample_keys(common, args.seed)
    manifest = [reference[key] for key in selected]
    if args.output.is_file() and list(read_rows(args.output)) != manifest:
        raise ValueError(f"Manifest already exists with different inputs: {args.output}")
    if not args.output.is_file():
        write_rows(args.output, manifest)
    counts = Counter(condition for condition, _ in selected)
    print(f"{args.output}: {QA_COUNT} distinct QAs, {len(selected)} inference rows ({dict(counts)})")
    for question_type in QUOTAS:
        anatomy_counts = Counter(
            " + ".join(key[5]) for key in {key for _, key in selected if key[2] == question_type}
        )
        print(f"  {question_type}: {dict(sorted(anatomy_counts.items()))}")


def treatment_row(row, instruction, signature):
    result = {key: value for key, value in row.items() if not key.startswith("reused_")}
    result.update(
        perturbation=f"{row['perturbation']}_skill",
        inference_signature=signature,
        prompt_prefix=instruction,
        prediction=None,
        error=None,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return result


def resume(path, saved_rows, baselines, treatments):
    completed = {}
    baseline_by_key = {base._resume_key(row): row for row in baselines}
    for row in saved_rows:
        key = base._resume_key(row)
        if row == baseline_by_key.get(key):
            continue
        planned = treatments.get(key)
        if (planned is None or qa_key(row) != qa_key(planned)
                or row.get("slice_indices") != planned.get("slice_indices")
                or row.get("inference_signature") != planned["inference_signature"]
                or row.get("prompt_prefix") != planned["prompt_prefix"]):
            raise ValueError(f"Existing output contains a different experiment: {path}")
        if base._is_successful_result(row):
            completed[key] = row
    return completed


def predict_pending(args, pending):
    """Use the original benchmark masking and model adapters on the saved inputs."""
    model = None
    current_image = current_mask = None
    failed = 0
    with args.output.open("a", encoding="utf-8") as output:
        for baseline, row in pending:
            restart_error = None
            try:
                image_path = args.image_root / baseline["image_path"]
                if image_path != current_image:
                    image = nib.load(str(image_path))
                    volume = np.asarray(image.dataobj, dtype=np.float32)
                    current_image, current_mask = image_path, None
                if baseline["mask_path"] != current_mask:
                    paths = [args.mask_root / path for path in baseline["mask_path"].split(";")]
                    mask = base.load_anatomy_mask(paths, volume.shape)
                    current_mask = baseline["mask_path"]
                masked = base.perturb_volume(
                    volume, mask, baseline["perturbation"], seed=baseline.get("perturbation_seed") or 0,
                )
                if model is None:
                    model = base.create_model(
                        args.model, model_path=args.model_path, model_dir=args.model_dir,
                        device=args.device,
                    )
                expected_slices = baseline.get("slice_indices")
                prediction, used_slices = base._response(
                    model, masked.transpose(2, 1, 0).copy(), row["question"],
                    affine=image.affine, header=image.header.copy(), slice_indices=expected_slices,
                    prompt_prefix=row["prompt_prefix"],
                )
                if expected_slices is not None and used_slices != expected_slices:
                    raise ValueError(f"Baseline slices {expected_slices} changed to {used_slices}")
                row["prediction"] = prediction
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                failed += 1
                if base._cuda_requires_restart(exc, args.model):
                    restart_error = exc
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if restart_error is not None:
                raise restart_error
    return failed


def run(args):
    source = baseline_path(args.benchmark_root, args.model)
    if args.output.resolve() in {args.input.resolve(), args.prompt.resolve(), source.resolve()}:
        raise ValueError("--output must differ from the cohort, prompt, and baseline files")
    instruction = args.prompt.read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError(f"Empty skill prompt: {args.prompt}")
    cohort = list(read_cohort(args.input, args.model))
    expected = {
        (question_type, condition): count
        for question_type, quotas in QUOTAS.items()
        for condition, count in zip(CONDITIONS, quotas)
        if count
    }
    counts = Counter((row["question_type"], row["perturbation"]) for row in cohort)
    keys = {(row["perturbation"], qa_key(row)) for row in cohort}
    qa_keys = {key for _, key in keys}
    if counts != expected or len(keys) != ROW_COUNT or len(qa_keys) != QA_COUNT:
        raise ValueError(f"Expected {QA_COUNT} distinct QAs and {ROW_COUNT} mask rows in {args.input}")
    settings = base._inference_signature(
        args.model, args.image_root, args.mask_root, args.model_path, args.model_dir,
    )
    signature = hashlib.sha256(
        json.dumps([settings, args.device, "first-text-prefix", instruction]).encode("utf-8")
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(args.output.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another job is already writing {args.output}") from exc
        saved_rows = []
        if not args.overwrite and args.output.is_file():
            saved_rows = list(read_rows(args.output, allow_torn_tail=True))
        saved_baselines = {
            (row["perturbation"], qa_key(row)): row
            for row in saved_rows
            if row.get("model") == args.model and row.get("perturbation") in CONDITIONS
            and base._is_successful_result(row)
        }
        wanted = keys - saved_baselines.keys()
        if wanted:
            saved_baselines.update(matching_baselines(source, args.model, wanted=wanted))
        missing = keys - saved_baselines.keys()
        if missing:
            raise ValueError(f"{source}: missing {len(missing)} matching baseline rows for {args.input}")
        baselines = sorted(
            (saved_baselines[key] for key in keys),
            key=lambda row: (row["image_path"], row["mask_path"], row["perturbation"], row["question"]),
        )
        pairs = [(row, treatment_row(row, instruction, signature)) for row in baselines]
        treatments = {base._resume_key(row): row for _, row in pairs}
        completed = resume(args.output, saved_rows, baselines, treatments)
        pending = [(row, skill) for row, skill in pairs if base._resume_key(skill) not in completed]
        # Snapshot all normal responses before doing any model inference.
        write_rows(args.output, [*baselines, *completed.values()])
        print(
            f"{args.output}: loaded {len(wanted)} baselines, reused {len(baselines) - len(wanted)}, "
            f"resumed {len(completed)} skill responses, running {len(pending)} skill inputs",
            flush=True,
        )
        failed = predict_pending(args, pending)
        if failed:
            raise SystemExit(f"{failed} skill inputs failed. Rerun to retry before judging.")
        print(f"Saved {ROW_COUNT} baseline/skill pairs to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subcommands.add_parser("prepare", help="Export the questions and mask assignments for one shared cohort")
    prepare_parser.add_argument("--models", nargs="+", required=True, choices=tuple(base.MODEL_BUILDERS))
    prepare_parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=42)

    run_parser = subcommands.add_parser("run", help="Run the skill prompt for one model")
    run_parser.add_argument("--model", required=True, choices=tuple(base.MODEL_BUILDERS))
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    run_parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    run_parser.add_argument("--image-root", type=Path, default=base.DEFAULT_IMAGE_ROOT)
    run_parser.add_argument("--mask-root", type=Path, default=base.DEFAULT_MASK_ROOT)
    run_parser.add_argument("--model-path")
    run_parser.add_argument("--model-dir")
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
