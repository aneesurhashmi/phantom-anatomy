"""Mask the opposite whole organ for eligible unilateral QAs.

Run:
    python -m src.bench.run_contralateral_vqa \
        --input qa_facts.jsonl --model m3d
"""

import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from src.bench import run_masked_vqa as base
from src.bench.cohort_paths import derived_cohort_path
from src.bench.jsonl import write_rows
from src.bench.mask_availability import MaskAvailability


EXPERIMENT = "contralateral_masking"

# Whole-organ masks, even where stored under a grouped parent directory.
MASKS = {
    "lung": {
        "left": "Left lung/full_mask.nii.gz",
        "right": "Right lung/full_mask.nii.gz",
    },
    "kidney": {
        "left": "Kidneys/left_kidney.nii.gz",
        "right": "Kidneys/right_kidney.nii.gz",
    },
    "adrenal gland": {
        "left": "Adrenal glands/left_adrenal_gland.nii.gz",
        "right": "Adrenal glands/right_adrenal_gland.nii.gz",
    },
}

GROUPS = {
    "lungs": "lung",
    "left lung": "lung",
    "right lung": "lung",
    "kidneys": "kidney",
    "left kidney": "kidney",
    "right kidney": "kidney",
    "adrenal glands": "adrenal gland",
    "left adrenal gland": "adrenal gland",
    "right adrenal gland": "adrenal gland",
}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def eligible_target(qa, facts):
    """Return one organ family and side, or None when scope is ambiguous."""
    if qa.get("subtype") in {"side_comparison", "involvement_pattern"}:
        return None

    text = normalize(
        f"{qa.get('question', '')} {qa.get('answer', '')}"
    )
    if re.search(r"\b(bilateral|bilaterally|both|either|each)\b", text):
        return None

    # Use the QA's anatomy plus its linked facts, never unrelated report facts.
    names = []
    for field in ("anatomical_object", "anatomy"):
        value = qa.get(field)
        if value:
            names.extend(value if isinstance(value, list) else [value])

    for fact_id in qa.get("fact_ids", []):
        fact = facts.get(str(fact_id))
        if fact:
            fact = fact.get("candidate", fact)
            name = fact.get("anatomical_object") or fact.get("anatomy")
            if name:
                names.append(name)

    names = {normalize(name) for name in names}
    if not names or any(name not in GROUPS for name in names):
        return None

    groups = {GROUPS[name] for name in names}
    if len(groups) != 1:
        return None

    anatomy_sides = {
        name.split()[0]
        for name in names
        if name.startswith(("left ", "right "))
    }
    text_sides = set(re.findall(r"\b(left|right)\b", text))

    # Reject competing sides rather than choosing one arbitrarily.
    if len(anatomy_sides) > 1 or len(text_sides) > 1:
        return None
    if anatomy_sides and text_sides and anatomy_sides != text_sides:
        return None

    sides = text_sides or anatomy_sides
    if len(sides) != 1:
        return None

    return next(iter(groups)), next(iter(sides))


def filtered_reports(path, limit, mask_root=base.DEFAULT_MASK_ROOT,
                     image_root=base.DEFAULT_IMAGE_ROOT):
    """Select unilateral QAs with nonempty masks for both organs."""
    availability = MaskAvailability(mask_root, image_root)
    selected = []
    total = kept = missing_masks = 0
    with path.open() as stream:
        for index, line in enumerate(line for line in stream if line.strip()):
            if limit is not None and index >= limit:
                break
            report = json.loads(line)
            facts = {
                str(fact["fact_id"]): fact
                for fact in report.get("facts", [])
            }
            qas = []
            for qa in report.get("vqa_pairs", []):
                total += 1
                target = eligible_target(qa, facts)
                if target is not None:
                    group, _ = target
                    case_dir = availability.case_dir(report["report_id"])
                    if not all(availability.available(case_dir / relative)
                               for relative in MASKS[group].values()):
                        missing_masks += 1
                        continue
                    qas.append((qa, target))
                    kept += 1
            if qas:
                selected.append((report, qas))
    print(f"Eligible QAs: {kept}/{total}; reports: {len(selected)}; "
          f"excluded {missing_masks} with missing or empty masks", flush=True)
    return selected


def validate_mask_overlap(target_mask, opposite_mask):
    """Allow shared voxels up to 5% of either organ (the smaller mask)."""
    smaller = min(np.count_nonzero(target_mask), np.count_nonzero(opposite_mask))
    if not smaller:
        raise ValueError("Target or opposite whole-organ mask is empty")
    shared = np.count_nonzero(target_mask & opposite_mask)
    fraction = shared / smaller
    if shared > 0.05 * smaller:
        raise ValueError(
            f"Target and opposite masks overlap by {fraction:.2%} of the smaller mask; "
            "maximum allowed is 5%"
        )
    return float(fraction)


def result_key(row):
    return (
        *base._resume_key(row),
        row.get("mask_path"),
        row.get("answer"),
        row.get("inference_signature"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort-output", type=Path, help="Eligible QA cohort (default: beside parent cohort)")
    parser.add_argument("--cohort-only", action="store_true", help="Save the eligible cohort without inference")
    parser.add_argument("--skip-cohort-write", action="store_true",
                        help="Use eligible QAs for inference without rewriting the cohort file")
    parser.add_argument("--output-dir", type=Path, default=base.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image-root", type=Path, default=base.DEFAULT_IMAGE_ROOT)
    parser.add_argument("--mask-root", type=Path, default=base.DEFAULT_MASK_ROOT)
    parser.add_argument("--model", choices=tuple(base.MODEL_BUILDERS), required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--model-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.cohort_only and args.skip_cohort_write:
        parser.error("--cohort-only and --skip-cohort-write cannot be used together")

    args.input = args.input.expanduser()
    args.image_root = args.image_root.expanduser()
    args.mask_root = args.mask_root.expanduser()
    output = args.output or (
        args.output_dir / args.model
        / f"{args.input.stem}_{args.model}_predictions.jsonl"
    )
    output = output.expanduser()
    if not output.stem.endswith(f"_{EXPERIMENT}"):
        output = output.with_name(f"{output.stem}_{EXPERIMENT}{output.suffix}")
    if output.resolve() == args.input.resolve():
        parser.error("Input and output must differ")

    reports = filtered_reports(args.input, args.limit, args.mask_root, args.image_root)
    cohort_output = (args.cohort_output.expanduser() if args.cohort_output else
                     derived_cohort_path(args.input, "contralateral", args.limit))
    if not args.skip_cohort_write and cohort_output.resolve() in {
        args.input.resolve(), output.resolve()
    }:
        parser.error("Cohort output must differ from input and prediction output")
    if not args.skip_cohort_write:
        write_rows(cohort_output, [dict(report, vqa_pairs=[qa for qa, _ in qas])
                                   for report, qas in reports])
        print(f"Contralateral cohort: {cohort_output}", flush=True)
    else:
        print(f"Using eligible QAs from: {args.input}", flush=True)
    if args.cohort_only:
        return
    signature = base._inference_signature(
        args.model, args.image_root, args.mask_root,
        args.model_path, args.model_dir,
    )

    completed = {}
    if output.exists() and not args.overwrite:
        with output.open() as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if base._is_successful_result(row):
                        completed[result_key(row)] = row

    # Prepare identities before replacing the output, preserving cached results.
    tasks = []
    for report, qas in reports:
        image_path = base.resolve_image_path(report, args.image_root)
        case = base._report_id_paths(
            str(report["report_id"]), args.image_root
        )[1]
        case_dir = base.resolve_mask_paths(
            case, "_placeholder", args.mask_root
        )[0].parent.parent

        for qa, (group, side) in qas:
            opposite = "right" if side == "left" else "left"
            target_path = case_dir / MASKS[group][side]
            mask_path = case_dir / MASKS[group][opposite]

            row = base._result_row(
                image_path=image_path,
                mask_paths=[mask_path],
                image_root=args.image_root,
                mask_root=args.mask_root,
                anatomy=f"{side.capitalize()} {group}",
                perturbation=EXPERIMENT,
                question=str(qa.get("question", "")),
                question_type=str(qa.get("question_type", "")),
                subtype=qa.get("subtype"),
                fact_ids=qa.get("fact_ids") or [],
                answer=str(qa.get("answer", "")),
                prediction=None,
                error=None,
                qa_id=qa.get("qa_id"),
                report_id=report["report_id"],
                model_name=args.model,
                slice_indices=None,
                perturbation_seed=base._stable_experiment_seed(
                    args.seed, report["report_id"], EXPERIMENT
                ),
            )
            row["masked_anatomy"] = f"{opposite.capitalize()} {group}"
            row["inference_signature"] = signature
            tasks.append((row, image_path, target_path, mask_path))

    keys = [result_key(row) for row, *_ in tasks]
    if len(keys) != len(set(keys)):
        raise ValueError("Input contains duplicate QA identities")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Output file: {output}", flush=True)
    model = None
    current_path = None
    volume = image = None

    with output.open("w") as destination:
        # Persist all reusable results first, including on interrupted reruns.
        for row, *_ in tasks:
            cached = completed.get(result_key(row))
            if cached is not None:
                destination.write(json.dumps(cached, ensure_ascii=False) + "\n")
        destination.flush()

        for row, image_path, target_path, mask_path in tasks:
            if result_key(row) in completed:
                continue
            try:
                if current_path != image_path:
                    image = nib.load(str(image_path))
                    volume = np.asarray(image.dataobj, dtype=np.float32)
                    current_path = image_path

                for path in (target_path, mask_path):
                    mask_image = nib.load(str(path))
                    if not np.allclose(
                        mask_image.affine, image.affine, rtol=0, atol=1e-4
                    ):
                        raise ValueError(f"Mask affine mismatch: {path}")

                target_mask = base.load_anatomy_mask([target_path], volume.shape)
                opposite_mask = base.load_anatomy_mask([mask_path], volume.shape)
                row["mask_overlap_fraction"] = validate_mask_overlap(target_mask, opposite_mask)
                # Preserve the opposite-organ mask, including permitted boundary overlaps.

                masked = base.perturb_volume(
                    volume, opposite_mask, "anatomy_masking",
                    seed=row["perturbation_seed"],
                )
                if model is None:
                    model = base.create_model(
                        args.model,
                        model_path=args.model_path,
                        model_dir=args.model_dir,
                        device=args.device,
                    )

                # Keep slice selection anchored to the QA's target organ.
                slices = np.flatnonzero(target_mask.any(axis=(0, 1))).tolist()
                prediction, used_slices = base._response(
                    model,
                    np.transpose(masked, (2, 1, 0)),
                    row["question"],
                    affine=image.affine,
                    header=image.header.copy(),
                    slice_indices=slices,
                )
                row["prediction"] = prediction
                if args.model in base.SLICE_INDEX_MODELS:
                    row["slice_indices"] = used_slices or slices
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"

            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
            destination.flush()


if __name__ == "__main__":
    main()
