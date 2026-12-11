"""Run CT VQA with nested, connected masks on volumes or axial input slices."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from src.bench import run_masked_vqa as base
from src.bench.masked_vqa_models import default_input_slices
from src.bench.jsonl import write_rows


EXPERIMENT = "random_masking"
PERCENTAGES = (20, 50, 80)
MASK_METHOD = "irregular_connected_v3"


def mask_seed(image_path, image_root, seed):
    image_id = base._relative_path(image_path, image_root)
    return base._stable_experiment_seed(seed, image_id, f"{EXPERIMENT}:{MASK_METHOD}")


def load_volume(image_path):
    image = nib.load(str(image_path), mmap=False)
    volume = np.asarray(image.dataobj, dtype=np.float32)
    if volume.ndim != 3 or not volume.size:
        raise ValueError(f"Expected a nonempty 3D CT volume, got {volume.shape}")
    return image, volume if volume.flags.writeable else volume.copy()


def smooth_axis_scores(shape, rng):
    """Build a smooth asymmetric distance that increases away from one center."""
    scores = []
    for length in shape:
        indices = np.arange(length, dtype=np.int64)
        coordinates = 2 * (indices + 0.5) / length - 1
        distance = coordinates - rng.uniform(-0.4, 0.4)
        warped = distance * (1 + rng.uniform(-0.22, 0.22) * distance)
        cost = (rng.uniform(0.8, 1.25) * np.abs(warped)) ** rng.uniform(2.0, 3.4)
        # Keep distance strictly increasing on each side after quantization.
        order = np.argsort(cost, kind="stable")
        quantized = np.empty(length, dtype=np.int64)
        quantized[order] = np.rint(cost[order] * (1 << 20)).astype(np.int64) + indices
        scores.append(quantized - quantized.min())
    return scores


def side_scales(length, rng):
    """Vary the width of each side independently along the axial plane."""
    positions = (np.arange(length) + 0.5) / length
    frequencies = rng.uniform([0.9, 1.8], [1.7, 3.4], size=(2, 2))
    phases = rng.uniform(0, 2 * np.pi, size=(2, 2))
    waves = np.sin(2 * np.pi * frequencies[..., None] * positions + phases[..., None])
    width = 0.64 * waves[:, 0] + 0.34 * waves[:, 1]
    return np.rint(512 * np.exp(-2 * width)).astype(np.int64)


def score_cutoff(count_at_most, target, low, high):
    """Find the smallest threshold that covers at least the target count."""
    while low < high:
        cutoff = (low + high) // 2
        if count_at_most(cutoff) < target:
            low = cutoff + 1
        else:
            high = cutoff
    return low


def grow_mask(array, percentages, fill, seed):
    """Fill nested irregular regions that share a connected center in every slice."""
    rng = np.random.Generator(np.random.PCG64(seed))
    if rng.integers(2):
        array = array.swapaxes(0, 1)
    x_scores, y_scores, *z_scores = smooth_axis_scores(array.shape, rng)
    planes = array if array.ndim == 3 else array[..., None]
    depth_scores = z_scores[0] * 512 if z_scores else np.zeros(1, dtype=np.int64)
    y_scores *= 512
    center = int(x_scores.argmin())
    left, right = side_scales(array.shape[1], rng)
    sides = ((x_scores[:center + 1][::-1], left), (x_scores[center + 1:], right))
    offsets = y_scores[:, None] + depth_scores
    plane_scores = y_scores + x_scores[:, None] * np.where(
        np.arange(array.shape[0])[:, None] <= center, left, right,
    )
    maximum = int(plane_scores.max() + depth_scores.max())

    def count_at_most(cutoff):
        # Each row is monotonic on either side of its center. Count the mask
        # without allocating a volume-sized score or mask array.
        row_limits = cutoff - offsets
        return sum(np.searchsorted(scores, row_limits // scales[:, None], side="right").sum()
                   for scores, scales in sides)

    cutoff = 0
    filled = 0
    for percent in sorted(percentages):
        target = (array.size * percent + 50) // 100
        if target == array.size:
            array.fill(fill)
        elif target > filled:
            cutoff = score_cutoff(count_at_most, target, cutoff, maximum)
            ties_needed = target - count_at_most(cutoff - 1)
            for index, depth_score in enumerate(depth_scores):
                limit = cutoff - depth_score
                mask = plane_scores < limit
                if ties_needed:
                    tied = np.flatnonzero(plane_scores == limit)[:ties_needed]
                    mask.flat[tied] = True
                    ties_needed -= tied.size
                # Every pixel can reach the shared center line by lowering
                # its score, including pixels added at a tied boundary.
                np.copyto(planes[:, :, index], fill, where=mask)
        filled = target
        yield percent, filled


def prepare_tasks(args, signature):
    by_image = defaultdict(lambda: defaultdict(list))
    identities = set()
    with args.input.open(encoding="utf-8") as source:
        for report_index, line in enumerate(line for line in source if line.strip()):
            if args.limit is not None and report_index >= args.limit:
                break
            report = json.loads(line)
            qas = [qa for qa in report["vqa_pairs"]
                   if not qa["question_type"].startswith("anatomy_identification")]
            if not qas:
                continue
            image_path = base.resolve_image_path(report, args.image_root)
            seed = mask_seed(image_path, args.image_root, args.seed)
            facts = {str(fact["fact_id"]): fact for fact in report.get("facts", [])}
            for qa in qas:
                anatomies = tuple(base.anatomies_for_qa(qa, facts))
                for percent in PERCENTAGES:
                    row = base._result_row(
                        image_path=image_path, mask_paths=[],
                        image_root=args.image_root, mask_root=base.DEFAULT_MASK_ROOT,
                        anatomy=anatomies, perturbation=f"{EXPERIMENT}_{percent}pct",
                        question=qa["question"], question_type=qa["question_type"],
                        subtype=qa.get("subtype"), fact_ids=qa.get("fact_ids") or [],
                        answer=qa["answer"], prediction=None, error=None,
                        qa_id=qa.get("qa_id"), report_id=report["report_id"],
                        model_name=args.model, slice_indices=None, perturbation_seed=seed,
                    )
                    row.update(mask_percent=percent, mask_method=MASK_METHOD,
                               inference_signature=signature)
                    key = base._resume_key(row)
                    if key in identities:
                        raise ValueError(f"Duplicate QA identity in the input: {key}")
                    identities.add(key)
                    by_image[image_path][percent].append(row)
    return by_image


def read_completed(output):
    completed = {}
    with output.open("rb") as source:
        for line in source:
            if not line.endswith(b"\n"):
                # An interrupted append can leave a partial final row.
                break
            if line.strip():
                row = json.loads(line)
                if base._is_successful_result(row):
                    completed[base._resume_key(row)] = row
    return completed


def predict_volume(model, image_path, variants):
    """Read one scan and reuse one float32 buffer as the mask grows."""
    try:
        image, volume = load_volume(image_path)
        fill = float(volume.min())
        model_volume = volume.transpose(2, 1, 0)
        first = variants[min(variants)][0]
        slice_indices = default_input_slices(first["model"], model_volume.shape[0])
        if slice_indices is None and first["model"] in base.SLICE_INDEX_MODELS:
            raise ValueError(f"Missing input slice selection for {first['model']}")
        if slice_indices is None:
            target = volume
            mask_fill = fill
            mask_domain = "volume_voxels"
        else:
            target = np.zeros(model_volume.shape[1:], dtype=bool)
            mask_fill = True
            mask_domain = "input_slice_pixels"
            selected_slices = set(slice_indices)
            # VILA's segmentation expert sees the whole CT before it produces
            # the chosen slice. Hide the same pixels throughout its input.
            slices_to_mask = slice_indices
            if first["model"] == "vila_m3":
                slices_to_mask = range(model_volume.shape[0])
        levels = grow_mask(target, variants, mask_fill, first["perturbation_seed"])
    except Exception as exc:
        for rows in variants.values():
            for row in rows:
                row["error"] = f"{type(exc).__name__}: {exc}"
                yield row
        return

    for percent, masked_elements in levels:
        if slice_indices is not None:
            for index in slices_to_mask:
                np.copyto(model_volume[index], fill, where=target)
        for row in variants[percent]:
            row.update(mask_domain=mask_domain,
                       masked_input_fraction=masked_elements / target.size)
            try:
                prediction, used_slices = base._response(
                    model, model_volume, row["question"], affine=image.affine,
                    header=image.header.copy(), slice_indices=slice_indices,
                )
                if slice_indices is not None:
                    if not used_slices or not selected_slices.issuperset(used_slices):
                        raise ValueError(f"Model used unexpected input slices: {used_slices}")
                    row["slice_indices"] = used_slices
                row["prediction"] = prediction
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            yield row


def run(args):
    settings = (EXPERIMENT, MASK_METHOD, str(args.image_root.resolve()), args.model,
                args.model_path, args.model_dir, args.device)
    signature = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    tasks = prepare_tasks(args, signature)
    if not tasks:
        raise ValueError("No eligible questions found in the input")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_name(args.output.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A job is already writing to {args.output}") from None
        completed = (read_completed(args.output)
                     if args.output.exists() and not args.overwrite else {})
        reused = []
        pending = {}
        match_fields = ("inference_signature", "image_path", "answer", "question_type",
                        "subtype", "fact_ids")
        for image_path, variants in tasks.items():
            for percent, rows in variants.items():
                for row in rows:
                    cached = completed.get(base._resume_key(row))
                    if cached and all(cached.get(field) == row[field] for field in match_fields):
                        reused.append(cached)
                    else:
                        pending.setdefault(image_path, {}).setdefault(percent, []).append(row)
        print(f"Reusing {len(reused)} predictions. Scans pending: {len(pending)}.", flush=True)
        if not pending:
            write_rows(args.output, reused)
            return 0

        model = base.create_model(args.model, model_path=args.model_path,
                                  model_dir=args.model_dir, device=args.device)
        write_rows(args.output, reused)
        written = failed = 0
        with args.output.open("a", encoding="utf-8", buffering=1) as destination:
            for index, (image_path, variants) in enumerate(pending.items(), 1):
                for row in predict_volume(model, image_path, variants):
                    destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                    failed += bool(row["error"])
                print(f"Scans {index}/{len(pending)}. New rows: {written}, errors: {failed}.",
                      flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, choices=sorted(base.MODEL_BUILDERS))
    parser.add_argument("--image-root", type=Path, default=base.DEFAULT_IMAGE_ROOT)
    parser.add_argument("--model-path")
    parser.add_argument("--model-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Maximum number of input reports")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.input = args.input.expanduser()
    args.output = args.output.expanduser().resolve()
    args.image_root = args.image_root.expanduser()
    if args.output == args.input.resolve():
        parser.error("Input and output must differ")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    failures = run(args)
    if failures:
        parser.exit(1, f"{failures} predictions failed. Details are in {args.output}\n")


if __name__ == "__main__":
    main()
