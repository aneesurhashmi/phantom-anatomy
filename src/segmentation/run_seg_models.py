#!/usr/bin/env python3
"""Run one segmentation model over a directory tree of CT NIfTI files."""
from __future__ import annotations

import json
import argparse
import shutil
import sys
import tempfile
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import ENV_ROOT, IMAGE_ROOT, PROJECT_ROOT, SEGMENTATION_MODEL_ROOT

from src.models import CADSModel, SATModel, TotalSegmentatorModel

DEFAULT_INPUT_DIR = IMAGE_ROOT
SEG_ROOT = SEGMENTATION_MODEL_ROOT
ORGAN_CONFIG = PROJECT_ROOT / "assets" / "sat_ts_cads_masks_main_organ.json"


def case_name(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def sat_labels_for_organ_outputs(config_path: Path = ORGAN_CONFIG) -> list[str]:
    """Return the SAT labels needed by parent and first-level organ outputs.

    When a node has its own SAT mask, that umbrella mask is enough for that
    node. Descendants are traversed only when the node has no SAT mask.
    """
    config = json.loads(config_path.read_text())

    def node_labels(node: dict) -> set[str]:
        labels = {
            spec["name"]
            for specs in node.get("full_mask", {}).values()
            for spec in specs.get("SAT", [])
        }
        if labels:
            return labels
        return set().union(*(node_labels(child)
                             for child in node.get("sub_organs", {}).values()))

    selected: set[str] = set()
    for parent in config.values():
        selected.update(node_labels(parent))
        for child in parent.get("sub_organs", {}).values():
            selected.update(node_labels(child))
    return sorted(selected)


def output_case_dir(image: Path, input_root: Path, model_root: Path) -> Path:
    """Return the output directory for an image, preserving its full path."""
    relative = image.relative_to(input_root)
    return model_root / relative.parent / case_name(image)


def completion_marker(image: Path, input_root: Path, model_root: Path) -> Path:
    return output_case_dir(image, input_root, model_root) / ".segmentation_complete"


def segmentation_exists(image: Path, input_root: Path, model_root: Path) -> bool:
    """Return whether this runner recorded a complete segmentation for an image.

    The marker is written only after inference and output relocation succeed.
    This is important because each model/task can produce a different number
    of masks, so the presence of one NIfTI cannot establish completeness.
    """
    case_root = output_case_dir(image, input_root, model_root)
    return (completion_marker(image, input_root, model_root).is_file()
            and (any(case_root.rglob("*.nii"))
                 or any(case_root.rglob("*.nii.gz"))))


def mark_segmentation_complete(image: Path, input_root: Path, model_root: Path) -> None:
    case_root = output_case_dir(image, input_root, model_root)
    nifti_outputs = list(case_root.rglob("*.nii")) + list(case_root.rglob("*.nii.gz"))
    if not nifti_outputs:
        raise RuntimeError(f"No NIfTI segmentation outputs found under {case_root}")
    completion_marker(image, input_root, model_root).touch()


def build_model(name: str, args: argparse.Namespace):
    if name == "SAT":
        return SATModel(checkpoint=SEG_ROOT / "models/sat/Pro/SAT_Pro.pth",
                        text_encoder_checkpoint=SEG_ROOT / "models/sat/Pro/text_encoder.pth",
                        source_dir=SEG_ROOT / "source/sat",
                        python_executable=ENV_ROOT / "sat/bin/python")
    if name == "TS":
        return TotalSegmentatorModel(task=args.ts_task,
                                     python_executable=ENV_ROOT / "totalsegmentator/bin/python")
    return CADSModel(task=args.cads_task,
                     python_executable=ENV_ROOT / "cads/bin/python")


def normalize_sat_output(case_root: Path, stem: str) -> None:
    """Flatten SAT's native output layout and remove its image/record copies."""
    native_root = case_root / "runner"
    native_dirs = [path for path in native_root.glob("seg_*") if path.is_dir()]
    if len(native_dirs) > 1:
        raise RuntimeError(f"Expected one SAT mask directory under {native_root}, found {native_dirs}")
    for native in native_dirs:
        for source in native.glob("*.nii.gz"):
            destination = case_root / source.name
            if destination.exists():
                raise FileExistsError(destination)
            shutil.move(str(source), str(destination))
        native.rmdir()
    aggregates = list(native_root.glob("seg_*.nii.gz"))
    if len(aggregates) > 1:
        raise RuntimeError(f"Expected at most one SAT aggregate under {native_root}, found {aggregates}")
    for aggregate in aggregates:
        destination = case_root / f"{stem}_combined.nii.gz"
        if destination.exists():
            raise FileExistsError(destination)
        shutil.move(str(aggregate), str(destination))
    for image_copy in native_root.glob("img_*.nii.gz"):
        image_copy.unlink()
    for record_copy in case_root.glob("*.jsonl"):
        record_copy.unlink()
    if native_root.exists() and not any(native_root.iterdir()):
        native_root.rmdir()


def run_cads(model, images: list[Path], input_root: Path, model_root: Path,
             args: argparse.Namespace) -> None:
    stems = [case_name(image) for image in images]
    if len(stems) != len(set(stems)):
        raise ValueError("CADS batch mode requires unique filenames across the input tree")
    model_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=model_root.parent, prefix=".cads_") as temporary:
        inputs = Path(temporary) / "input"
        outputs = Path(temporary) / "output"
        inputs.mkdir()
        for image in images:
            (inputs / image.name).symlink_to(image)
        model.predict(inputs, outputs, output_format=args.cads_output_format, cpu=args.cpu)
        for image in images:
            source = outputs / case_name(image)
            target = output_case_dir(image, input_root, model_root)
            if not source.is_dir() or not any(source.rglob("*.nii*")):
                raise RuntimeError(f"CADS did not write segmentation outputs under {source}")
            shutil.copytree(source, target, dirs_exist_ok=True, copy_function=shutil.move)
            mark_segmentation_complete(image, input_root, model_root)


def run_one(name: str, model, image: Path, input_root: Path,
            model_root: Path, args: argparse.Namespace) -> None:
    relative = image.relative_to(input_root)
    stem = case_name(image)
    case_root = output_case_dir(image, input_root, model_root)
    print(f"[{name}] {relative} -> {case_root}", flush=True)
    if name == "CADS":
        run_cads(model, [image], input_root, model_root, args)
        return
    case_root.mkdir(parents=True, exist_ok=True)
    if name == "SAT":
        model.predict(image, labels=args.sat_labels, output_dir=case_root,
                      dataset="runner", modality="ct",
                      max_queries=args.sat_max_queries,
                      batchsize_3d=args.sat_batchsize,
                      num_workers=args.sat_num_workers,
                      pin_memory=args.sat_pin_memory)
        normalize_sat_output(case_root, stem)
    else:
        model.predict(image, case_root, fast=args.ts_fast)
    mark_segmentation_complete(image, input_root, model_root)


def run_batch(name: str, model, images: list[Path], input_root: Path,
              model_root: Path, args: argparse.Namespace) -> None:
    """Use one model process where the upstream implementation supports it."""
    if name == "SAT":
        samples = [{"image": image, "labels": args.sat_labels,
                    "dataset": str(image.relative_to(input_root).parent),
                    "modality": "ct"} for image in images]
        model.predict_batch(samples, model_root,
                            max_queries=args.sat_max_queries,
                            batchsize_3d=args.sat_batchsize,
                            num_workers=args.sat_num_workers,
                            pin_memory=args.sat_pin_memory)
        for batch_position, image in enumerate(images):
            relative = image.relative_to(input_root)
            case_root = output_case_dir(image, input_root, model_root)
            case_root.mkdir(parents=True, exist_ok=True)
            raw_root = model_root / relative.parent
            # SATModel.predict_batch copies every input as
            # sat_image_<batch position>.nii.gz before passing it upstream.
            # SAT uses that basename for its native output directory.
            sat_stem = f"sat_image_{batch_position}"
            native_root = raw_root / f"seg_{sat_stem}"
            aggregate = raw_root / f"seg_{sat_stem}.nii.gz"
            if native_root.is_dir():
                for source in native_root.glob("*.nii.gz"):
                    destination = case_root / source.name
                    if destination.exists():
                        raise FileExistsError(destination)
                    shutil.move(str(source), str(destination))
                native_root.rmdir()
            if aggregate.exists():
                destination = case_root / f"{case_name(image)}_combined.nii.gz"
                if destination.exists():
                    raise FileExistsError(destination)
                shutil.move(str(aggregate), str(destination))
            mark_segmentation_complete(image, input_root, model_root)
        for image_copy in model_root.rglob("img_*.nii.gz"):
            image_copy.unlink()
        for record_copy in model_root.rglob("*.jsonl"):
            record_copy.unlink()
        return
    if name == "CADS":
        run_cads(model, images, input_root, model_root, args)
        return
    print("[TS] batch mode uses one TotalSegmentator process per scan", flush=True)
    for image in images:
        run_one(name, model, image, input_root, model_root, args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["SAT", "TS", "CADS"], type=str.upper)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", action="store_true",
                        help="Use one SAT/CADS process for the selected scans.")
    parser.add_argument("--sample-path", action="append", default=None,
                        help="Process this input-relative NIfTI path; may be passed more than once.")
    parser.add_argument("--overwrite-existing", action="store_true",
                        help="Re-run selected scans even if a completion marker already exists.")
    parser.add_argument("--remaining", "--remaining-only", "--remaining-samples", action="store_true",
                        help="Run only incomplete samples.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--sat-labels", nargs="+", default=None,
                        help="SAT prompts; defaults to the labels needed by the organ config. Pass 'all' for every SAT label.")
    parser.add_argument("--sat-max-queries", type=int, default=256)
    parser.add_argument("--sat-batchsize", type=int, default=2,
                        help="SAT 3-D patch batch size; increase until just below GPU OOM.")
    parser.add_argument("--sat-num-workers", type=int, default=4,
                        help="CPU workers for SAT input loading and preprocessing.")
    parser.add_argument("--sat-pin-memory", action=argparse.BooleanOptionalAction, default=True,
                        help="Pin SAT input batches to speed host-to-GPU transfers.")
    parser.add_argument("--ts-task", default="total")
    parser.add_argument("--ts-fast", action="store_true")
    parser.add_argument("--cads-task", default="all")
    parser.add_argument("--cads-output-format", choices=["parts", "classes", "combined", "all"], default="classes")
    args = parser.parse_args()
    if args.sat_labels is not None and "all" in args.sat_labels and args.sat_labels != ["all"]:
        parser.error("--sat-labels accepts either 'all' or explicit labels")
    if args.sat_labels == ["all"]:
        args.sat_labels = "all"
    if args.sat_num_workers < 0:
        parser.error("--sat-num-workers must be zero or greater")
    return args


def input_images(input_root: Path) -> list[Path]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")
    images = sorted(set(input_root.rglob("*.nii")) | set(input_root.rglob("*.nii.gz")))
    if not images:
        raise FileNotFoundError(f"No .nii or .nii.gz files found under {input_root}")
    return images


def main() -> None:
    args = parse_args()
    if args.model == "SAT" and args.sat_labels is None:
        args.sat_labels = sat_labels_for_organ_outputs()
        print(f"Using {len(args.sat_labels)} SAT labels required by the organ config.", flush=True)
    input_root = args.input_dir.expanduser().absolute()
    output_root = args.output_dir.expanduser().absolute() / args.model
    images = input_images(input_root)
    total_images = len(images)

    if args.sample_path:
        available = {path.relative_to(input_root).as_posix(): path for path in images}
        selected: list[Path] = []
        missing: list[str] = []
        for requested in args.sample_path:
            relative = Path(requested)
            if relative.is_absolute():
                try:
                    relative = relative.relative_to(input_root)
                except ValueError:
                    missing.append(requested)
                    continue
            match = available.get(relative.as_posix())
            if match is None:
                missing.append(requested)
            elif match not in selected:
                selected.append(match)
        if missing:
            raise FileNotFoundError(
                f"Sample path(s) not found under {input_root}: {', '.join(missing)}"
            )
        images = selected
        total_images = len(images)
        print(f"Selected {total_images} sample(s) by path.", flush=True)

    if args.remaining and not args.overwrite_existing:
        before = len(images)
        images = [image for image in images
                  if not segmentation_exists(image, input_root, output_root)]
        print(f"Found {len(images)} remaining scan(s) out of {before}.", flush=True)

    remaining = (images if args.overwrite_existing else
                 [image for image in images
                  if not segmentation_exists(image, input_root, output_root)])
    skipped = len(images) - len(remaining)
    if skipped:
        print(f"Skipping {skipped} scan(s) with existing segmentations.", flush=True)
    if not remaining:
        print(f"Completed 0 scan(s). Results: {output_root}")
        return
    images = remaining
    if args.overwrite_existing:
        for image in images:
            completion_marker(image, input_root, output_root).unlink(missing_ok=True)
    model = build_model(args.model, args)
    if args.batch:
        run_batch(args.model, model, images, input_root, output_root, args)
    else:
        for image in images:
            run_one(args.model, model, image, input_root, output_root, args)
    print(f"Completed {len(images)} scan(s). Results: {output_root}")


if __name__ == "__main__":
    main()
