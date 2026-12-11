#!/usr/bin/env python3
"""Create parent-anatomy and first-level sub-anatomy masks from SAT, TotalSegmentator (TS), and CADS.

Each output is a binary NIfTI mask. Masks are combined by voxel-wise union
across the labels and models listed in ``sat_ts_cads_masks_main_organ.json``.
For a parent or first-level sub-anatomy, labels anywhere in that node's subtree
are included, so grouped structures (for example, heart atria) are complete.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models import load_sat_ct_labels
from src.project_paths import PROJECT_ROOT, SEGMENTATION_ROOT
from src.segmentation.run_seg_models import input_images, output_case_dir


OUTPUT_ROOT = SEGMENTATION_ROOT / "final_masks"
ORGAN_CONFIG = PROJECT_ROOT / "assets/sat_ts_cads_masks_main_organ.json"
LABEL_MAPS = PROJECT_ROOT / "assets/segmentation_combined_label_maps.json"
MODELS = ("SAT", "TS", "CADS")
NIFTI_SUFFIXES = (".nii.gz", ".nii")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmentation-root", type=Path, default=SEGMENTATION_ROOT,
                        help="Directory containing SAT/, TS/, and CADS/ outputs")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT,
                        help="Destination for the combined parent and sub-anatomy masks")
    parser.add_argument("--organ-config", type=Path, default=ORGAN_CONFIG,
                        help="JSON describing parent organs and source labels")
    parser.add_argument("--label-maps", type=Path, default=LABEL_MAPS,
                        help="Combined model label maps used to validate source IDs")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", dest="sample_count", action="store_const", const=None,
                           help="Process all available scans")
    selection.add_argument("--sample-count", type=int,
                        help="Process only the first N sorted sample paths (for preview)")
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--input-dir", type=Path,
                         help="Assemble the scans in this CT tree, requiring all model outputs")
    samples.add_argument("--sample-path", action="append", default=None,
                        help="Process this input-relative sample directory; repeat for multiple samples")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace output masks that already exist")
    parser.add_argument("--log-every", type=int, default=25,
                        help="Print progress after this many samples (0 disables periodic logs)")
    parser.set_defaults(sample_count=1)
    return parser.parse_args()


def load_config(path: Path, maps_path: Path) -> tuple[
    dict[str, Any], dict[str, dict[int, str]], dict[str, dict[str, int]]
]:
    config = json.loads(path.read_text())
    maps_data = json.loads(maps_path.read_text())
    models = maps_data["models"]
    version = maps_data.get("schema_version", 1)
    if version == 1:
        # Custom maps exported before the label files were consolidated.
        ts_path = maps_path.parent / "ct_rate_totalsegmentator_label_map.json"
        ts = json.loads(ts_path.read_text())["labels"]
        maps = {
            model: {int(item["label_id"]): item["name"] for item in models[model]["labels"]}
            for model in ("SAT", "CADS")
        }
        maps["TS"] = {int(label_id): name for label_id, name in ts.items()}
        parts = {
            part_id: {local_id: int(entry["combined_label_id"]) for local_id, entry in part.items()}
            for part_id, part in models["CADS"].get("part_labels", {}).items()
        }
    elif version == 2:
        maps = {
            model: {int(label_id): name for label_id, name in models[model]["labels"].items()}
            for model in ("TS", "CADS")
        }
        # SAT aggregate IDs are the 1-based positions in its ordered CT vocabulary.
        maps["SAT"] = dict(enumerate(load_sat_ct_labels(), 1))
        parts = models["CADS"].get("part_labels", {})
    else:
        raise ValueError(f"Unsupported label map schema version {version!r}: {maps_path}")
    return config, maps, parts


def validate_config(config: dict[str, Any], maps: dict[str, dict[int, str]]) -> None:
    """Fail early if configured model IDs disagree with the model label maps."""
    errors: list[str] = []

    def visit(node: dict[str, Any], path: str) -> None:
        for label_name, model_specs in node.get("full_mask", {}).items():
            for model in MODELS:
                for spec in model_specs.get(model, []):
                    label_id = int(spec["id"])
                    # SAT's source IDs/names follow its own map. TS uses native
                    # IDs and CADS IDs are global combined-label IDs.
                    mapped_name = maps[model].get(label_id)
                    if mapped_name is None:
                        errors.append(f"{path}: {model} ID {label_id} ({spec['name']}) is unmapped")
                    elif model == "CADS" and mapped_name != spec["name"]:
                        errors.append(
                            f"{path}: CADS ID {label_id} is {mapped_name!r}, "
                            f"but config says {spec['name']!r}"
                        )
        for child_name, child in node.get("sub_organs", {}).items():
            visit(child, f"{path}/{child_name}")

    for parent_name, node in config.items():
        visit(node, parent_name)
    if errors:
        raise ValueError("Label map validation failed:\n  " + "\n  ".join(errors[:30]))


def sample_directories(model_root: Path) -> dict[Path, Path]:
    """Map scan-relative paths to scan directories containing NIfTI files."""
    found: dict[Path, Path] = {}
    if not model_root.is_dir():
        return found
    for path in model_root.rglob("*"):
        if path.is_file() and path.name.endswith(NIFTI_SUFFIXES):
            found[path.parent.relative_to(model_root)] = path.parent
    return found


def safe_filename(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").lower()
    return name or "unnamed"


def collect_specs(node: dict[str, Any]) -> dict[str, set[tuple[str, int]]]:
    """Collect this node and all descendants' source labels by model."""
    result = {model: set() for model in MODELS}

    def visit(current: dict[str, Any]) -> None:
        for model_specs in current.get("full_mask", {}).values():
            for model in MODELS:
                for spec in model_specs.get(model, []):
                    result[model].add((spec["name"], int(spec["id"])))
        for child in current.get("sub_organs", {}).values():
            visit(child)

    visit(node)
    return result


def find_named_mask(scan_dir: Path, label_name: str) -> Path | None:
    for suffix in NIFTI_SUFFIXES:
        candidate = scan_dir / f"{label_name}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def find_cads_combined(scan_dir: Path, sample_path: Path) -> Path | None:
    stem = sample_path.name
    direct = scan_dir / f"{stem}_combined.nii.gz"
    if direct.is_file():
        return direct
    for suffix in NIFTI_SUFFIXES:
        candidate = scan_dir / f"combined_masks{suffix}"
        if candidate.is_file():
            return candidate
    return None


def find_cads_parts(scan_dir: Path, sample_path: Path) -> list[Path]:
    """Find per-task CADS label volumes, including older nested exports."""
    if not scan_dir.is_dir():
        return []
    stem = sample_path.name
    pattern = re.compile(rf"^{re.escape(stem)}_part_(\d+)\.nii(?:\.gz)?$")
    direct = [p for p in scan_dir.iterdir() if p.is_file() and pattern.match(p.name)]
    if direct:
        return sorted(direct)
    groups: dict[Path, list[Path]] = defaultdict(list)
    for path in scan_dir.rglob("*"):
        if path.is_file() and pattern.match(path.name):
            groups[path.parent].append(path)
    if not groups:
        return []
    largest = max(map(len, groups.values()))
    best = [files for files in groups.values() if len(files) == largest]
    if len(best) != 1:
        raise ValueError(f"Ambiguous CADS part outputs under {scan_dir}")
    return sorted(best[0])


def load_cads_parts(paths: list[Path], part_maps: dict[str, dict[str, int]],
                    reference: nib.spatialimages.SpatialImage
                    ) -> dict[str, np.ndarray]:
    """Load and validate CADS part-local label volumes once per sample."""
    volumes: dict[str, np.ndarray] = {}
    for path in paths:
        match = re.search(r"_part_(\d+)\.nii(?:\.gz)?$", path.name)
        if not match:
            continue
        part_id = match.group(1)
        if part_id not in part_maps:
            raise ValueError(f"No CADS label map for part {part_id}: {path}")
        image = nib.load(str(path))
        validate_geometry(image, reference, path)
        values = np.asanyarray(image.dataobj)
        if not np.issubdtype(values.dtype, np.integer):
            if not np.all(np.isfinite(values)) or not np.array_equal(values, np.rint(values)):
                raise ValueError(f"Non-integer CADS class values in {path}")
        local_map = part_maps[part_id]
        unknown = [int(value) for value in np.unique(values)
                   if str(int(value)) not in local_map]
        if unknown:
            raise ValueError(f"Unknown local CADS IDs {unknown} in {path}")
        volumes[part_id] = values
    return volumes


def cads_local_ids(part_maps: dict[str, dict[str, int]]) -> dict[int, list[tuple[str, int]]]:
    """Map each global CADS label ID to its part and part-local IDs."""
    result: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for part_id, local_map in part_maps.items():
        for local_id, global_id in local_map.items():
            if global_id:
                result[global_id].append((part_id, int(local_id)))
    return result


def validate_geometry(image: nib.spatialimages.SpatialImage,
                      reference: nib.spatialimages.SpatialImage,
                      path: Path) -> None:
    if image.shape != reference.shape:
        raise ValueError(f"Shape mismatch in {path}: {image.shape} != {reference.shape}")
    if not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4):
        raise ValueError(f"Affine mismatch in {path}; refusing to combine different geometries")


def load_reference(model_dirs: dict[str, Path | None], sample_path: Path,
                   spec_sets: dict[str, set[tuple[str, int]]]) -> nib.spatialimages.SpatialImage:
    """Use a contributing mask as geometry reference, preferring SAT then TS then CADS."""
    for model in MODELS:
        scan_dir = model_dirs.get(model)
        if scan_dir is None:
            continue
        for label_name, label_id in sorted(spec_sets[model]):
            if model == "CADS":
                parts = find_cads_parts(scan_dir, sample_path)
                if parts:
                    return nib.load(str(parts[0]))
                path = find_cads_combined(scan_dir, sample_path)
                if path is not None:
                    return nib.load(str(path))
            else:
                path = find_named_mask(scan_dir, label_name)
                if path is not None:
                    return nib.load(str(path))
        # Fall back to any mask in that model so empty configured structures
        # can still be saved as correctly shaped all-zero volumes.
        for path in sorted(scan_dir.glob("*.nii*")):
            if path.is_file():
                return nib.load(str(path))
    raise FileNotFoundError(f"No usable NIfTI masks found for sample {sample_path}")


def create_mask(spec_sets: dict[str, set[tuple[str, int]]],
                model_dirs: dict[str, Path | None], sample_path: Path,
                reference: nib.spatialimages.SpatialImage,
                cads_volume: np.ndarray | None,
                cads_parts: dict[str, np.ndarray],
                cads_id_map: dict[int, list[tuple[str, int]]]) -> np.ndarray:
    combined = np.zeros(reference.shape, dtype=np.uint8)
    for model in MODELS:
        scan_dir = model_dirs.get(model)
        if scan_dir is None:
            continue
        for label_name, label_id in sorted(spec_sets[model]):
            if model == "CADS":
                if cads_parts:
                    for part_id, local_id in cads_id_map.get(label_id, []):
                        volume = cads_parts.get(part_id)
                        if volume is not None:
                            combined |= volume == local_id
                    continue
                if cads_volume is None:
                    continue
                mask = cads_volume == label_id
            else:
                path = find_named_mask(scan_dir, label_name)
                if path is None:
                    continue
                image = nib.load(str(path))
                validate_geometry(image, reference, path)
                mask = np.asanyarray(image.dataobj) != 0
            combined |= mask
    return combined


def output_nodes(config: dict[str, Any]):
    """Yield parent masks and only their immediate child masks."""
    for parent_name, parent_node in config.items():
        yield parent_name, "full_mask", parent_node
        for child_name, child_node in parent_node.get("sub_organs", {}).items():
            yield parent_name, f"{safe_filename(child_name)}.nii.gz", child_node


def process_sample(sample_path: Path, model_dirs: dict[str, Path | None],
                   config: dict[str, Any], output_dir: Path, overwrite: bool,
                   cads_part_maps: dict[str, dict[str, int]]) -> tuple[int, int]:
    outputs = list(output_nodes(config))
    # One geometry reference per sample is enough; even organ nodes with no
    # mapped source labels receive an all-zero mask in that geometry.
    all_specs = {model: set() for model in MODELS}
    for _, _, node in outputs:
        specs = collect_specs(node)
        for model in MODELS:
            all_specs[model].update(specs[model])
    reference = load_reference(model_dirs, sample_path, all_specs)
    cads_dir = model_dirs.get("CADS")
    cads_paths = find_cads_parts(cads_dir, sample_path) if cads_dir else []
    cads_path = None
    cads_volume = None
    cads_parts: dict[str, np.ndarray] = {}
    cads_id_map = cads_local_ids(cads_part_maps)
    if cads_paths:
        cads_parts = load_cads_parts(cads_paths, cads_part_maps, reference)
    elif cads_dir is not None:
        cads_path = find_cads_combined(cads_dir, sample_path)
    if cads_path is not None:
        cads_image = nib.load(str(cads_path))
        validate_geometry(cads_image, reference, cads_path)
        cads_volume = np.asanyarray(cads_image.dataobj)

    written = skipped = 0
    sample_out = output_dir / sample_path
    for parent_name, filename, node in outputs:
        organ_dir = sample_out / parent_name
        out_name = "full_mask.nii.gz" if filename == "full_mask" else filename
        output_path = organ_dir / out_name
        if output_path.exists() and not overwrite:
            skipped += 1
            continue
        organ_dir.mkdir(parents=True, exist_ok=True)
        mask = create_mask(collect_specs(node), model_dirs, sample_path,
                           reference, cads_volume, cads_parts, cads_id_map)
        header = reference.header.copy()
        header.set_data_dtype(np.uint8)
        image = nib.Nifti1Image(mask, reference.affine, header=header)
        image.header.set_intent("label")
        nib.save(image, str(output_path))
        written += 1
    return written, skipped


def main() -> None:
    args = parse_args()
    if args.sample_count is not None and args.sample_count < 1:
        raise SystemExit("--sample-count must be at least 1")
    if args.log_every < 0:
        raise SystemExit("--log-every cannot be negative")

    config, maps, cads_part_maps = load_config(args.organ_config, args.label_maps)
    validate_config(config, maps)

    if args.input_dir is not None or args.sample_path:
        if args.input_dir is not None:
            input_root = args.input_dir.expanduser().absolute()
            sample_paths = sorted({output_case_dir(image, input_root, Path())
                                   for image in input_images(input_root)})
        else:
            sample_paths = list(dict.fromkeys(Path(path) for path in args.sample_path))
            if any(path.is_absolute() or ".." in path.parts for path in sample_paths):
                raise SystemExit("--sample-path values must be relative paths without '..'")

        directories: dict[str, dict[Path, Path]] = {model: {} for model in MODELS}
        for model in MODELS:
            model_root = args.segmentation_root / model
            for sample_path in sample_paths:
                case_dir = model_root / sample_path
                if model == "CADS":
                    available = find_cads_parts(case_dir, sample_path) or find_cads_combined(case_dir, sample_path)
                else:
                    available = case_dir.is_dir() and any(
                        path.is_file() and path.name.endswith(NIFTI_SUFFIXES)
                        for path in case_dir.iterdir()
                    )
                if available:
                    directories[model][sample_path] = case_dir
                elif args.input_dir is not None:
                    raise SystemExit(f"Missing usable {model} segmentation for {sample_path}: {case_dir}")
    else:
        directories = {
            model: sample_directories(args.segmentation_root / model)
            for model in MODELS
        }
        sample_paths = sorted(set().union(*(set(items) for items in directories.values())))
    if args.sample_count is not None and not args.sample_path and args.input_dir is None:
        sample_paths = sample_paths[:args.sample_count]
    if not sample_paths:
        raise SystemExit(f"No NIfTI sample directories found under {args.segmentation_root}")

    logging.info("Processing %d sample(s)", len(sample_paths))
    total_written = total_skipped = 0
    for index, sample_path in enumerate(sample_paths, start=1):
        model_dirs = {model: directories[model].get(sample_path) for model in MODELS}
        written, skipped = process_sample(
            sample_path, model_dirs, config, args.output_dir, args.overwrite,
            cads_part_maps
        )
        total_written += written
        total_skipped += skipped
        logging.info("[%d/%d] %s: wrote %d, skipped %d", index, len(sample_paths),
                     sample_path, written, skipped)
        if args.log_every and index % args.log_every == 0:
            logging.info("Progress: %d/%d samples", index, len(sample_paths))

    logging.info("Done. Wrote %d mask(s); skipped %d existing mask(s).",
                 total_written, total_skipped)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    main()
