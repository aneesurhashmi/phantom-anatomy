#!/usr/bin/env python3
"""Sum the voxel values in each final organ-mask NIfTI and write a CSV."""
from __future__ import annotations


import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import nibabel as nib
import numpy as np
from tqdm import tqdm

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import MASK_ROOT


DEFAULT_FINAL_MASKS = MASK_ROOT
NIFTI_SUFFIXES = (".nii", ".nii.gz")


def voxel_sum(path: Path) -> int | float:
    """Read a mask once and return the sum of its voxel values."""
    image = nib.load(str(path), mmap=True)
    if not image.shape:
        raise ValueError("NIfTI has no dimensions")
    data = np.asanyarray(image.dataobj)
    return np.sum(data).item()


def inspect_mask(path: Path, root: Path) -> dict[str, object]:
    relative_path = path.relative_to(root)
    return {
        "sample_path": Path(*relative_path.parts[:-2]).as_posix(),
        "mask_column": Path(*relative_path.parts[-2:]).as_posix(),
        "voxel_sum": voxel_sum(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_FINAL_MASKS,
                        help="Root directory containing final per-sample masks.")
    parser.add_argument("--output-csv", type=Path,
                        help="CSV path (defaults beside final_masks).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent NIfTI readers (default: 4).")
    parser.add_argument("--sample-count", type=int,
                        help="Check all masks for this many randomly selected samples.")
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="Seed for reproducible sample selection (default: 0).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.sample_count is not None and args.sample_count < 1:
        parser.error("--sample-count must be at least 1")

    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Final masks directory does not exist: {input_dir}")
    masks = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.name.endswith(NIFTI_SUFFIXES)
    )
    mask_columns = sorted({
        Path(*path.relative_to(input_dir).parts[-2:]).as_posix()
        for path in masks
        if len(path.relative_to(input_dir).parts) >= 2
    })
    sample_paths = sorted({
        Path(*path.relative_to(input_dir).parts[:-2]).as_posix()
        for path in masks
        if len(path.relative_to(input_dir).parts) > 2
    })
    if args.sample_count is not None:
        if args.sample_count > len(sample_paths):
            raise SystemExit(
                f"Requested {args.sample_count} samples, but found only "
                f"{len(sample_paths)} samples under {input_dir}"
            )
        selected_samples = set(random.Random(args.sample_seed).sample(
            sample_paths, args.sample_count
        ))
        sample_paths = sorted(selected_samples)
        masks = [
            path for path in masks
            if Path(*path.relative_to(input_dir).parts[:-2]).as_posix()
            in selected_samples
        ]
        print(f"Selected {args.sample_count} sample(s) (seed={args.sample_seed}):")
        for sample in sorted(selected_samples):
            print(f"  {sample}")

    if args.output_csv:
        output_csv = args.output_csv.expanduser().resolve()
    elif args.sample_count is not None:
        output_csv = input_dir.parent / (
            f"final_mask_voxel_sums_sample_{args.sample_count}_seed_{args.sample_seed}.csv"
        )
    else:
        output_csv = input_dir.parent / "final_mask_voxel_sums.csv"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, int | float]] = {sample: {} for sample in sample_paths}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in tqdm(
            pool.map(lambda path: inspect_mask(path, input_dir), masks),
            total=len(masks), desc="Checking final masks",
        ):
            rows[result["sample_path"]][result["mask_column"]] = result["voxel_sum"]

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sample_path", "volume_id", *mask_columns]
        )
        writer.writeheader()
        for sample in sample_paths:
            writer.writerow({
                "sample_path": sample,
                "volume_id": Path(sample).name,
                **rows[sample],
            })

    print(f"Checked {len(masks)} mask file(s); wrote {output_csv}")


if __name__ == "__main__":
    main()
