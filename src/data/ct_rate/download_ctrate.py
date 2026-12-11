"""Download CT-RATE volumes or TotalSegmentator outputs from Hugging Face."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.project_paths import DATA_ROOT


REPO_ID = "ibrahimhamamci/CT-RATE"
DEFAULT_VOLUME_DIR = DATA_ROOT / "data/ct_rate"



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a CT-RATE split in configurable batches."
    )
    parser.add_argument(
        "--split",
        choices=("train", "valid"),
        required=True,
        help="Dataset split to download.",
    )
    parser.add_argument(
        "--asset",
        choices=("volumes", "segmentations", "reports"),
        required=True,
        help="Download CT volumes, reports, or TotalSegmentator outputs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of files processed per batch (default: 100).",
    )
    parser.add_argument(
        "--start-at",
        type=int,
        default=0,
        help="Zero-based row index at which to resume (default: 0).",
    )
    parser.add_argument(
        "--repo-id",
        default=REPO_ID,
        help=f"Hugging Face dataset repository (default: {REPO_ID}).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        help=(
            f"Destination directory (volumes default: {DEFAULT_VOLUME_DIR}; "
            "segmentations default: Hugging Face cache)."
        ),
    )
    parser.add_argument("--revision", help="Dataset revision or commit to download.")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")
    if args.start_at < 0:
        parser.error("--start-at cannot be negative")

    if args.local_dir is None and args.asset in {"volumes", "reports"}:
        args.local_dir = DEFAULT_VOLUME_DIR

    return args


def dataset_directory(split: str, asset: str) -> str:
    if asset == "segmentations":
        return f"dataset/ts_seg/ts_total/{split}_fixed"
    return f"dataset/{split}_fixed"


def main() -> int:
    args = parse_args()

    # Import after loading .env because Hugging Face reads its cache settings
    # when the package is imported.
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    print(f"Hugging Face cache: {os.getenv('HF_HUB_CACHE', 'default cache')}")
    token = os.getenv("HF_ACCESS_TOKEN") or os.getenv("HF_TOKEN")
    if args.asset == "reports":
        split = "validation" if args.split == "valid" else "train"
        path = hf_hub_download(
            repo_id=args.repo_id, repo_type="dataset", token=token,
            filename=f"dataset/radiology_text_reports/{split}_reports.csv",
            revision=args.revision, local_dir=args.local_dir,
        )
        print(path)
        return 0

    directory = dataset_directory(args.split, args.asset)
    labels_filename = (
        f"dataset/multi_abnormality_labels/{args.split}_predicted_labels.csv"
    )

    print(
        f"Downloading {args.asset} for the {args.split} split from {args.repo_id}"
    )
    labels_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=labels_filename,
        revision=args.revision,
        token=token,
        repo_type="dataset",
    )
    data = pd.read_csv(labels_path)
    if "VolumeName" not in data.columns:
        raise ValueError(f"{labels_filename} does not contain a VolumeName column")
    if args.start_at >= len(data):
        print(
            f"Nothing to download: --start-at {args.start_at} is beyond the "
            f"{len(data)} available volumes."
        )
        return 0

    remaining = len(data) - args.start_at
    num_batches = (remaining + args.batch_size - 1) // args.batch_size
    unique_prefixes = data["VolumeName"].map(
        lambda name: "_".join(name.split("_")[:2])
    ).nunique()
    print(f"Dataset contains {len(data)} volumes ({unique_prefixes} unique prefixes)")
    print(
        f"Processing {remaining} volumes in {num_batches} batches of "
        f"{args.batch_size}, starting at index {args.start_at}"
    )

    successful_downloads = 0
    failed_downloads = 0
    for batch_num, start in enumerate(
        tqdm(range(args.start_at, len(data), args.batch_size), total=num_batches),
        start=1,
    ):
        end = min(start + args.batch_size, len(data))
        batch_successes = 0
        batch_failures = 0
        print(
            f"Processing batch {batch_num}/{num_batches} "
            f"(volumes {start + 1}-{end} of {len(data)})"
        )

        for name in data.iloc[start:end]["VolumeName"]:
            parts = name.split("_")
            if len(parts) < 3:
                batch_failures += 1
                print(f"  - Skipping unexpected volume name: {name}")
                continue

            subfolder = "/".join(
                (directory, "_".join(parts[:2]), "_".join(parts[:3]))
            )
            try:
                download_kwargs = {
                    "repo_id": args.repo_id,
                    "repo_type": "dataset",
                    "revision": args.revision,
                    "token": token,
                    "subfolder": subfolder,
                    "filename": name,
                }
                if args.local_dir is not None:
                    download_kwargs["local_dir"] = str(args.local_dir)
                downloaded_path = hf_hub_download(**download_kwargs)
                batch_successes += 1
                print(f"  - Downloaded {name} to {downloaded_path}")
            except Exception as exc:
                batch_failures += 1
                print(f"  - Failed to download {name}: {exc}")

        successful_downloads += batch_successes
        failed_downloads += batch_failures
        print(
            f"Batch {batch_num}: {batch_successes} successful, "
            f"{batch_failures} failed"
        )

    print(
        f"Finished: {successful_downloads} successful, "
        f"{failed_downloads} failed"
    )
    return 1 if failed_downloads else 0


if __name__ == "__main__":
    raise SystemExit(main())
