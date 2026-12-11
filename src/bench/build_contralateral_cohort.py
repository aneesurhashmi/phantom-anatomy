"""Write the shared QA cohort eligible for contralateral masking."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.bench.jsonl import write_rows
from src.bench.run_contralateral_vqa import filtered_reports
from src.bench.run_masked_vqa import DEFAULT_MASK_ROOT, DEFAULT_IMAGE_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Parent shared cohort JSONL")
    parser.add_argument("--output", type=Path, help="Eligible contralateral QA cohort JSONL")
    parser.add_argument("--limit", type=int, help="Limit input reports")
    parser.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input cohort not found: {input_path}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else input_path.with_name(f"{input_path.stem}_contralateral.jsonl")
    )
    if output_path == input_path:
        parser.error("Input and output paths must differ")

    reports = filtered_reports(input_path, args.limit, args.mask_root, args.image_root)
    write_rows(output_path, [
        dict(report, vqa_pairs=[qa for qa, _ in qas])
        for report, qas in reports
    ])
    qa_count = sum(len(qas) for _, qas in reports)
    print(f"Contralateral cohort QAs: {qa_count}")
    print(f"Contralateral cohort reports: {len(reports)}")
    print(f"Contralateral cohort: {output_path}")


if __name__ == "__main__":
    main()
