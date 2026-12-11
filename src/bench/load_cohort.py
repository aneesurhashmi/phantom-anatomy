"""Load the sample VQA cohort and write it in the layout the runners read.

The dataset file has one row per VQA pair. The benchmark scripts expect one record
per CT volume (``report_id``, ``sample_path``, ``facts``, ``vqa_pairs``), so pairs
are regrouped by volume in their file order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.bench.cohort_paths import shared_cohort_path
from src.project_paths import PROJECT_ROOT

SAMPLE_FILE = PROJECT_ROOT / "dataset/vqa_sample.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=SAMPLE_FILE,
                        help="VQA pairs, one per line (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=shared_cohort_path(),
                        help="Cohort JSONL read by reproduce.sh (default: %(default)s)")
    return parser.parse_args()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def to_reports(rows):
    reports = {}
    for row in rows:
        volume = row["volume_name"]
        report = reports.setdefault(volume, {
            "report_id": volume,
            "sample_path": row["image_path"].removesuffix(".nii.gz"),
            "facts": {},
            "vqa_pairs": [],
        })
        for fact in row["facts"]:
            if report["facts"].setdefault(fact["fact_id"], fact) != fact:
                raise ValueError(f"{volume}: conflicting copies of fact {fact['fact_id']}")
        qa = {"qa_id": row["qa_id"], "fact_ids": row["fact_ids"],
              "question_type": row["task"], "question": row["question"], "answer": row["answer"]}
        if row.get("subtype"):
            qa["subtype"] = row["subtype"]
        report["vqa_pairs"].append(qa)
    for report in reports.values():
        report["facts"] = list(report["facts"].values())
    return list(reports.values())


def main() -> None:
    args = parse_args()
    reports = to_reports(read_rows(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for report in reports:
            stream.write(json.dumps(report, ensure_ascii=False) + "\n")
    pairs = sum(len(report["vqa_pairs"]) for report in reports)
    print(f"Wrote {pairs} VQA pairs from {len(reports)} volumes to {args.output}")


if __name__ == "__main__":
    main()
