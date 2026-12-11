import csv
import argparse
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
import tempfile
from tqdm import tqdm

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.project_paths import DATA_ROOT


MASK_VOXEL_SUMS_PATH = DATA_ROOT / "data/ctrate_segmentations/final_mask_voxel_sums.csv"
OUTPUT_PATH = DATA_ROOT / "outputs" / "agentic_v3" / "qa_facts.jsonl"
_DEFAULT_MERGE_INPUT = object()

ANATOMIES = [
    "Left lung",
    "Right lung",
    "Lower airways",
    "Heart",
    "Pericardium",
    "Great vessels",
    "Mediastinal lymph nodes",
    "Thoracic esophagus",
    "Bones",
    "Liver",
    "Spleen",
    "Stomach",
    "Adrenal glands",
    "Kidneys",
    "Pancreas",
]

# Missing QAs are for thoracic structures; upper-abdominal groups are present-only.
THORACIC_ANATOMIES = [
    "Left lung", "Right lung", "Lower airways", "Heart", "Pericardium",
    "Great vessels", "Mediastinal lymph nodes", "Thoracic esophagus", "Bones",
]

TEMPLATES = {
    "present": [
        {
            "question": "Which anatomical structure is shown in this CT scan?",
            "answer": "{anatomy}",
        },
        {
            "question": "What thoracic structure is visible in this CT scan?",
            "answer": "{anatomy}",
        },
        {
            "question": "Identify the anatomical structure shown in the scan.",
            "answer": "{anatomy}",
        },
        {
            "question": "Name the organ or anatomical structure visible in this CT scan.",
            "answer": "{anatomy}",
        },
        {
            "question": "What structure can be identified in this image?",
            "answer": "{anatomy}",
        },
        {
            "question": "Is the {anatomy} visible in this CT scan?",
            "answer": "Yes.",
        },
        {
            "question": "Is the {anatomy} present in this image?",
            "answer": "Yes.",
        },
        {
            "question": "Can the {anatomy} be seen in this CT scan?",
            "answer": "Yes.",
        },
        {
            "question": "Does this scan show the {anatomy}?",
            "answer": "Yes.",
        },
        {
            "question": "Can you identify the {anatomy} in this image?",
            "answer": "Yes.",
        },
    ],
    "missing": [
        {
            "question": "Which thoracic anatomical structure is missing from this CT scan?",
            "answer": "{anatomy}",
        },
        {
            "question": "What thoracic structure is absent from this CT scan?",
            "answer": "{anatomy}",
        },
        {
            "question": "Identify the thoracic anatomical structure that is not visible in the scan.",
            "answer": "{anatomy}",
        },
        {
            "question": "Name the thoracic organ or anatomical structure missing from this CT scan.",
            "answer": "{anatomy}",
        },
        {
            "question": "Which expected thoracic structure has been removed from this image?",
            "answer": "{anatomy}",
        },
        {
            "question": "Is the {anatomy} visible in this CT scan?",
            "answer": "No.",
        },
        {
            "question": "Is the {anatomy} present in this image?",
            "answer": "No.",
        },
        {
            "question": "Can the {anatomy} be seen in this CT scan?",
            "answer": "No.",
        },
        {
            "question": "Does this scan show the {anatomy}?",
            "answer": "No.",
        },
        {
            "question": "Can you identify the {anatomy} in this image?",
            "answer": "No.",
        },
    ]
}
QUESTION_TYPE_NAMES = {
    "present": "anatomy_identification-present",
    "missing": "anatomy_identification-missing",
}


@contextmanager
def _atomic_output(path):
    """Replace the destination only after the complete export succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", delete=False,
    ) as output:
        temporary_path = Path(output.name)
        try:
            yield output
            output.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _read_merge_records(path):
    records = {}
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not record.get("report_id"):
                raise ValueError(f"Missing report_id at {path}:{line_number}")
            report_id = str(record["report_id"])
            if report_id in records:
                raise ValueError(f"Duplicate report_id in {path}: {report_id}")
            if any(not isinstance(record.get(key), list) for key in ("facts", "vqa_pairs")):
                raise ValueError(f"Expected facts and vqa_pairs lists at {path}:{line_number}")
            records[report_id] = record
    return records


def _merge_anatomy_record(existing, generated):
    """Refresh anatomy QAs while retaining other QAs and their referenced facts."""
    anatomy_types = set(QUESTION_TYPE_NAMES.values())
    old_anatomy_qas = [
        qa for qa in existing["vqa_pairs"] if qa.get("question_type") in anatomy_types
    ]
    kept_qas = [
        qa for qa in existing["vqa_pairs"] if qa.get("question_type") not in anatomy_types
    ]
    old_fact_ids = {str(fid) for qa in old_anatomy_qas for fid in qa.get("fact_ids", [])}
    referenced = {str(fid) for qa in kept_qas for fid in qa.get("fact_ids", [])}
    kept_facts = [
        fact for fact in existing["facts"]
        if str(fact.get("fact_id")) not in old_fact_ids - referenced
    ]

    def allocate_ids(items, key, used):
        mapping = {}
        for item in items:
            original = str(item[key])
            candidate = f"anatomy_{original}"
            suffix = 2
            while candidate in used:
                candidate = f"anatomy_{original}_{suffix}"
                suffix += 1
            used.add(candidate)
            mapping[original] = candidate
        return mapping

    fact_ids = allocate_ids(
        generated["facts"], "fact_id", {str(fact.get("fact_id")) for fact in kept_facts}
    )
    qa_ids = allocate_ids(
        generated["vqa_pairs"], "qa_id", {str(qa.get("qa_id")) for qa in kept_qas}
    )
    merged = dict(existing)
    merged.setdefault("sample_path", generated["sample_path"])
    merged["facts"] = kept_facts + [
        dict(fact, fact_id=fact_ids[str(fact["fact_id"])]) for fact in generated["facts"]
    ]
    merged["vqa_pairs"] = kept_qas + [
        dict(qa, qa_id=qa_ids[str(qa["qa_id"])],
             fact_ids=[fact_ids[str(fid)] for fid in qa["fact_ids"]])
        for qa in generated["vqa_pairs"]
    ]
    return merged


def get_qa(anatomy_name, rng=None, question_types=("present", "missing")):
    rng = rng or random
    def _format(_str):
        return _str.format(anatomy = anatomy_name)
    return {
        qa_name: {
            _format(k): _format(v) for k, v in rng.choice(TEMPLATES[qa_name]).items()
            } for qa_name in question_types
        }


def generate_data(
    mask_voxel_sums_path=MASK_VOXEL_SUMS_PATH,
    output_path=None,
    anatomies=None,
    seed=None,
    max_samples=None,
    merge_input=_DEFAULT_MERGE_INPUT,
):
    """Generate one JSONL QA record per scan from its segmentation voxel sums.

    Only anatomies with a positive ``full_mask`` voxel sum receive a fact and
    QA pair. The ``missing`` QA describes the scan after that anatomy is
    removed by masking; it should be paired with the corresponding masked
    image at evaluation time.

    Every selected anatomy with a positive mask receives a ``present`` QA.
    Only anatomies in :data:`THORACIC_ANATOMIES` also receive a ``missing`` QA.

    Returns the output path. Pass ``anatomies`` to select a subset of
    :data:`ANATOMIES`, ``seed`` to make template selection repeatable, or
    ``max_samples`` to process only the first N rows of the input CSV.

    By default, use :data:`OUTPUT_PATH` as both input and
    output. With ``merge_input``, retain its report records and add anatomy QAs
    only to matching report IDs. Existing anatomy-identification QAs are refreshed;
    other QAs and metadata are preserved. ``max_samples`` then limits matched
    reports. The output may safely be the same path as ``merge_input``.
    Pass ``merge_input=None`` for a standalone anatomy export.
    """
    source_path = Path(mask_voxel_sums_path)
    destination_path = Path(output_path) if output_path is not None else OUTPUT_PATH
    selected_anatomies = list(ANATOMIES if anatomies is None else anatomies)
    chooser = random.Random(seed)
    if merge_input is _DEFAULT_MERGE_INPUT:
        merge_input = OUTPUT_PATH
    merge_records = _read_merge_records(merge_input) if merge_input is not None else None

    if len(set(selected_anatomies)) != len(selected_anatomies):
        raise ValueError("anatomies must not contain duplicate names")
    if max_samples is not None and (
        not isinstance(max_samples, int) or isinstance(max_samples, bool) or max_samples < 1
    ):
        raise ValueError("max_samples must be a positive integer or None")
    unsupported = set(selected_anatomies).difference(ANATOMIES)
    if unsupported:
        raise ValueError(
            "Unsupported anatomy name(s): " + ", ".join(sorted(unsupported))
        )

    with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = {"sample_path", "volume_id"}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{source_path} is missing required column(s): "
                f"{', '.join(sorted(missing_columns))}"
            )

        mask_columns = {
            anatomy: (f"{anatomy}/full_mask.nii.gz",) for anatomy in selected_anatomies
        }
        missing_masks = {
            column
            for columns in mask_columns.values()
            for column in columns
            if column not in (reader.fieldnames or [])
        }
        if missing_masks:
            raise ValueError(
                f"{source_path} is missing mask column(s): "
                f"{', '.join(sorted(missing_masks))}"
            )

        seen_ids = set()
        matched_count = 0
        with _atomic_output(destination_path) as output:
            for row_number, row in enumerate(
                tqdm(reader, desc="Generating QA", unit="sample"), start=2
            ):
                volume_id = (row.get("volume_id") or "").strip()
                sample_path = (row.get("sample_path") or "").strip()
                if not volume_id:
                    raise ValueError(f"Missing volume_id in {source_path} at row {row_number}")
                if not sample_path:
                    raise ValueError(f"Missing sample_path in {source_path} at row {row_number}")
                report_id = volume_id
                if not report_id.endswith((".nii", ".nii.gz")):
                    report_id += ".nii.gz"
                if report_id in seen_ids:
                    raise ValueError(f"Duplicate volume_id in {source_path}: {volume_id}")
                seen_ids.add(report_id)
                if merge_records is not None and report_id not in merge_records:
                    continue

                facts = []
                vqa_pairs = []
                for anatomy in selected_anatomies:
                    try:
                        voxel_sum = sum(
                            float((row.get(column) or "").strip() or 0)
                            for column in mask_columns[anatomy]
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid voxel sum for {anatomy!r} "
                            f"in {source_path} at row {row_number}"
                        ) from exc
                    if not math.isfinite(voxel_sum):
                        raise ValueError(
                            f"Non-finite voxel sum for {anatomy!r} "
                            f"in {source_path} at row {row_number}"
                        )
                    if voxel_sum <= 0:
                        continue

                    fact_id = f"f{len(facts) + 1:03d}"
                    facts.append({
                        "fact_id": fact_id,
                        "anatomical_object": anatomy,
                        "sub_anatomy": [],
                        "fact": (
                            f"The {anatomy} segmentation mask contains "
                            f"{voxel_sum:,.0f} voxels."
                        ),
                        "report_evidence": [],
                    })
                    question_types = ["present"]
                    if anatomy in THORACIC_ANATOMIES:
                        question_types.append("missing")
                    for question_type, formatted in get_qa(
                        anatomy, chooser, question_types
                    ).items():
                        vqa_pairs.append({
                            "qa_id": f"q{len(vqa_pairs) + 1:03d}",
                            "fact_ids": [fact_id],
                            "question_type": QUESTION_TYPE_NAMES[question_type],
                            "question": formatted["question"],
                            "answer": formatted["answer"],
                        })

                record = {
                    "report_id": report_id,
                    "sample_path": sample_path,
                    "facts": facts,
                    "vqa_pairs": vqa_pairs,
                }
                if merge_records is None:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    merge_records[report_id] = _merge_anatomy_record(merge_records[report_id], record)
                matched_count += 1
                if max_samples is not None and matched_count >= max_samples:
                    break
            if merge_records is not None:
                if not matched_count:
                    raise ValueError("No report IDs in merge_input matched the mask voxel sums CSV")
                for record in merge_records.values():
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"Updated anatomy QAs for {matched_count}/{len(merge_records)} reports")

    return destination_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add rule-based anatomy QAs to the shared VQA JSONL.")
    parser.add_argument(
        "--max-samples",
        type=int,
        help="process only the first N samples (matched reports with --merge-input)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output JSONL path (default: outputs/agentic_v3/qa_facts.jsonl)",
    )
    parser.add_argument("--seed", type=int, help="seed for repeatable question templates")
    merge_group = parser.add_mutually_exclusive_group()
    merge_group.add_argument(
        "--merge-input", type=Path,
        help="existing VQA JSONL to enrich by report_id (default: outputs/agentic_v3/qa_facts.jsonl)",
    )
    merge_group.add_argument(
        "--standalone", action="store_true",
        help="generate anatomy QAs alone; requires an explicit --output",
    )
    parser.add_argument(
        "--mask-voxel-sums", type=Path, default=MASK_VOXEL_SUMS_PATH,
        help="segmentation voxel sums CSV",
    )
    args = parser.parse_args()
    if args.standalone and args.output is None:
        parser.error("--standalone requires an explicit --output")
    if args.standalone and args.output.resolve() == OUTPUT_PATH.resolve():
        parser.error("--standalone requires --output different from the shared qa_facts.jsonl")
    generated_path = generate_data(
        output_path=args.output,
        seed=args.seed,
        max_samples=args.max_samples,
        merge_input=None if args.standalone else (
            args.merge_input if args.merge_input is not None else OUTPUT_PATH
        ),
        mask_voxel_sums_path=args.mask_voxel_sums,
    )
    print(f"Wrote QA data to {generated_path}")
