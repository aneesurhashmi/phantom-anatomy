"""Generate seeded, image-free random prediction baselines for the shared CT VQA cohort.

Default: basic random baseline. ``--anatomy-aware``: anatomy-aware random baseline.
"""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import re
import tempfile

from src.bench.cohort_paths import DEFAULT_BENCHMARK_ROOT, shared_cohort_path
from src.bench.qa_anatomy import anatomy_fields
from src.vqa.rule_based.qa_file import ANATOMIES, THORACIC_ANATOMIES

EXPERIMENT = "basic_random"
ANATOMY_EXPERIMENT = "anatomy_aware_random"
VISIBILITY = ("Yes", "No")
GROUNDING = (
    "Left lung", "Right lung", "Both lungs",
    "Left kidney", "Right kidney", "Both kidneys",
    "Left adrenal gland", "Right adrenal gland", "Both adrenal glands",
    "Liver", "Spleen", "Mediastinal lymph nodes", "Vertebrae",
    "Imaged bones", "Both sternoclavicular joints", "Aorta", "Thoracic aorta",
    "Ascending aorta", "Aortic arch", "Abdominal aorta",
    "Thoracic aortic wall", "Thoracic aorta and supraaortic branches",
)

# Group options by anatomy for readability. Each QA type uses the entire pool.
STATUS = {
    "pericardium": ("Pericardial effusion", "Pericardial thickening"),
    "lymph nodes": ("Enlarged lymph nodes", "Calcified lymph nodes"),
    "airways": ("Airway narrowing", "Airway secretions", "Bronchiectasis", "Airway wall thickening"),
    "esophagus": ("Esophageal wall thickening", "Esophageal dilation"),
    "kidneys": ("Renal cyst", "Possible renal cyst", "Renal stone", "Hydronephrosis", "Renal mass"),
    "adrenal glands": ("Adrenal nodule", "Adrenal enlargement"),
    "liver": ("Fatty liver", "Hepatomegaly", "Hepatic cyst", "Focal liver lesion"),
    "spleen": ("Splenomegaly", "Accessory spleen", "Splenic calcification", "Splenic cyst"),
    "pancreas": ("Pancreatic atrophy", "Pancreatic calcifications", "Pancreatic mass"),
    "stomach": ("Hiatal hernia", "Gastric wall thickening"),
    "heart": ("Cardiomegaly", "Coronary calcification", "Aortic valve calcification"),
    "vessels": ("Atherosclerotic plaque", "Vascular dilation", "Vascular narrowing"),
    "bones": ("Degenerative changes", "Fracture", "Osteopenia", "Sclerotic lesion", "Lytic lesion"),
    "mediastinum": ("Mediastinal mass",),
    "patency": ("Patent", "Partially obstructed", "Completely obstructed"),
    "lungs": (
        "Pulmonary nodules", "Ground-glass opacities", "Consolidation", "Atelectasis",
        "Emphysema", "Fibrotic scarring", "Pleural effusion", "Pneumothorax", "Pleural thickening",
    ),
}
LOCATIONS = {
    "pericardium": ("Anterior pericardium", "Posterior pericardium", "Inferior pericardium"),
    "lymph nodes": ("Paratracheal", "Subcarinal", "Prevascular", "Aortopulmonary window"),
    "airways": ("Trachea", "Carina", "Left main bronchus", "Right main bronchus",
                "Trachea and both main bronchi", "Lobar bronchi", "Segmental bronchi"),
    "esophagus": ("Proximal esophagus", "Mid esophagus", "Distal esophagus"),
    "kidneys": ("Upper pole", "Mid kidney", "Lower pole", "Renal cortex",
                "Renal medulla", "Renal pelvis"),
    "adrenal glands": ("Adrenal body", "Medial limb", "Lateral limb"),
    "liver": ("Right hepatic lobe", "Left hepatic lobe", "Caudate lobe",
              "Right and left hepatic lobes", *(f"Hepatic segment {n}" for n in range(1, 9))),
    "spleen": ("Splenic hilum", "Splenic capsule", "Upper splenic pole", "Lower splenic pole"),
    "pancreas": ("Pancreatic head", "Pancreatic neck", "Pancreatic body", "Pancreatic tail"),
    "stomach": ("Gastric cardia", "Fundus", "Gastric body", "Antrum", "Pylorus"),
    "heart": ("Aortic valve", "Mitral valve", "Tricuspid valve", "Pulmonary valve",
              "Left atrium", "Right atrium", "Left ventricle", "Right ventricle"),
    "vessels": ("Aortic root", "Ascending aorta", "Aortic arch", "Descending thoracic aorta",
                "Abdominal aorta", "Aortic wall", "Main pulmonary artery",
                "Right pulmonary artery", "Left pulmonary artery", "Superior vena cava",
                "Both branch pulmonary arteries", "Main and both branch pulmonary arteries"),
    "bones": ("Thoracic vertebrae", "Lumbar vertebrae", "Vertebral body", "Vertebral endplate",
              "Ribs", "Sternum", "Clavicle", "Sternoclavicular joint",
              "Proximal humerus", "Humeral shaft", "Distal humerus"),
    "lungs": ("Left upper lobe", "Left lower lobe", "Right upper lobe", "Right middle lobe",
              "Right lower lobe", "Lingula", "Both upper lobes", "Both lower lobes",
              "Lung apex", "Lung base", "Central lung", "Peripheral lung", "Subpleural lung"),
}
LUNG_LOBES = (
    ("Left upper lobe", "Left lower lobe"),
    ("Right upper lobe", "Right middle lobe", "Right lower lobe"),
)
RELATIVE_LOCATION = ("Above it", "Below it", "Anterior to it", "Posterior to it",
                     "Medial to it", "Lateral to it", "Adjacent to it")
GENERIC_LOCATION = ("Upper portion", "Middle portion", "Lower portion",
                    "Central portion", "Peripheral portion")

ANSWER_CHOICES = {
    "anatomy_identification-present": (*VISIBILITY, *ANATOMIES),
    "anatomy_identification-missing": (*VISIBILITY, *THORACIC_ANATOMIES),
    "findings_grounding": GROUNDING,
    "laterality": ("Left", "Right", "Bilateral", "Equal on both sides", *VISIBILITY),
    "anatomy_status": ("Normal", *(answer for group in STATUS.values() for answer in group)),
    "sub_anatomy_localization": (
        *(answer for group in LOCATIONS.values() for answer in group),
        *(" and ".join(group) for lobes in LUNG_LOBES for size in range(2, len(lobes) + 1)
          for group in combinations(lobes, size)),
        *RELATIVE_LOCATION,
        *GENERIC_LOCATION,
    ),
}


# Phrases identify anatomy named in the prompt without consulting reference metadata.
ANATOMY_NAMES = {
    "pericardium": r"pericardi\w*",
    "lymph nodes": r"lymph\s+nodes?|lymphaden\w*",
    "airways": r"trache\w*|bronchus|bronchi|bronchial|bronchioles?|airways?",
    "esophagus": r"o?esophag\w*",
    "kidneys": r"kidneys?|renal",
    "adrenal glands": r"adrenals?",
    "liver": r"liver|hepatic",
    "spleen": r"spleen|splenic",
    "pancreas": r"pancrea\w*",
    "stomach": r"stomach|gastric|(?:esophageal )?hiatus",
    "heart": r"heart|cardiac|coronary|aortic valve",
    "vessels": r"aorta|aortic(?! valve)|vascul\w*|vessels?|arter\w*|veins?|vena cava",
    "bones": (r"bones?|osseous|skelet\w*|vertebr\w*|spine|spinal|intervertebral|"
              r"ribs?|stern\w*|clavicl\w*|humer\w*|costal|bony|thoracic cage|[ctl]\d{1,2}"),
    "lungs": r"lungs?|pulmonary parenchyma",
    "pleura": r"pleura|pleural[- ]spaces?|hemithora\w*",
    "mediastinum": r"mediastinum",
}
ANATOMY_PATTERNS = {name: re.compile(rf"\b(?:{aliases})\b")
                    for name, aliases in ANATOMY_NAMES.items()}
BINARY_QUESTION = re.compile(r"^(?:is|are|can|does|do|has|have)\b")
LUNG_SIDE = re.compile(r"\b(left|right) (?:lung|hemithorax)\b")
LOBE = re.compile(r"\b(?:left|right) (?:upper|middle|lower) lobe\b")
PLEURAL_FINDINGS = ("Pleural effusion", "Pneumothorax", "Pleural thickening")
LUNG_FINDINGS = tuple(finding for finding in STATUS["lungs"] if finding not in PLEURAL_FINDINGS)
SCOPED_STATUS = {
    **STATUS,
    "lungs": (*LUNG_FINDINGS, "Pneumonia"),
    "pleura": PLEURAL_FINDINGS,
}
LATERALITY_CHOICES = {
    "side_identification": ("Left", "Right"),
    "involvement_pattern": ("Left only", "Right only", "Bilateral"),
    "side_comparison": ("Left", "Right", "Equal on both sides"),
}


def localization_choices(question, scopes):
    if "in relation to" in question and not scopes:
        return RELATIVE_LOCATION
    if LOBE.search(question):
        return (*GENERIC_LOCATION, "Anterior portion", "Posterior portion")
    sides = set(LUNG_SIDE.findall(question))
    if len(sides) == 1 and "lungs" in scopes:
        left = "left" in sides
        lobes = LUNG_LOBES[0] if left else LUNG_LOBES[1]
        if "which lobes" in question:
            return lobes + tuple(" and ".join(group) for size in range(2, len(lobes) + 1)
                                 for group in combinations(lobes, size))
        if "which lobe" in question:
            return lobes
        lung_regions = ("Lung apex", "Lung base", "Central lung", "Peripheral lung", "Subpleural lung")
        return lobes + (("Lingula",) if left else ()) + lung_regions
    if not scopes and "which lobe" in question:
        return ("Upper lobe", "Middle lobe", "Lower lobe")
    if "pulmonary arter" in question:
        return tuple(location for location in LOCATIONS["vessels"] if "pulmonary arter" in location)
    if "aorta" in question and scopes and scopes[0] == "vessels":
        thoracic = "thoracic aorta" in question
        return tuple(location for location in LOCATIONS["vessels"]
                     if "aort" in location.casefold() and (not thoracic or location != "Abdominal aorta"))
    if "humerus" in question:
        return ("Proximal humerus", "Humeral shaft", "Distal humerus")
    if scopes and scopes[0] == "pleura":
        return ("Apical pleural space", "Basal pleural space", "Anterior pleural space",
                "Posterior pleural space", "Costophrenic recess")
    return LOCATIONS.get(scopes[0], GENERIC_LOCATION) if scopes else GENERIC_LOCATION


def anatomy_answer_choices(qa):
    task = qa["question_type"]
    question = qa["question"].casefold().strip()
    binary = bool(BINARY_QUESTION.match(question))
    if task.startswith("anatomy_identification-"):
        return VISIBILITY if binary else ANSWER_CHOICES[task][len(VISIBILITY):]
    if task == "laterality":
        subtype = qa.get("subtype")
        if subtype == "side_comparison" and binary:
            return VISIBILITY
        return LATERALITY_CHOICES.get(subtype, ANSWER_CHOICES[task])
    if task == "findings_grounding":
        return ANSWER_CHOICES[task]

    mentions = [(match.start(), name) for name, pattern in ANATOMY_PATTERNS.items()
                if (match := pattern.search(question))]
    scopes = tuple(name for _, name in sorted(mentions))
    if task == "sub_anatomy_localization":
        return localization_choices(question, scopes)
    if task == "anatomy_status":
        if "patency" in question:
            return STATUS["patency"]
        if re.search(r"\bcaliber\b", question) and set(scopes) == {"vessels"}:
            return ("Normal caliber", "Vascular dilation", "Vascular narrowing")
        findings = tuple(dict.fromkeys(answer for scope in scopes for answer in SCOPED_STATUS[scope]))
        return ("Normal", *findings) if findings else ("Normal", "Abnormal appearance")
    return ANSWER_CHOICES[task]


def cohort_rows(source, experiment):
    """Flatten the existing cohort into judge-compatible QA metadata."""
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            report = json.loads(line)
            facts = {str(fact["fact_id"]): fact.get("candidate", fact) for fact in report["facts"]}
            for qa in report["vqa_pairs"]:
                anatomies = [
                    facts[str(fact_id)].get("anatomical_object") or facts[str(fact_id)].get("anatomy")
                    for fact_id in qa["fact_ids"]
                ]
                yield {
                    **qa,
                    **anatomy_fields(anatomies),
                    "report_id": report["report_id"],
                    "image_path": report.get("sample_path"),
                    "mask_path": None,
                    "subtype": qa.get("subtype") or "",
                    "model": experiment,
                    "perturbation": experiment,
                }


def predictions(source, seed, *, anatomy_aware=False):
    experiment = ANATOMY_EXPERIMENT if anatomy_aware else EXPERIMENT
    for row in cohort_rows(source, experiment):
        choices = anatomy_answer_choices(row) if anatomy_aware else ANSWER_CHOICES[row["question_type"]]
        # Stable per QA across input reordering and cohort subsets.
        key = json.dumps([seed, row["report_id"], row["qa_id"]]).encode()
        rng = random.Random(hashlib.sha256(key).digest())
        yield {**row, "prediction": rng.choice(choices), "error": None, "basic_random_seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=shared_cohort_path())
    parser.add_argument("--output", type=Path, help="Override the prediction path for the selected mode")
    parser.add_argument("--anatomy-aware", action="store_true",
                        help="Narrow choices using anatomy and answer format in the question")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    experiment = ANATOMY_EXPERIMENT if args.anatomy_aware else EXPERIMENT
    output = args.output or (DEFAULT_BENCHMARK_ROOT / "experiments" / experiment / "qa_facts"
                             / f"shared_cohort_{experiment}.jsonl")
    if args.input.resolve() == output.resolve():
        parser.error("--output must differ from --input")

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in predictions(args.input, args.seed, anatomy_aware=args.anatomy_aware):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[row["question_type"]] += 1
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {sum(counts.values()):,} predictions to {output}")
    for question_type, count in sorted(counts.items()):
        print(f"  {question_type}: {count:,}")


if __name__ == "__main__":
    main()
