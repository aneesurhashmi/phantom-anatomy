"""Shared presentation order and labels for benchmark CSV and LaTeX tables.

CSV retains canonical experiment/model/task identifiers for programmatic use.
LaTeX uses the corresponding publication labels. Unfamiliar keys sort last.
"""

AVERAGE_LABEL = "Average"

TASK_LABELS = {
    "anatomy_status": r"Anatomy\\status",
    "findings_grounding": r"Findings\\grounding",
    "laterality": "Laterality",
    "sub_anatomy_localization": r"Sub-anatomy\\localization",
    "anatomy_identification-present": r"Anatomy\\present",
    "anatomy_identification-missing": r"Anatomy\\missing",
}
MODEL_LABELS = {
    "m3d": "M3D", "radfm": "RadFM", "ctchat": "CT-Chat", "merlin": "Merlin",
    "vila_m3": "VILA-M3", "med3dvlm": "Med3DVLM", "medgemma": "MedGemma",
    "nv_reason_ct": "NV-Reason-CT", "lingshu": "Lingshu",
    "gpt6.1sol": "GPT-6.1 Sol",
}
EXCLUDED_MODELS = frozenset({"gpt6luna"})
PERTURBATION_LABELS = {
    "noise": "Noise", "motion": "Motion blur", "partial_volume": "Partial volume",
    "gaussian_blur": "Gaussian blur", "cupping": "Cupping",
    "slice_shuffling": "Slice shuffling",
}
PERTURBATION_ALIASES = {
    "noise_global": "noise", "motion_blur_global": "motion",
    "partial_volume_global": "partial_volume", "blur_global": "gaussian_blur",
    "cupping_global": "cupping",
}
SETTING_LABELS = {
    "no_mask": "No masking", "none": "No masking", "blank_image": "Blank image",
    "background_masking": "Background masking", "anatomy_masking": "Anatomy masking",
    "anatomy_perturbation": "Anatomy perturbation",
}


def ordered(values, conventions):
    values = set(values)
    return [key for key in conventions if key in values] + sorted(values - set(conventions))


def ordered_tasks(values):
    return ordered(values, TASK_LABELS)


def ordered_models(values):
    return ordered(set(values) - EXCLUDED_MODELS, MODEL_LABELS)


def condition_key(condition):
    steps = condition.split(',')
    operations = [step for step in steps if step not in SETTING_LABELS]
    ranks = {key: index for index, key in enumerate(PERTURBATION_LABELS)}
    operation_key = tuple((ranks.get(PERTURBATION_ALIASES.get(step, step), len(ranks)), step)
                          for step in operations)
    settings = list(SETTING_LABELS)
    return (len(operations), operation_key,
            settings.index(steps[0]) if steps[0] in settings else len(settings), condition)


def ordered_conditions(values):
    return sorted(set(values), key=condition_key)


def condition_label(condition):
    return ", ".join(SETTING_LABELS.get(step, PERTURBATION_LABELS.get(
        PERTURBATION_ALIASES.get(step, step), step)) for step in condition.split(','))


def full_model_order(values=()):
    """Keep the complete benchmark roster, plus any additional observed models."""
    return ordered_models(set(MODEL_LABELS) | set(values))
