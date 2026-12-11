"""Shared locations for benchmark cohort inputs, separate from predictions."""

from pathlib import Path


from src.project_paths import BENCHMARK_ROOT, DATA_ROOT

DEFAULT_DATA_ROOT = DATA_ROOT
DEFAULT_BENCHMARK_ROOT = BENCHMARK_ROOT
FILTRATION_DIR = "dataset_filtration"
SHARED_NAME = "03_blank_image_correct_answer_majority_full_input.jsonl"



def read_filtration_root(benchmark_root=DEFAULT_BENCHMARK_ROOT):
    return Path(benchmark_root) / FILTRATION_DIR


def model_cohort_dir(filtration_dir):
    """Per-model filtration selections, kept beside the benchmark's other cohorts."""
    filtration_dir = Path(filtration_dir)
    if filtration_dir.parent.parent.name == FILTRATION_DIR:
        return (filtration_dir.parents[2] / "cohorts/per_model"
                / filtration_dir.parent.name / filtration_dir.name)
    # Isolated/custom dataset filtration directories keep all their artifacts self-contained.
    return filtration_dir / "cohorts/per_model"


def filtration_cohort_input(filtration_dir, name):
    """Read a per-model filtration selection, falling back to the filtration directory."""
    path = model_cohort_dir(filtration_dir) / name
    return path if path.exists() else Path(filtration_dir) / name


def shared_cohort_dir(benchmark_root=DEFAULT_BENCHMARK_ROOT):
    return Path(benchmark_root) / "cohorts" / "shared_cohort"


def shared_cohort_path(benchmark_root=DEFAULT_BENCHMARK_ROOT):
    return shared_cohort_dir(benchmark_root) / "qa_facts" / SHARED_NAME


def derived_cohort_path(source, kind, limit=None):
    """Keep derived cohorts with their parent cohort."""
    source = Path(source)
    directory = None
    for parent in source.parents:
        if parent.name == "cohorts":
            directory = source.parent
            break
        if parent.name == FILTRATION_DIR:
            relative = source.relative_to(parent)
            if relative.parts[0] == "shared_cohorts":
                directory = shared_cohort_dir(parent.parent) / source.parent.name
            else:
                directory = model_cohort_dir(source.parent)
            break
    if directory is None:
        directory = shared_cohort_path().parent
    suffix = f"_{kind}"
    stem = source.stem if source.stem.endswith(suffix) else source.stem + suffix
    if limit is not None:
        stem += f"_limit_{limit}"
    return directory / f"{stem}.jsonl"
