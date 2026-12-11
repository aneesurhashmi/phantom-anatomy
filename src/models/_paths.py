"""Repository and external-storage locations used by model adapters."""
from pathlib import Path


from src.project_paths import MODEL_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_SPECS_ROOT = PROJECT_ROOT / "src" / "models" / "model_specs"
MODEL_STORAGE_ROOT = MODEL_ROOT


def model_storage(name: str) -> Path:
    return MODEL_STORAGE_ROOT / name
