"""Portable storage defaults shared by the data, benchmark and reporting CLIs."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser() if value else default


DATA_ROOT = env_path("DATA_ROOT", PROJECT_ROOT / "workspace")
BENCHMARK_ROOT = env_path("BENCHMARK_ROOT", DATA_ROOT / "benchmarking/our_v3_qa_level")
MODEL_ROOT = env_path("MODEL_ROOT", DATA_ROOT / "models/mllms")
ENV_ROOT = env_path("ENV_ROOT", DATA_ROOT / "envs")
SEGMENTATION_MODEL_ROOT = env_path("SEGMENTATION_MODEL_ROOT", DATA_ROOT / "segmentations")
SEGMENTATION_ROOT = DATA_ROOT / "data/ctrate_segmentations"
IMAGE_ROOT = DATA_ROOT / "data/ct_rate/dataset/valid_fixed"
MASK_ROOT = SEGMENTATION_ROOT / "final_masks"
