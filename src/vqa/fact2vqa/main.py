"""Run fact2vqa with the Phantom Anatomy checkout configuration."""

import os
from pathlib import Path
import sys


def main():
    package_root = Path(__file__).resolve().parent
    sys.path[:0] = [str(package_root), str(package_root.parents[2])]

    from fact2vqa.cli import main as generate
    from src.project_paths import DATA_ROOT

    os.environ.setdefault("DATA_ROOT", str(DATA_ROOT))
    generate()


if __name__ == "__main__":
    main()
