"""Set up SAT, TotalSegmentator, and CADS and generate the study's organ masks."""

import argparse
from pathlib import Path
import subprocess
import sys

from src.project_paths import IMAGE_ROOT, SEGMENTATION_ROOT
from src.segmentation.run_seg_models import input_images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=IMAGE_ROOT,
                        help="Directory of CT NIfTI scans (default: CT-RATE validation scans)")
    parser.add_argument("--segmentation-root", type=Path, default=SEGMENTATION_ROOT,
                        help="Destination for model outputs, final masks, and voxel counts")
    parser.add_argument("--skip-setup", action="store_true", help="Reuse the installed model environments")
    parser.add_argument("--torch-index-url", help="PyTorch wheel index passed to setup")
    parser.add_argument("--source-revision", action="append", default=[], metavar="MODEL=GIT_REF",
                        help="Pin a source checkout during setup (repeatable)")
    parser.add_argument("--overwrite-masks", action="store_true", help="Rebuild existing combined masks")
    args = parser.parse_args()
    if args.skip_setup and (args.torch_index_url or args.source_revision):
        parser.error("Setup options require model setup")

    input_root = args.input_dir.expanduser().absolute()
    output_root = args.segmentation_root.expanduser().absolute()
    try:
        input_images(input_root)
    except FileNotFoundError as error:
        parser.error(str(error))

    def run(module: str, *flags: str) -> None:
        subprocess.run([sys.executable, "-m", f"src.segmentation.{module}", *flags], check=True)

    if not args.skip_setup:
        setup_flags = []
        if args.torch_index_url:
            setup_flags.extend(("--torch-index-url", args.torch_index_url))
        for revision in args.source_revision:
            setup_flags.extend(("--source-revision", revision))
        run("setup_models", *setup_flags)
        run("setup_models", "--verify")

    paths = ("--input-dir", str(input_root), "--output-dir", str(output_root))
    for model in ("SAT", "TS", "CADS"):
        flags = ("--cads-output-format", "parts") if model == "CADS" else ()
        run("run_seg_models", "--model", model, *paths, *flags)

    final_masks = output_root / "final_masks"
    overwrite = ("--overwrite",) if args.overwrite_masks else ()
    run("create_main_organ_masks", "--input-dir", str(input_root),
        "--segmentation-root", str(output_root), "--output-dir", str(final_masks), *overwrite)
    run("check_final_mask_presence", "--input-dir", str(final_masks))


if __name__ == "__main__":
    main()
