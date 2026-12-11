"""Save a single-row comparison of random masking levels on one axial slice."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure

from src.bench import run_random_masking_vqa as random_mask
from src.bench.run_masked_vqa import DEFAULT_IMAGE_ROOT, REPO_ROOT, resolve_image_path


def save_random_mask_preview(image_path, output, *, image_root=DEFAULT_IMAGE_ROOT,
                             seed=0, slice_index=None):
    """Save one axial slice at each masking level, including both controls."""
    image_path = Path(image_path)
    image, volume = random_mask.load_volume(image_path)
    depth = volume.shape[2]
    index = depth // 2 if slice_index is None else slice_index
    if not 0 <= index < depth:
        raise ValueError(f"{image_path.name}: slice index must be between 0 and {depth - 1}")
    scan_seed = random_mask.mask_seed(image_path, image_root, seed)
    fill = float(volume.min())
    axial_slice = volume[:, :, index].T.copy()
    dx, dy, _ = image.header.get_zooms()
    percentages = (0, *random_mask.PERCENTAGES, 100)

    figure = Figure(figsize=(14, 3.1), layout="constrained", facecolor="white")
    axes = figure.subplots(1, len(percentages))
    levels = random_mask.grow_mask(axial_slice, percentages, fill, scan_seed)
    for axis, (percent, _) in zip(axes, levels):
        axis.set_title(f"{percent}% masked", color="black")
        axis.imshow(axial_slice, cmap="gray", vmin=-1000, vmax=400,
                    aspect=dy / dx, interpolation="nearest")
        axis.set_axis_off()

    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, transparent=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Cohort JSONL")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "vis/random_mask_preview.pdf")
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--seed", type=int, default=0, help="Seed for mask shape (default: 0)")
    parser.add_argument("--slice-index", type=int, help="Zero-based axial index (default: middle slice)")
    args = parser.parse_args()
    with args.input.expanduser().open(encoding="utf-8") as source:
        sample = next((json.loads(line) for line in source if line.strip()), None)
    if sample is None:
        parser.error("The cohort JSONL is empty")
    output = save_random_mask_preview(
        resolve_image_path(sample, args.image_root), args.output,
        image_root=args.image_root, seed=args.seed, slice_index=args.slice_index,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
