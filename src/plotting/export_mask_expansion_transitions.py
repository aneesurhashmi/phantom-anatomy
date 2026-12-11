#!/usr/bin/env python3
"""Export the standard-to-expanded anatomy masking transition figure."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib

# Support both direct execution and python -m src.plotting.export_mask_expansion_transitions.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

from src.results.masking_table import _expanded_mask_groups, load_judgments
from src.results.output_paths import BENCHMARK_ROOT, COHORT_DIRS, COHORT_FILES
from src.results.table_conventions import MODEL_LABELS, ordered_models


def transition_counts(root, models):
    main_name = COHORT_FILES["shared"]
    expanded_name = main_name.replace("_llm.jsonl", "_mask_expansion_10pct_llm.jsonl")
    paths = []
    for model in ordered_models(models):
        directory = root / "experiments" / model / "qa_facts"
        pair = (directory / main_name, directory / expanded_name)
        if all(path.is_file() for path in pair):
            paths.extend(pair)
    counts = defaultdict(lambda: [0, 0, 0])
    for (model, _, _), _, pairs in _expanded_mask_groups(load_judgments(paths)):
        if pairs.empty:
            continue
        before, after = pairs["label_reference"], pairs["label"]
        counts[model][0] += len(pairs)
        counts[model][1] += int((before.eq("correct") & after.eq("incorrect")).sum())
        counts[model][2] += int((before.eq("incorrect") & after.eq("correct")).sum())
    return [(MODEL_LABELS.get(model, model), *counts[model]) for model in ordered_models(counts)]


def add_heart_example(fig):
    """Show two axial slices with the anatomy masks used in the benchmark."""
    import nibabel as nib
    import numpy as np

    from src.probe.perturb import DEFAULT_IMAGE_PATH, expand_mask, get_mask_paths

    image = nib.load(DEFAULT_IMAGE_PATH)
    segmentation = nib.load(get_mask_paths(DEFAULT_IMAGE_PATH)["Heart"])
    if image.shape != segmentation.shape or not np.allclose(image.affine, segmentation.affine):
        raise ValueError("The CT and heart mask must share the same voxel grid.")

    heart = np.asarray(segmentation.dataobj, dtype=bool)
    areas = heart.sum(axis=(0, 1))
    candidates = np.flatnonzero((areas > 0) & (areas >= 0.4 * areas.max()))
    if candidates.size < 2:
        raise ValueError("The heart mask has fewer than two representative axial slices.")
    slice_indices = candidates[np.rint([0.25 * (candidates.size - 1),
                                       0.75 * (candidates.size - 1)]).astype(int)]
    expanded = expand_mask(heart, percent=10)
    volume = np.asarray(image.dataobj)
    fill = volume.min()

    grid = fig.add_gridspec(2, 2, left=0.022, right=0.347, bottom=0.07, top=0.91,
                           wspace=0.055, hspace=0.05)
    for row, index in enumerate(slice_indices):
        image_slice = volume[:, :, index]
        for col, (label, mask) in enumerate((("Normal", heart), ("Expanded", expanded))):
            ax = fig.add_subplot(grid[row, col])
            pixels = np.where(mask[:, :, index], fill, image_slice)
            ax.imshow(pixels.T, cmap="gray", vmin=-1000, vmax=400, origin="upper")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(label, fontsize=11, weight="bold", pad=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--models", nargs="+", default=list(MODEL_LABELS))
    parser.add_argument("--output-dir", type=Path, help="Directory beneath the shared results by default")
    parser.add_argument(
        "--heart-example", action="store_true",
        help="Save a companion figure with paired heart-mask slices to the left of the plot.",
    )
    args = parser.parse_args()
    root = args.benchmark_root.expanduser()
    records = transition_counts(root, args.models)
    if not records:
        parser.error("No matched standard and expanded mask judgments found")
    output_dir = (args.output_dir or root / "results" / COHORT_DIRS["shared"] / "figures").expanduser()

    ink = "#18243a"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "xtick.color": "#46536a",
        "ytick.color": ink,
        "pdf.fonttype": 42,
    })
    if args.heart_example:
        fig = plt.figure(figsize=(13, 4.8))
        add_heart_example(fig)
        ax = fig.add_subplot(fig.add_gridspec(1, 1, left=0.478, right=0.915,
                                            bottom=0.175, top=0.85)[0])
    else:
        fig, ax = plt.subplots(figsize=(8.25, 4.8))
        fig.subplots_adjust(left=0.178, right=0.866, bottom=0.175, top=0.85)

    positions = list(range(len(records)))
    loss = [-100 * lost / count for _, count, lost, _ in records]
    gain = [100 * gained / count for _, count, _, gained in records]
    net = [100 * (gained - lost) / count for _, count, lost, gained in records]

    ax.barh(positions, loss, height=0.57, color="#ac5244", label="Correct → Incorrect", zorder=3)
    ax.barh(positions, gain, height=0.57, color="#167d79", label="Incorrect → Correct", zorder=3)
    ax.axvline(0, color="#7e8899", linewidth=1.1, zorder=4)
    ax.set_yticks(positions, [name for name, *_ in records])
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.set_ylim(len(records) - 0.45, -0.55)
    bound = max(15.7, 1.1 * max(-min(loss), max(gain)))
    ax.set_xlim(-bound, bound)
    ax.xaxis.set_major_locator(MultipleLocator(5 if bound < 30 else 20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):.0f}%"))
    ax.grid(axis="x", color="#e2e7ef", linewidth=0.85, zorder=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.text(1.16, 1.022, "Net flips (pp)", transform=ax.transAxes, ha="right",
            fontsize=9, weight="bold")
    for position, change in zip(positions, net):
        label = f"{change:+.1f}".replace("-", "−") if change else "0.0"
        ax.text(1.16, position, label, transform=ax.get_yaxis_transform(), va="center",
                ha="right", fontsize=10, clip_on=False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2,
              frameon=False, fontsize=9.5, columnspacing=2.6)

    output_dir.mkdir(parents=True, exist_ok=True)
    name = "masking_transitions_anatomy_to_expanded_directions"
    if args.heart_example:
        name += "_with_heart"
    base = output_dir / name
    fig.savefig(base.with_suffix(".png"), dpi=260, facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved {base.with_suffix('.pdf')} and {base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
