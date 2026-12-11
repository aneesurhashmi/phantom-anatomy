from pathlib import Path
import argparse

import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndi_shift, uniform_filter1d
from scipy.ndimage import maximum_filter

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import IMAGE_ROOT, MASK_ROOT


# Shared by standalone visualizations and every VQA experiment variant.
DEFAULT_PERTURBATION_PARAMS = {
    "noise": {"std_hu": 450.0},
    "motion": {"shift_voxels": (50.0, 3.0, 4.0), "weight": 0.5},
    "gaussian_blur": {"sigma": (50.5, 50.5, 0.0)},
    "partial_volume": {"slice_thickness": 25, "axis": 2},
    "cupping": {"strength_hu": 1050.0},
}


DEFAULT_IMAGE_PATH = IMAGE_ROOT / "valid_137/valid_137_a/valid_137_a_1.nii.gz"
DEFAULT_MASK_PATH = MASK_ROOT / "valid_137/valid_137_a/valid_137_a_1/Left lung/full_mask.nii.gz"


def get_mask_paths(image_path, mask_root=MASK_ROOT):
    """Return available ``{organ_name: full_mask_path}`` for an image.

    The CT-RATE layout mirrors the image's three case components beneath the
    mask root, e.g. ``valid_137/valid_137_a/valid_137_a_1/<organ>/full_mask.nii.gz``.
    Each returned path is included only when its mask file exists.
    """
    image_path = Path(image_path).expanduser()
    mask_root = Path(mask_root).expanduser()
    volume_name = image_path.name
    for suffix in (".nii.gz", ".nii"):
        if volume_name.endswith(suffix):
            volume_name = volume_name[:-len(suffix)]
            break
    if not volume_name:
        raise ValueError(f"Image path has no volume name: {image_path}")

    # Image files are nested as report/series/volume; mask files mirror these
    # components below mask_root and then add organ/full_mask.nii.gz.
    if len(image_path.parents) < 2:
        raise ValueError(f"Image path must be nested under report/series: {image_path}")
    case_dir = mask_root / image_path.parents[1].name / image_path.parent.name / volume_name
    if not case_dir.is_dir():
        return {}
    return {
        organ_dir.name: mask_path
        for organ_dir in sorted(case_dir.iterdir())
        if organ_dir.is_dir()
        for mask_path in [organ_dir / "full_mask.nii.gz"]
        if mask_path.is_file()
    }


def _volume_and_mask(vol, roi_mask=None):
    """Validate a 3-D volume and optional same-shaped ROI mask."""
    vol = np.asarray(vol)
    if vol.ndim != 3:
        raise ValueError("vol must be a 3-D array")
    if not np.issubdtype(vol.dtype, np.number):
        raise TypeError("vol must have a numeric dtype")
    if not np.issubdtype(vol.dtype, np.floating) or vol.dtype.itemsize < 4:
        vol = vol.astype(np.float32)
    if roi_mask is None:
        return vol, np.ones(vol.shape, dtype=bool)
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape != vol.shape:
        raise ValueError("roi_mask must have the same shape as vol")
    return vol, mask


def add_ct_noise(vol, std_hu=DEFAULT_PERTURBATION_PARAMS["noise"]["std_hu"], roi_mask=None, rng=None):
    """Add Gaussian image-domain noise, optionally only inside an ROI.

    ``std_hu`` is a convenient scale when ``vol`` is stored in HU. Realistic
    low-dose CT noise depends on the scanner, dose, anatomy, and reconstruction;
    this simple independent-noise model is for visual perturbation only.
    """
    vol, mask = _volume_and_mask(vol, roi_mask)
    if std_hu < 0:
        raise ValueError("std_hu must be non-negative")
    rng = np.random.default_rng(rng)
    out = vol.copy()
    out[mask] += rng.normal(0.0, std_hu, size=mask.sum())
    return out


def gaussian_blur(vol, sigma=DEFAULT_PERTURBATION_PARAMS["gaussian_blur"]["sigma"], roi_mask=None):
    """Apply generic Gaussian blur globally or blend it into a selected ROI."""
    vol, mask = _volume_and_mask(vol, roi_mask)
    blurred = gaussian_filter(vol, sigma=sigma)
    out = vol.copy()
    out[mask] = blurred[mask]
    return out


def simulate_partial_volume(
    vol,
    slice_thickness=DEFAULT_PERTURBATION_PARAMS["partial_volume"]["slice_thickness"],
    axis=DEFAULT_PERTURBATION_PARAMS["partial_volume"]["axis"],
    roi_mask=None,
):
    """Approximate thick-slice partial volume by averaging adjacent slices.

    ``slice_thickness`` is an odd number of voxels centered on each output
    slice. With ``roi_mask``, the averaged value replaces only voxels inside
    the ROI. This approximates slice-thickness averaging in the image domain;
    it does not model the scanner's reconstruction process. Use a volume or a
    multi-slice slab; a single slice has no neighboring data to average.
    """
    vol, mask = _volume_and_mask(vol, roi_mask)
    if not 0 <= axis < 3:
        raise ValueError("axis must be 0, 1, or 2")
    if not isinstance(slice_thickness, (int, np.integer)) or slice_thickness < 1:
        raise ValueError("slice_thickness must be a positive integer")
    if slice_thickness % 2 == 0:
        raise ValueError("slice_thickness must be odd so averaging is centered")
    averaged = uniform_filter1d(
        vol, size=slice_thickness, axis=axis, mode="nearest"
    )
    out = vol.copy()
    out[mask] = averaged[mask]
    return out


def simulate_slice_shuffling(vol, axis=2, rng=None):
    """Randomly reorder slices along one volume axis.

    The same permutation is applied to every in-plane voxel. This is a global
    volume perturbation intended to disrupt through-plane anatomical order.
    Pass ``rng`` to make the permutation reproducible.
    """
    vol, _ = _volume_and_mask(vol)
    if not 0 <= axis < 3:
        raise ValueError("axis must be 0, 1, or 2")
    if vol.shape[axis] < 2:
        raise ValueError("slice shuffling requires at least two slices")
    rng = np.random.default_rng(rng)
    order = rng.permutation(vol.shape[axis])
    return np.take(vol, order, axis=axis)


def simulate_motion_blur(
    vol,
    shift_voxels=DEFAULT_PERTURBATION_PARAMS["motion"]["shift_voxels"],
    weight=DEFAULT_PERTURBATION_PARAMS["motion"]["weight"],
    roi_mask=None,
    order=1,
):
    """Blend the volume with a translated copy to mimic motion/ghosting.

    ``shift_voxels`` follows the array-axis order. A mask confines the blend to
    an ROI; without one, the whole volume is affected.
    """
    vol, mask = _volume_and_mask(vol, roi_mask)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be between 0 and 1")
    moved = ndi_shift(vol, shift=shift_voxels, order=order, mode="nearest")
    out = vol.copy()
    out[mask] = (1.0 - weight) * vol[mask] + weight * moved[mask]
    return out


def simulate_cupping(vol, object_mask=None, strength_hu=DEFAULT_PERTURBATION_PARAMS["cupping"]["strength_hu"]):
    """Add a center-darkening cupping pattern globally or in an object ROI.

    Without an object mask, a smooth elliptical bowl spans the axial field of
    view and is repeated through every slice. With a mask, the effect grows
    with distance from the object's boundary. It approximates
    the appearance of beam-hardening cupping; it does not model X-ray spectra.
    """
    from scipy.ndimage import distance_transform_edt

    vol, mask = _volume_and_mask(vol, object_mask)
    if strength_hu < 0:
        raise ValueError("strength_hu must be non-negative")
    if object_mask is None:
        x, y = np.ogrid[:vol.shape[0], :vol.shape[1]]
        center = [(size - 1) / 2.0 for size in vol.shape[:2]]
        radius = [max(value, 1.0) for value in center]
        bowl = np.clip(
            1.0 - ((x - center[0]) / radius[0]) ** 2
            - ((y - center[1]) / radius[1]) ** 2,
            0.0, 1.0,
        )
        return vol - np.asarray(strength_hu * bowl[:, :, None], dtype=vol.dtype)
    if not mask.any():
        return vol.copy()
    distance = distance_transform_edt(mask)
    peak = distance.max()
    if peak == 0:
        return vol.copy()
    out = vol.copy()
    out[mask] -= strength_hu * distance[mask] / peak
    return out


def expand_mask(mask, percent = 5):
    """Expand a 3D mask; expansion is clipped at array boundaries."""
    mask = np.asarray(mask, dtype=bool)

    if mask.ndim != 3:
        raise ValueError("mask must be a 3D array")
    if not np.isfinite(percent) or percent < 0:
        raise ValueError("percent must be finite and non-negative")

    if percent == 0 or not mask.any():
        return mask.copy()

    radii = []
    for axis in range(3):
        # Find extent without allocating coordinates for every foreground voxel.
        projection = mask.any(axis=tuple(i for i in range(3) if i != axis))
        indices = np.flatnonzero(projection)
        extent = indices[-1] - indices[0] + 1
        radius = int(np.ceil(extent * percent / 100))
        radii.append(min(radius, mask.shape[axis] - 1))

    return maximum_filter(
        mask,
        size=tuple(2 * r + 1 for r in radii),
        mode="constant",
        cval=0,
    )


def save_perturbation_visualizations(
    image,
    mask,
    output_dir,
    *,
    seed=0,
    report_id=None,
    window=(-1000, 400),
    experiments=None,
):
    """Save clean previews and original/perturbed/difference comparisons.

    The default experiment list and parameters come from ``src.bench.run_masked_vqa``.
    Pass ``experiments`` to render only a selected subset.
    The output directory is created if needed, and matching PNGs are replaced
    when this function is run again. Each experiment gets a clean image named
    after the experiment and a ``*_comparison.png`` triptych. A combined
    differences-only montage is also saved, with mask-only changes excluded.
    ``anatomy_perturbation`` and ``background_masking`` comparisons show the full slice;
    other ROI-local comparisons are cropped around the ROI.
    """
    from src.bench.run_masked_vqa import (
        CONFIGURABLE_EXPERIMENT_NAMES,
        _stable_experiment_seed,
        perturbation_requires_roi,
        perturb_volume,
    )
    from tqdm.auto import tqdm

    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 3 or mask.shape != image.shape:
        raise ValueError("image and mask must be same-shaped 3-D arrays")
    roi_slices = np.flatnonzero(mask.any(axis=(0, 1)))
    slice_index = (
        int(roi_slices[len(roi_slices) // 2])
        if roi_slices.size
        else image.shape[2] // 2
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    difference_groups = {
        "ROI-focused": [],
        "Visible-background": [],
        "Full-image": [],
    }
    mask_operations = {"anatomy_masking", "background_masking", "blank_image"}
    original_slice = np.asarray(image[:, :, slice_index]).T
    mask_slice = np.asarray(mask[:, :, slice_index], dtype=bool).T
    if mask_slice.any():
        y_coords, x_coords = np.where(mask_slice)
        pad = max(
            12,
            int(0.12 * max(np.ptp(y_coords) + 1, np.ptp(x_coords) + 1)),
        )
        roi_bounds = (
            slice(
                max(0, y_coords.min() - pad),
                min(mask_slice.shape[0], y_coords.max() + pad + 1),
            ),
            slice(
                max(0, x_coords.min() - pad),
                min(mask_slice.shape[1], x_coords.max() + pad + 1),
            ),
        )
    else:
        roi_bounds = (slice(None), slice(None))

    for experiment in tqdm(
        CONFIGURABLE_EXPERIMENT_NAMES if experiments is None else experiments,
        desc="Saving perturbation previews",
        unit="experiment",
    ):
        experiment_seed = _stable_experiment_seed(seed, report_id, experiment)
        perturbed = perturb_volume(
            image, mask, experiment, seed=experiment_seed
        )
        axial_slice = np.asarray(perturbed[:, :, slice_index]).T
        masked_baseline = image
        for step in experiment.split(","):
            if step in mask_operations:
                masked_baseline = perturb_volume(
                    masked_baseline,
                    mask,
                    step,
                    seed=experiment_seed,
                )
        baseline_slice = np.asarray(masked_baseline[:, :, slice_index]).T
        difference_slice = axial_slice - baseline_slice

        figure = plt.figure(figsize=(8, 8), frameon=False)
        axes = figure.add_axes((0, 0, 1, 1))
        axes.imshow(
            axial_slice,
            cmap="gray",
            vmin=window[0],
            vmax=window[1],
            origin="upper",
            interpolation="nearest",
        )
        axes.set_axis_off()
        output_path = output_dir / f"{experiment}.png"
        figure.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close(figure)
        saved_paths.append(output_path)

        experiment_steps = set(experiment.split(","))
        uses_roi_mask = bool(
            experiment_steps & {"anatomy_masking", "background_masking", "anatomy_perturbation"}
        )
        has_added_perturbation = any(
            step not in mask_operations | {"no_mask", "anatomy_perturbation"} for step in experiment_steps
        )
        is_visible_background_effect = (
            has_added_perturbation and "anatomy_masking" in experiment_steps
        )
        is_roi_local = (
            has_added_perturbation
            and not is_visible_background_effect
            and perturbation_requires_roi(experiment)
        )
        bounds = (
            roi_bounds
            if (
                mask_slice.any()
                and is_roi_local
                and not experiment_steps & {"anatomy_perturbation", "background_masking"}
            )
            else (slice(None), slice(None))
        )
        original_panel = original_slice[bounds]
        perturbed_panel = axial_slice[bounds]
        difference_panel = difference_slice[bounds]
        mask_panel = mask_slice[bounds]
        difference_limit = max(
            float(np.nanpercentile(np.abs(difference_panel), 99.8)), 1.0
        )
        if has_added_perturbation:
            if is_visible_background_effect and mask_slice.any():
                effect_region = ~mask_slice
            elif is_roi_local and mask_slice.any():
                effect_region = mask_slice
            else:
                effect_region = np.ones(mask_slice.shape, dtype=bool)
            effect_values = difference_slice[effect_region]
            difference_limit = max(
                float(np.nanpercentile(np.abs(effect_values), 99.8)), 1.0
            )
            if is_visible_background_effect:
                group_name = "Visible-background"
            elif is_roi_local:
                group_name = "ROI-focused"
            else:
                group_name = "Full-image"
            difference_groups[group_name].append(
                (experiment, difference_slice.copy(), difference_limit, uses_roi_mask)
            )
        comparison, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        difference_title = (
            f"Added perturbation (±{difference_limit:.0f})"
            if has_added_perturbation
            else "No added perturbation"
        )
        panel_titles = (
            "Original",
            experiment,
            difference_title,
        )
        for panel_index, (axis, panel, title) in enumerate(
            zip(
                axes,
                (original_panel, perturbed_panel, difference_panel),
                panel_titles,
            )
        ):
            if panel_index == 2:
                axis.imshow(
                    panel,
                    cmap="coolwarm",
                    vmin=-difference_limit,
                    vmax=difference_limit,
                    origin="upper",
                    interpolation="nearest",
                )
            else:
                axis.imshow(
                    panel,
                    cmap="gray",
                    vmin=window[0],
                    vmax=window[1],
                    origin="upper",
                    interpolation="nearest",
                )
            if uses_roi_mask and mask_panel.any() and not mask_panel.all():
                axis.contour(
                    mask_panel,
                    levels=[0.5],
                    colors="black" if panel_index == 2 else "red",
                    linewidths=0.8,
                )
            axis.set_title(title)
            axis.set_axis_off()
        comparison_path = output_dir / f"{experiment}_comparison.png"
        comparison.savefig(comparison_path, dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close(comparison)
        saved_paths.append(comparison_path)

    populated_groups = [
        (name, entries)
        for name, entries in difference_groups.items()
        if entries
    ]
    if populated_groups:
        group_rows = [int(np.ceil((len(entries) + 1) / 3)) for _, entries in populated_groups]
        height_ratios = []
        for rows in group_rows:
            height_ratios.append(0.4)
            height_ratios.extend([2.5] * rows)
        differences_fig = plt.figure(
            figsize=(15, 4.5 * sum(group_rows) + 1.0 * len(populated_groups)),
            constrained_layout=True,
        )
        differences_grid = differences_fig.add_gridspec(
            len(height_ratios),
            3,
            height_ratios=height_ratios,
        )
        row = 0
        for group_index, (group_name, entries) in enumerate(populated_groups):
            heading = differences_fig.add_subplot(differences_grid[row, :])
            heading.set_title(
                f"{group_name.upper()} SIGNED PERTURBATION DIFFERENCES",
                fontweight="bold",
            )
            heading.axis("off")
            row += 1
            cells = []
            for _ in range(group_rows[group_index]):
                for column in range(3):
                    cells.append(differences_fig.add_subplot(differences_grid[row, column]))
                row += 1
            cells[0].text(
                0.5,
                0.5,
                "Added perturbation only\n(masking effect excluded)",
                ha="center",
                va="center",
            )
            cells[0].axis("off")
            for axis, (experiment, delta, limit, uses_roi_mask) in zip(cells[1:], entries):
                axis.imshow(
                    delta,
                    cmap="coolwarm",
                    vmin=-limit,
                    vmax=limit,
                    origin="upper",
                )
                axis.set_title(f"{experiment} — Δ ±{limit:.0f} HU", fontsize=8)
                if uses_roi_mask and mask_slice.any() and not mask_slice.all():
                    axis.contour(
                        mask_slice,
                        levels=[0.5],
                        colors="black",
                        linewidths=0.6,
                    )
                axis.set_axis_off()
            for axis in cells[1 + len(entries):]:
                axis.set_axis_off()
        differences_fig.suptitle(
            "Perturbation-only differences (compared with the mask-only image)",
            fontsize=15,
        )
        differences_path = output_dir / "perturbations_preview_differences.png"
        differences_fig.savefig(
            differences_path,
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(differences_fig)
        saved_paths.append(differences_path)
    return saved_paths


def main():
    from src.bench.run_masked_vqa import EXPERIMENT_GROUPS

    parser = argparse.ArgumentParser(
        prog="probe",
        description="Preview PROBE (PeRturbing anatOmy-Based Evidence) visual interventions on a CT volume."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help=f"Input CT NIfTI path (default: {DEFAULT_IMAGE_PATH})",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT_MASK_PATH,
        help=f"Target anatomy mask NIfTI path (default: {DEFAULT_MASK_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perturbation_visualizations"),
        help="Directory for the PNGs (default: ./perturbation_visualizations)",
    )
    parser.add_argument(
        "--experiment-group",
        choices=tuple(EXPERIMENT_GROUPS),
        help="Render only this experiment group (default: all configured settings)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report-id",
        help="Optional ID used to make each experiment's random seed reproducible",
    )
    parser.add_argument(
        "--window",
        type=float,
        nargs=2,
        default=(-1000, 400),
        metavar=("MIN_HU", "MAX_HU"),
        help="Display window in HU (default: -1000 400)",
    )
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"CT image not found: {args.image}")
    if not args.mask.is_file():
        parser.error(f"Anatomy mask not found: {args.mask}")

    image = nib.load(str(args.image)).get_fdata(dtype=np.float32)
    mask = nib.load(str(args.mask)).get_fdata(dtype=np.float32) > 0
    report_id = args.report_id or args.image.name.removesuffix(".nii.gz").removesuffix(".nii")
    paths = save_perturbation_visualizations(
        image,
        mask,
        args.output_dir,
        seed=args.seed,
        report_id=report_id,
        window=args.window,
        experiments=EXPERIMENT_GROUPS[args.experiment_group] if args.experiment_group else None,
    )
    print(f"Saved {len(paths)} preview images to {args.output_dir.resolve()}")
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()
