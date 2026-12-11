"""Preprocessing shared by the benchmark-faithful 2-D VLM adapters.

Volumes passed to these functions are already in ``(Z, Y, X)`` order. This is
the order produced by the benchmark NIfTI loaders after transposing nibabel's
``(X, Y, Z)`` arrays.
"""
from __future__ import annotations

from typing import Iterable
import numpy as np

MEDGEMMA_WINDOWS = ((-1225, 1025), (-135, 215), (0, 80))
LINGSHU_WINDOWS = ((-1024, 1024), (-135, 215), (0, 80))


def sample_uniform_indices(n_slices: int, num_samples: int) -> list[int]:
    if num_samples <= 0:
        return []
    if n_slices <= num_samples:
        return list(range(n_slices))
    return [int(round(i)) for i in np.linspace(0, n_slices - 1, num_samples)]


def select_slice_indices(
    n_slices: int,
    num_samples: int,
    slice_indices: Iterable[int] | None = None,
    *,
    expand_adjacent: bool = False,
) -> list[int]:
    """Select uniformly from supplied eligible slices, or from the full volume.

    ``slice_indices`` use the same slice axis as ``sample_uniform_indices``.
    When there are more eligible slices than the model can consume, sampling
    remains distributed across their full range. With ``expand_adjacent=True``,
    a small eligible set is augmented by its nearest neighboring slices until
    the requested count is reached or the volume is exhausted.
    """
    if slice_indices is None:
        return sample_uniform_indices(n_slices, num_samples)

    eligible = sorted({int(index) for index in slice_indices})
    if not eligible:
        raise ValueError("slice_indices must contain at least one index when provided")
    if eligible[0] < 0 or eligible[-1] >= n_slices:
        raise ValueError(
            f"slice_indices must be between 0 and {n_slices - 1}, got {eligible}"
        )
    if num_samples <= 0:
        return []
    if len(eligible) > num_samples:
        selected = sample_uniform_indices(len(eligible), num_samples)
        return [eligible[index] for index in selected]
    if not expand_adjacent or len(eligible) == num_samples:
        return eligible

    target_count = min(num_samples, n_slices)
    selected = set(eligible)
    while len(selected) < target_count:
        next_index = min(
            (
                (min(abs(candidate - occupied) for occupied in selected), candidate)
                for candidate in range(n_slices)
                if candidate not in selected
            )
        )[1]
        selected.add(next_index)
    return sorted(selected)


def _window(slice_2d: np.ndarray, limits: tuple[int, int]) -> np.ndarray:
    lo, hi = limits
    x = np.clip(slice_2d, lo, hi).astype(np.float32)
    x = np.round((x - lo) / float(hi - lo) * 255.0).astype(np.uint8)
    return x


def make_windowed_rgb(slice_2d: np.ndarray, windows: Iterable[tuple[int, int]],
                      *, resize: int = 0, resize_longest: int = 0,
                      pad_square: bool = False) -> Image.Image:
    from PIL import Image
    rgb = np.stack([_window(slice_2d, w) for w in windows], axis=-1)
    image = Image.fromarray(rgb, mode="RGB")
    if resize > 0:
        image = image.resize((resize, resize), resample=Image.BILINEAR)
    elif resize_longest > 0:
        h, w = rgb.shape[:2]
        scale = resize_longest / float(max(h, w))
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        image = image.resize((nw, nh), resample=Image.BILINEAR)
        if pad_square:
            canvas = Image.new("RGB", (resize_longest, resize_longest), (0, 0, 0))
            canvas.paste(image, ((resize_longest - nw) // 2, (resize_longest - nh) // 2))
            image = canvas
    return image
