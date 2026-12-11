"""Common caller-facing volume validation and model-local temporary inputs."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np


def validate_volume(volume: np.ndarray) -> np.ndarray:
    """Return a contiguous float32 ``(D, H, W)`` volume."""
    if not isinstance(volume, np.ndarray):
        raise TypeError("volume must be a numpy.ndarray")
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume with shape (D,H,W), got {volume.shape}")
    if not np.issubdtype(volume.dtype, np.number):
        raise TypeError(f"volume must have a numeric dtype, got {volume.dtype}")
    result = np.asarray(volume, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("volume contains NaN or infinite values")
    return np.ascontiguousarray(result)


@contextmanager
def temporary_nifti(volume: np.ndarray, root: str | Path, *,
                    affine: np.ndarray | None = None,
                    header: object | None = None) -> Iterator[Path]:
    """Yield a temporary NIfTI, optionally preserving source geometry metadata.

    Public adapter arrays use (D, H, W), while NIfTI stores axes in (X, Y, Z)
    order. When source metadata is supplied, transpose back to NIfTI axis order
    before pairing the voxels with the source affine and header.
    """
    import nibabel as nib

    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="input_", suffix=".nii.gz", dir=root)
    os.close(fd)
    path = Path(name)
    try:
        array = validate_volume(volume)
        if (affine is None) != (header is None):
            raise ValueError("affine and header must be provided together")
        if affine is None:
            image = nib.Nifti1Image(array, np.eye(4))
        else:
            affine_array = np.asarray(affine, dtype=np.float64)
            if affine_array.shape != (4, 4):
                raise ValueError(f"affine must have shape (4, 4), got {affine_array.shape}")
            nifti_array = np.transpose(array, (2, 1, 0))
            copied_header = header.copy()
            copied_header.set_data_dtype(np.float32)
            image = nib.Nifti1Image(nifti_array, affine_array, header=copied_header)
        nib.save(image, str(path))
        yield path
    finally:
        path.unlink(missing_ok=True)
