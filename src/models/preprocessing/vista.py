"""VISTA3D workflow guard for masked CT volumes with no positive foreground."""
from __future__ import annotations

import json
from pathlib import Path


def nonempty_foreground(image):
    """Use MONAI's positive foreground, or retain the volume if it is empty.

    This selector only controls the crop bounds; it never changes voxel values.
    Both NumPy arrays and Torch/MetaTensor inputs preserve their native type.
    """
    foreground = image > 0
    return foreground if bool(foreground.any()) else (foreground | True)


def create_vista_workflow(**kwargs):
    """Keep the bundle configuration, guarding only its default foreground crop."""
    from monai.bundle import create_workflow

    config = json.loads(Path(kwargs["config_file"]).read_text())
    guarded = False
    for index, transform in enumerate(config.get("preprocessing_transforms", [])):
        if transform.get("_target_") in {"CropForegroundd", "CropForegroundD", "CropForegroundDict"}:
            if "select_fn" in transform:
                raise ValueError("VISTA3D crop has a custom selector; refusing to replace it")
            key = f"preprocessing_transforms#{index}#select_fn"
            if key in kwargs:
                raise ValueError("VISTA3D crop selector already overridden")
            kwargs[key] = nonempty_foreground
            guarded = True
    if not guarded:
        raise ValueError("VISTA3D bundle has no recognized foreground crop")
    return create_workflow(**kwargs)
