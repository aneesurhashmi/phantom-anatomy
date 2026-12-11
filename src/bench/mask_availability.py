"""Check supplemental experiment masks before selecting a shared QA cohort."""

from pathlib import Path

import nibabel as nib
import numpy as np


class MaskAvailability:
    """Cache foreground checks for the duration of one cohort build."""

    def __init__(self, mask_root, image_root):
        self.mask_root = Path(mask_root).expanduser()
        self.image_root = Path(image_root).expanduser()
        if not self.mask_root.is_dir():
            raise FileNotFoundError(f"Mask root not found: {self.mask_root}")
        self._available = {}
        self._case_dirs = {}

    def case_dir(self, report_id):
        from src.bench.run_masked_vqa import _report_id_paths, resolve_mask_paths

        if report_id not in self._case_dirs:
            _, relative = _report_id_paths(str(report_id), self.image_root)
            self._case_dirs[report_id] = resolve_mask_paths(
                relative, "_placeholder", self.mask_root,
            )[0].parent.parent
        return self._case_dirs[report_id]

    def available(self, path):
        path = Path(path)
        if path not in self._available:
            self._available[path] = path.is_file() and bool(
                np.any(np.asanyarray(nib.load(str(path)).dataobj) > 0)
            )
        return self._available[path]
