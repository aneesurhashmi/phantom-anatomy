"""Small Phantom Anatomy adapter around the public ``merlin-vlm`` package API.

Merlin is not a free-form CT chat model like CT-CHAT.  Its supported
generative task is radiology-report generation, so ``inference`` exposes the
same ``NIfTI + text -> {response: ...}`` shape while delegating volume
preprocessing, checkpoint loading, and generation to Merlin itself.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Union
import numpy as np

from ._volume import temporary_nifti
from ._paths import model_storage


PathLike = Union[str, Path]


def _import_merlin_dependencies():
    """Import the installed Merlin package, not this adapter module.

    This file is also named ``merlin.py``. When it is executed directly from
    ``src/models``, that directory is first on ``sys.path`` and can shadow the
    installed ``merlin-vlm`` package.
    """
    adapter_dir = Path(__file__).resolve().parent
    original_path = list(sys.path)
    sys.path[:] = [
        entry for entry in sys.path
        if Path(entry or os.curdir).resolve() != adapter_dir
    ]
    try:
        import torch
        from merlin import Merlin
        from merlin.data import DataLoader
        import merlin.models.load as merlin_load
    finally:
        sys.path[:] = original_path
    return torch, Merlin, DataLoader, merlin_load


def _cache_compatible_dataloader(base_loader):
    """Retry Merlin samples whose persistent MetaTensor cache is stale.

    Merlin's cache stores MONAI MetaTensors as pickle files. MONAI upgrades
    can remove metadata enum members, making an old cache entry fail during
    ``torch.load`` even though the source NIfTI is valid. Keep this recovery
    in the adapter so it also works when Merlin is installed separately.
    """

    class CacheCompatibleDataLoader(base_loader):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            dataset = self.dataset
            original_cachecheck = dataset._cachecheck

            def cachecheck(item_transformed):
                try:
                    return original_cachecheck(item_transformed)
                except ValueError as exc:
                    # Limit recovery to the MONAI enum incompatibility seen
                    # in persisted MetaTensor entries; propagate unrelated
                    # data and preprocessing errors unchanged.
                    if "is not a valid MetaKeys" not in str(exc):
                        raise
                    image_data = {"image": item_transformed.get("image")}
                    digest = dataset.hash_func(image_data).decode("utf-8")
                    hashfile = dataset.cache_dir / f"{digest}.pt"
                    try:
                        hashfile.unlink()
                    except FileNotFoundError:
                        pass
                    # With the invalid entry gone, Merlin transforms the
                    # current source volume and writes a cache in this
                    # environment's format.
                    return original_cachecheck(item_transformed)

            dataset._cachecheck = cachecheck

    return CacheCompatibleDataLoader


class MerlinModel:
    """Generate a Merlin radiology report for a NIfTI volume."""

    def __init__(
        self,
        device: str = "cuda",
        weights_dir: PathLike = model_storage("merlin"),
        cache_dir: PathLike | None = None,
        batch_size: int = 1,
        num_workers: int = 0,
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        # Keep all persistent model and library caches beside the model
        # weights. Set these unconditionally because an inherited shell
        # configuration must not redirect downloads elsewhere.
        cache_root = self.weights_dir / "huggingface"
        os.environ["HF_HOME"] = str(cache_root)
        os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root / "hub")
        os.environ["HF_XET_CACHE"] = str(cache_root / "xet")
        os.environ["HF_ASSETS_CACHE"] = str(cache_root / "assets")
        os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")
        os.environ["TRANSFORMERS_CACHE"] = str(cache_root / "transformers")
        os.environ["TORCH_HOME"] = str(self.weights_dir / "torch")
        os.environ["XDG_CACHE_HOME"] = str(self.weights_dir / ".cache")
        os.environ["MPLCONFIGDIR"] = str(self.weights_dir / "matplotlib")

        try:
            torch, Merlin, DataLoader, merlin_load = _import_merlin_dependencies()
        except ImportError as exc:
            raise ImportError(
                "MerlinModel requires the merlin-vlm package. Install it with "
                "`pip install merlin-vlm`."
            ) from exc

        if batch_size != 1:
            raise ValueError("MerlinModel.inference currently requires batch_size=1")

        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else self.weights_dir / "data_cache"
        self.num_workers = num_workers
        self._DataLoader = _cache_compatible_dataloader(DataLoader)

        # The upstream package does not expose a checkpoint directory
        # argument. Redirect its package-relative directory before the model
        # constructor performs its first download. Never silently fall back to
        # the package/default location.
        package_checkpoints = Path(merlin_load.__file__).resolve().parent / "checkpoints"
        if package_checkpoints.exists() and not package_checkpoints.is_symlink():
            raise RuntimeError(
                f"Merlin checkpoint directory already exists at {package_checkpoints}. "
                "Remove it or replace it with a symlink to the configured weights_dir."
            )
        if not package_checkpoints.exists():
            package_checkpoints.symlink_to(self.weights_dir, target_is_directory=True)

        previous_cwd = Path.cwd()
        try:
            os.chdir(self.weights_dir)
            self.model = Merlin(RadiologyReport=True)
        finally:
            os.chdir(previous_cwd)
        self.model.eval()
        self.model.to(self.device)

    def inference(
        self,
        volume: np.ndarray | PathLike,
        prompt: str,
        *,
        affine: np.ndarray | None = None,
        header: Any | None = None,
        append_delimiter: bool = True,
        max_new_tokens: int = 128,
    ) -> dict[str, str]:
        """Generate a report using ``prompt`` as Merlin's report prefix.

        Merlin's report model expects a prefix such as ``"Generate a
        radiology report for lower thorax###\n"``. The supplied text is
        passed through unchanged when it already ends in ``###``; otherwise
        the delimiter is appended as required by Merlin's demo.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if isinstance(volume, (str, Path)):
            if affine is not None or header is not None:
                raise ValueError("affine/header are only valid with a NumPy volume")
            # CT-RATE volumes in the Hugging Face cache are symlinks whose
            # targets are extensionless content-addressed blobs. Preserve the
            # visible .nii/.nii.gz path so MONAI can select its NIfTI reader.
            path = Path(os.path.abspath(Path(volume).expanduser()))
            if not path.is_file():
                raise FileNotFoundError(f"NIfTI file does not exist: {path}")
            return self._inference_path(
                [{"image": str(path)}], prompt, append_delimiter, max_new_tokens
            )
        if affine is None or header is None:
            raise ValueError("NumPy volume input requires both affine and header metadata")
        with temporary_nifti(volume, self.weights_dir / "tmp",
                             affine=affine, header=header) as path:
            return self._inference_path(
                [{"image": str(path)}], prompt, append_delimiter, max_new_tokens
            )

    def _inference_path(
        self,
        datalist: list[dict[str, str]],
        prompt: str,
        append_delimiter: bool,
        max_new_tokens: int,
    ) -> dict[str, str]:
        loader_kwargs: dict[str, Any] = {
            "datalist": datalist,
            "batchsize": 1,
            "shuffle": False,
            "num_workers": self.num_workers,
        }
        loader_kwargs["cache_dir"] = str(self.cache_dir)

        prefix = prompt.strip()
        if append_delimiter and not prefix.endswith("###"):
            prefix += "###\n"

        responses: list[str] = []
        for batch in self._DataLoader(**loader_kwargs):
            images = batch["image"].to(self.device)
            responses.extend(
                self.model.generate(
                    images,
                    [prefix] * len(images),
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.2,
                    max_new_tokens=max_new_tokens,
                )
            )
            break

        if not responses:
            raise RuntimeError("Merlin returned no report")
        # Merlin may emit its training delimiter and EOS text literally even
        # when the benchmark prompt does not contain a delimiter.
        response = responses[0].split("###", 1)[0].removesuffix("</s>").strip()
        return {"response": response}

Merlin = MerlinModel

__all__ = ["MerlinModel", "Merlin"]
