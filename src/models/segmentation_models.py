"""Small, consistent inference wrappers for the installed segmentation models.

The wrappers intentionally use lazy imports/subprocesses so importing this
module does not require all three model environments to be active at once.
Each model is installed by ``src.segmentation.setup_models`` and can be constructed
with the same basic arguments::

    model = TotalSegmentatorModel(device="cuda")
    mask_path = model.predict("scan.nii.gz", "out/scan")

SAT and CADS should be run from their own environments.  TotalSegmentator can
be called either from its environment or by passing ``python_executable``.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence


from src.project_paths import SEGMENTATION_MODEL_ROOT


SEGMENTATION_ROOT = SEGMENTATION_MODEL_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAT_CT_LABELS_PATH = PROJECT_ROOT / "assets" / "sat_ct_labels.json"


def torchrun_master_port() -> str:
    """Choose a per-process rendezvous port so concurrent runs do not collide."""
    return str(29500 + os.getpid() % 20000)


def load_sat_ct_labels(path: str | Path = SAT_CT_LABELS_PATH) -> list[str]:
    """Load the documented SAT CT prompt vocabulary from an asset file."""
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        labels = json.load(handle)["labels"]
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError(f"Invalid SAT label asset: {path}")
    return labels


class SegmentationModel:
    """Common path/device configuration shared by all model wrappers."""

    def __init__(self, weights_dir: str | Path | None = None, device: str = "gpu",
                 python_executable: str | Path | None = None) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.device = device
        self.python_executable = str(python_executable) if python_executable else None

    def _executable(self, name: str) -> str:
        if self.python_executable and name == "python":
            return self.python_executable
        return name

    def _environment_executable(self, name: str) -> str:
        if self.python_executable:
            return str(Path(self.python_executable).parent / name)
        return name

    @staticmethod
    def _project_path(path: str | Path) -> Path:
        """Resolve relative user paths from the Phantom Anatomy repository root."""
        path = Path(path).expanduser()
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


class SATModel(SegmentationModel):
    """Text-prompted SAT inference wrapper.

    ``checkpoint`` and ``text_encoder_checkpoint`` are explicit because the
    SAT Hugging Face repository contains multiple model variants.
    """

    def __init__(self, checkpoint: str | Path, text_encoder_checkpoint: str | Path,
                 vision_backbone: str = "UNET-L", text_encoder: str = "ours",
                 source_dir: str | Path | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.text_encoder_checkpoint = Path(text_encoder_checkpoint).expanduser().resolve()
        self.vision_backbone = vision_backbone
        self.text_encoder = text_encoder
        self.source_dir = (Path(source_dir).expanduser().resolve() if source_dir
                           else SEGMENTATION_ROOT / "source" / "sat")
        self._cuda_verified = False

    def _require_cuda(self) -> None:
        """Fail before SAT startup unless its configured Python can use CUDA."""
        if self._cuda_verified:
            return
        probe = (
            "import torch; "
            "assert torch.cuda.is_available(), 'CUDA is not available to SAT Python'; "
            "device = torch.device('cuda:0'); "
            "torch.ones(1, device=device); torch.cuda.synchronize(device); "
            "print(f'SAT CUDA preflight passed: {torch.cuda.get_device_name(device)}', flush=True)"
        )
        subprocess.run([self._executable("python"), "-c", probe], check=True)
        self._cuda_verified = True

    def predict(self, image: str | Path, labels: Sequence[str] | str, output_dir: str | Path,
                dataset: str = "custom", modality: str = "ct", orientation_code: str = "RAS",
                max_queries: int | None = None, batchsize_3d: int = 2,
                num_workers: int = 4, pin_memory: bool = True) -> Path:
        if labels == "all":
            labels = load_sat_ct_labels()
        labels = list(labels)
        if not labels:
            raise ValueError("SAT requires at least one label prompt")
        self._require_cuda()
        output_dir = self._project_path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        input_path = self._project_path(image)
        temporary_image = None
        if not input_path.name.endswith((".nii", ".nii.gz")):
            # Hugging Face blob-cache files often have hash-only names. MONAI
            # needs a NIfTI suffix to select its NibabelReader.
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", prefix="sat_image_",
                                             dir=output_dir.parent, delete=False) as handle:
                temporary_image = Path(handle.name)
            temporary_image.unlink()
            temporary_image.symlink_to(input_path.resolve())
            image_path = temporary_image
        else:
            # Preserve a valid NIfTI suffix even when the input itself is a
            # symlink into a hash-only cache blob.
            image_path = input_path.absolute()
        # SAT copies the JSONL into ``rcd_dir`` itself. Keep the source file
        # outside that directory to avoid shutil.SameFileError.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", prefix="sat_input_",
                                         dir=output_dir.parent, delete=False) as handle:
            record = Path(handle.name).resolve()
            handle.write(json.dumps({"image": str(image_path), "label": list(labels),
                                     "dataset": dataset, "modality": modality,
                                     "orientation_code": orientation_code}) + "\n")
        command = [self._executable("python"), "-m", "torch.distributed.run", "--nproc_per_node=1",
                   "--master_port", torchrun_master_port(), "inference.py",
                   "--rcd_dir", str(output_dir), "--datasets_jsonl", str(record),
                   "--vision_backbone", self.vision_backbone, "--checkpoint", str(self.checkpoint),
                   "--text_encoder", self.text_encoder,
                   "--text_encoder_checkpoint", str(self.text_encoder_checkpoint),
                   "--batchsize_3d", str(batchsize_3d),
                   "--num_workers", str(num_workers),
                   "--pin_memory", str(pin_memory)]
        if max_queries is not None:
            command += ["--max_queries", str(max_queries)]
        cache = SEGMENTATION_ROOT / "cache" / "huggingface"
        encoder_snapshots = cache / "models--FremyCompany--BioLORD-2023-C" / "snapshots"
        encoder_paths = sorted(encoder_snapshots.glob("*/"))
        encoder_path = str(encoder_paths[-1]) if encoder_paths else "FremyCompany/BioLORD-2023-C"
        try:
            subprocess.run(command, cwd=self.source_dir, check=True, env={
                **os.environ,
                # SAT runs primarily on the GPU. Avoid each numerical library
                # creating a large CPU thread pool on shared HPC nodes.
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "HF_HOME": str(cache),
                # BioLORD was downloaded with this directory as cache_dir.
                "HF_HUB_CACHE": str(cache),
                "HF_HUB_OFFLINE": "1",
                "SAT_BIOLORD_CHECKPOINT": encoder_path,
            })
        finally:
            record.unlink(missing_ok=True)
            if temporary_image is not None:
                temporary_image.unlink(missing_ok=True)
        return output_dir

    def predict_batch(self, samples: Sequence[dict[str, Any]], output_dir: str | Path,
                      max_queries: int | None = None, batchsize_3d: int = 2,
                      num_workers: int = 4, pin_memory: bool = True) -> Path:
        """Run several SAT samples in one model process.

        Each sample must contain ``image`` and ``labels``; ``dataset``,
        ``modality`` and ``orientation_code`` are optional.
        """
        if not samples:
            raise ValueError("SAT batch inference requires at least one sample")
        self._require_cuda()
        output_dir = self._project_path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        # Keep links and the JSONL in a unique temporary directory. Batch jobs
        # share the same output parent, so fixed names here race in parallel.
        with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".sat_batch_") as staging_dir:
            temporary_root = Path(staging_dir)
            for sample in samples:
                image = self._project_path(sample["image"])
                # Give each sample a predictable temporary basename. The
                # runner uses ``sat_image_<index>`` to relocate SAT's outputs
                # back to the matching input scan, including inputs that
                # already have a NIfTI suffix.
                image_path = temporary_root / f"sat_image_{len(records)}.nii.gz"
                image_path.symlink_to(image.resolve())
                labels = sample["labels"]
                if labels == "all":
                    labels = load_sat_ct_labels()
                records.append({"image": str(image_path), "label": list(labels),
                                "dataset": sample.get("dataset", "custom"),
                                "modality": sample.get("modality", "ct"),
                                "orientation_code": sample.get("orientation_code", "RAS")})
            record = temporary_root / "sat_batch_input.jsonl"
            record.write_text("\n".join(json.dumps(item) for item in records) + "\n", encoding="utf-8")
            command = [self._executable("python"), "-m", "torch.distributed.run", "--nproc_per_node=1",
                       "--master_port", torchrun_master_port(), "inference.py",
                       "--rcd_dir", str(output_dir), "--datasets_jsonl", str(record),
                       "--vision_backbone", self.vision_backbone, "--checkpoint", str(self.checkpoint),
                       "--text_encoder", self.text_encoder, "--text_encoder_checkpoint",
                       str(self.text_encoder_checkpoint), "--batchsize_3d", str(batchsize_3d),
                       "--num_workers", str(num_workers), "--pin_memory", str(pin_memory)]
            if max_queries is not None:
                command += ["--max_queries", str(max_queries)]
            cache = SEGMENTATION_ROOT / "cache" / "huggingface"
            snapshots = sorted((cache / "models--FremyCompany--BioLORD-2023-C" / "snapshots").glob("*/"))
            subprocess.run(command, cwd=self.source_dir, check=True, env={
                **os.environ, "HF_HOME": str(cache), "HF_HUB_CACHE": str(cache),
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "HF_HUB_OFFLINE": "1",
                "SAT_BIOLORD_CHECKPOINT": str(snapshots[-1]) if snapshots else "FremyCompany/BioLORD-2023-C",
            })
        return output_dir


class TotalSegmentatorModel(SegmentationModel):
    """Wrapper around the official ``TotalSegmentator`` CLI."""

    def __init__(self, task: str = "total", source_dir: str | Path | None = None,
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.task = task
        self.source_dir = Path(source_dir) if source_dir else SEGMENTATION_ROOT / "source" / "totalsegmentator"

    def predict(self, image: str | Path, output_dir: str | Path, task: str | None = None,
                fast: bool = False, roi_subset: Sequence[str] | None = None,
                additional_args: Sequence[str] = ()) -> Path:
        # Preserve the visible .nii/.nii.gz suffix. CT-RATE files may be
        # symlinks into Hugging Face's extensionless blob cache; resolving the
        # symlink makes TotalSegmentator mistake a NIfTI file for a DICOM dir.
        image = Path(image).expanduser()
        image = (image if image.is_absolute() else PROJECT_ROOT / image).absolute()
        output_dir = self._project_path(output_dir)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        total_home = self.weights_dir or SEGMENTATION_ROOT / "models" / "totalsegmentator"
        if total_home.name != ".totalsegmentator":
            total_home = total_home / ".totalsegmentator"
        env = {**os.environ, "TOTALSEG_HOME_DIR": str(total_home)}
        command = [self._environment_executable("TotalSegmentator"), "-i", str(image), "-o", str(output_dir),
                   "-ta", task or self.task, "--device", self.device]
        if fast:
            command.append("--fast")
        if roi_subset:
            command += ["--roi_subset", *roi_subset]
        command += list(additional_args)
        subprocess.run(command, check=True, env=env)
        return output_dir


class CADSModel(SegmentationModel):
    """Wrapper around CADS's quick-start prediction script."""

    def __init__(self, license: str = "research", task: str = "all",
                 source_dir: str | Path | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if license not in {"reference", "research", "open"}:
            raise ValueError("license must be one of: reference, research, open")
        self.license = license
        self.task = task
        self.source_dir = Path(source_dir) if source_dir else SEGMENTATION_ROOT / "source" / "cads"

    def predict(self, image_dir: str | Path, output_dir: str | Path, task: str | None = None,
                cpu: bool | None = None, output_format: str = "parts") -> Path:
        """Run CADS with native task files or readable class/combined exports."""
        if output_format not in {"parts", "classes", "combined", "all"}:
            raise ValueError("output_format must be: parts, classes, combined, or all")
        # Do not call ``resolve()`` here. CT-RATE/Hugging Face files can be
        # symlinks to extensionless blob files; CADS uses the .nii/.nii.gz
        # suffix to distinguish a single image from an input directory.
        image_dir = Path(image_dir).expanduser()
        image_dir = (image_dir if image_dir.is_absolute() else PROJECT_ROOT / image_dir).absolute()
        output_dir = self._project_path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"CADS output directory: {output_dir}", flush=True)
        command = [self._executable("python"), str(self.source_dir / "cads" / "scripts" / "predict_images.py"),
                   "-in", str(image_dir), "-out", str(output_dir), "-task", task or self.task,
                   "-license", self.license]
        use_cpu = cpu if cpu is not None else self.device == "cpu"
        if use_cpu:
            command.append("--cpu")
        if output_format in {"classes", "all"}:
            command.append("--save-per-class")
        if output_format in {"combined", "all"}:
            command.append("--save-combined")
        weights_root = self.weights_dir or SEGMENTATION_ROOT / "models" / "cads"
        # Keep per-run preprocessing artifacts beside the requested output;
        # this path is writable even when shared project caches are read-only.
        temp_root = output_dir / ".cads_temp"
        temp_root.mkdir(parents=True, exist_ok=True)
        print("CADS command:", " ".join(command), flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True,
                       env={**os.environ,
                            "CADS_WEIGHTS_PATH": str(weights_root),
                            "CADS_TEMP_DIR": str(temp_root)})
        outputs = sorted(output_dir.rglob("*.nii.gz"))
        if not outputs:
            raise RuntimeError(f"CADS completed without writing NIfTI outputs to {output_dir}")
        print(f"CADS wrote {len(outputs)} NIfTI file(s) under {output_dir}", flush=True)
        return output_dir


__all__ = ["SegmentationModel", "SATModel", "TotalSegmentatorModel", "CADSModel",
           "SAT_CT_LABELS_PATH", "load_sat_ct_labels"]
