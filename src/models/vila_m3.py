"""VILA-M3 adapter using the untouched VISTA3D + VILA inference path."""
from __future__ import annotations

import sys
import os
import gc
import tempfile
from pathlib import Path
from typing import Any, Sequence
import numpy as np

from ._paths import MODEL_SPECS_ROOT, model_storage
from ._prompt import prepend_instruction
from ._volume import temporary_nifti
from .preprocessing.slices import select_slice_indices


class VILAM3Model:
    """Run the benchmark's VISTA3D expert followed by VILA-M3 generation.

    A NIfTI path is preferred because VISTA3D uses image metadata. NumPy input
    requires source affine and header metadata for its temporary NIfTI.
    """

    def __init__(self, model_path: str = "MONAI/Llama3-VILA-M3-8B",
                 device: str = "cuda", cache_dir: str | Path | None = None) -> None:
        self.model_path = model_path
        self.device = device
        self.model_dir = model_storage("vila-m3")
        self.cache_dir = Path(cache_dir or self.model_dir / "cache").expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # The bundled VISTA3D expert hard-codes its MONAI bundle below
        # ``~/.cache/torch/hub/bundle``. Keep that path inside model storage.
        os.environ["HOME"] = str(self.model_dir)
        hf_root = self.model_dir / "huggingface"
        for variable, path in {
            "HF_HOME": hf_root,
            "HF_HUB_CACHE": hf_root / "hub",
            "HUGGINGFACE_HUB_CACHE": hf_root / "hub",
            "HF_MODULES_CACHE": hf_root / "modules",
            "HF_XET_CACHE": hf_root / "xet",
            "HF_ASSETS_CACHE": hf_root / "assets",
            "TRANSFORMERS_CACHE": hf_root / "transformers",
            "TORCH_HOME": self.model_dir / "torch",
            "XDG_CACHE_HOME": self.model_dir / ".cache",
        }.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)
        # DeepSpeed/Triton otherwise defaults to ~/.triton, which is both
        # outside the model repository and commonly an NFS location on HPC.
        triton_cache = self.model_dir / "triton"
        triton_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TRITON_CACHE_DIR", str(triton_cache))
        # VILA-M3 inference does not build DeepSpeed CUDA extensions at
        # import time; prevent the import-time CUDA_HOME probe on compute
        # nodes where only the CUDA runtime is exposed.
        os.environ["DS_BUILD_OPS"] = "0"
        os.environ.setdefault("WANDB_DIR", str(self.model_dir / "wandb"))
        os.environ.setdefault("WANDB_CACHE_DIR", str(self.model_dir / "wandb_cache"))
        os.environ.setdefault("WANDB_CONFIG_DIR", str(self.model_dir / "wandb_config"))
        for path in (self.model_dir / "wandb", self.model_dir / "wandb_cache",
                     self.model_dir / "wandb_config"):
            path.mkdir(parents=True, exist_ok=True)
        configured_cuda_home = Path(os.environ.get("CUDA_HOME", "/nonexistent"))
        if not (configured_cuda_home / "bin" / "nvcc").is_file():
            cuda_candidates = (
                Path("/usr/local/cuda"),
                Path("/usr/local/cuda-12.1"),
            )
            for cuda_home in cuda_candidates:
                if (cuda_home / "bin" / "nvcc").is_file():
                    os.environ["CUDA_HOME"] = str(cuda_home)
                    os.environ["CUDA_PATH"] = str(cuda_home)
                    os.environ["PATH"] = f"{cuda_home / 'bin'}:{os.environ.get('PATH', '')}"
                    os.environ["LD_LIBRARY_PATH"] = (
                        f"{cuda_home / 'lib64'}:{os.environ.get('LD_LIBRARY_PATH', '')}"
                    )
                    break
        repo = MODEL_SPECS_ROOT / "vila-m3" / "repo"
        demo = repo / "m3" / "demo"
        sys.path.insert(0, str(repo))
        sys.path.insert(0, str(demo))
        from experts import expert_monai_vista3d
        from .preprocessing.vista import create_vista_workflow

        # Keep the upstream expert, with a guard for its empty foreground crop.
        expert_monai_vista3d.create_workflow = create_vista_workflow
        import gradio_m3
        self.expert = expert_monai_vista3d.ExpertVista3D()
        # M3Generator's "huggingface" mode always calls snapshot_download,
        # even when model_path is already a local snapshot. Select its local
        # mode explicitly so offline benchmark runs never contact the Hub.
        source = "local" if Path(model_path).expanduser().is_dir() else "huggingface"
        self.generator = gradio_m3.M3Generator(source=source, model_path=model_path,
                                                conv_mode="llama_3")
        self._gradio = gradio_m3

    @staticmethod
    def _release_inference_memory() -> None:
        """Collect temporary MONAI and generation tensors between questions.

        The VISTA3D workflow is constructed per request and MONAI/Ignite can
        leave reference cycles holding its CUDA tensors after ``run`` exits.
        Those allocations accumulate over thousands of benchmark questions
        and eventually make the inverse spacing transform run out of memory.
        """
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def inference(self, volume: np.ndarray | str | Path, prompt: str,
                  *, affine: np.ndarray | None = None, header: Any | None = None,
                  slice_index: int | None = None,
                  slice_indices: Sequence[int] | None = None,
                  max_new_tokens: int = 256,
                  temperature: float = 0.2, top_p: float = 0.9,
                  prompt_prefix: str | None = None) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        # Preserve the visible NIfTI suffix when the CT-RATE path is a
        # Hugging Face cache symlink to an extensionless blob.
        source = (Path(os.path.abspath(Path(volume).expanduser()))
                  if isinstance(volume, (str, Path)) else None)
        if source is not None and (affine is not None or header is not None):
            raise ValueError("affine/header are only valid with a NumPy volume")
        if source is None and (affine is None or header is None):
            raise ValueError("NumPy volume input requires both affine and header metadata")
        context = (temporary_nifti(volume, model_storage("vila-m3") / "tmp",
                                   affine=affine, header=header)
                   if source is None else None)
        workspace = None
        try:
            path = source if source is not None else context.__enter__()
            import nibabel as nib
            ct_image = nib.load(str(path))
            image_data = np.asarray(ct_image.dataobj)
            depth = int(image_data.shape[2])
            if slice_indices is not None:
                eligible = select_slice_indices(depth, depth, slice_indices)
                index = eligible[len(eligible) // 2]
            else:
                index = depth // 2 if slice_index is None else slice_index
            # The upstream expert writes a fixed segmentation.nii.gz filename.
            # Isolate every request, including concurrent runs.
            workspace = tempfile.TemporaryDirectory(prefix="inference_", dir=self.cache_dir)
            case_dir = Path(workspace.name)
            from experts.utils import get_slice_filenames
            slice_image = case_dir / get_slice_filenames(str(path), index)
            seg_image: str | None
            if np.ptp(image_data) == 0:
                # The blank-image (blank_image) full_mask perturbation intentionally makes the CT
                # constant. Preserve the existing constant-input handling and
                # let VILA answer from the (constant) masked CT slice itself.
                from PIL import Image

                ct_slice = image_data[:, :, index].astype(np.float32)
                ct_slice = np.clip((ct_slice + 150.0) / 400.0, 0.0, 1.0)
                Image.fromarray(np.round(ct_slice * 255).astype(np.uint8)).convert(
                    "RGB"
                ).save(slice_image)
                text_output = "VISTA3D segmentation skipped for constant-valued CT input."
                seg_image = None
            else:
                text_output, seg_image, _ = self.expert.run(
                    img_file=str(path), image_url="", input="<VISTA3D(everything)>",
                    output_dir=str(case_dir), slice_index=index, prompt="",
                )
            messages = [
                {"role": "user", "content": [{"type": "text", "text": f"<image> {prompt}"},
                                                    {"type": "image_path", "image_path": str(slice_image)}]},
            ]
            if seg_image is not None:
                messages.extend([
                    {"role": "expert", "content": [
                        {"type": "text", "text": text_output},
                        {"type": "image_path", "image_path": str(seg_image)},
                    ]},
                    {"role": "expert", "content": [
                        {"type": "text", "text": f"Use this result to respond to this prompt:\n{prompt}"}
                    ]},
                ])
            response = self.generator.generate_response(
                messages=self.generator.squash_expert_messages_into_user(messages),
                max_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                system_prompt=prepend_instruction(
                    "Answer the user's question concisely using the provided CT image. "
                    "Use the segmentation result if one is provided. "
                    "Return only the answer (no preamble, no reasoning steps, no extra text).",
                    prompt_prefix,
                ),
            )
            for token in ("<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
                          "<|end_header_id|>", "<|eot_id|>"):
                response = response.replace(token, "")
            return {"response": response.strip(), "expert_summary": text_output,
                    "segmentation": str(seg_image) if seg_image is not None else None,
                    "slice": str(slice_image),
                    "slice_indices": [index]}
        finally:
            try:
                if context is not None:
                    context.__exit__(*sys.exc_info())
            finally:
                try:
                    if workspace is not None:
                        workspace.cleanup()
                finally:
                    self._release_inference_memory()


VILA_M3 = VILAM3Model
__all__ = ["VILAM3Model", "VILA_M3"]



# unset CUDA_HOME
# module load cuda/12.4.0

# which nvcc
# export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(which nvcc)")")")"
# echo "$CUDA_HOME"
# ls "$CUDA_HOME/bin/nvcc"

# CUDA_VISIBLE_DEVICES=0 python ./test_mllms.py
