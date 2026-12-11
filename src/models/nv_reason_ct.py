"""NV-Reason-CT adapter for 3D CT volumes and text prompts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ._paths import model_storage
from ._volume import temporary_nifti, validate_volume


class NVReasonCTModel:
    """Run NVIDIA NV-Reason-CT on a NumPy volume or NIfTI path."""

    def __init__(self, model_name: str = "nvidia/NV-Reason-CT",
                 weights_dir: str | Path = model_storage("nv_reason_ct"),
                 device: str = "cuda", dtype: Any = None,
                 attn_implementation: str = "sdpa") -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        hf_root = self.weights_dir / "huggingface"
        cache_paths = {
            "HF_HOME": hf_root,
            "HF_HUB_CACHE": hf_root / "hub",
            "HUGGINGFACE_HUB_CACHE": hf_root / "hub",
            "HF_XET_CACHE": hf_root / "xet",
            "HF_ASSETS_CACHE": hf_root / "assets",
            "HF_DATASETS_CACHE": hf_root / "datasets",
            "HF_MODULES_CACHE": hf_root / "modules",
            "TRANSFORMERS_CACHE": hf_root / "transformers",
            "TORCH_HOME": self.weights_dir / "torch",
            "TORCH_EXTENSIONS_DIR": self.weights_dir / "torch_extensions",
            "XDG_CACHE_HOME": self.weights_dir / ".cache",
            "MPLCONFIGDIR": self.weights_dir / "matplotlib",
            "PIP_CACHE_DIR": self.weights_dir / "pip-cache",
            "TMPDIR": self.weights_dir / "tmp",
            "TEMP": self.weights_dir / "tmp",
            "TMP": self.weights_dir / "tmp",
            "WANDB_DIR": self.weights_dir / "wandb",
            "WANDB_CACHE_DIR": self.weights_dir / "wandb_cache",
            "WANDB_CONFIG_DIR": self.weights_dir / "wandb_config",
        }
        for variable, path in cache_paths.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not Path(model_name).expanduser().is_dir():
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=model_name, local_dir=str(self.weights_dir),
                              cache_dir=str(hf_root / "hub"))
            model_path = str(self.weights_dir)
        else:
            model_path = str(Path(model_name).expanduser())

        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if dtype is None else dtype
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True,
            cache_dir=str(hf_root / "transformers"),
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=self.dtype,
            attn_implementation=attn_implementation,
            device_map="auto" if self.device == "cuda" else self.device,
            cache_dir=str(hf_root / "transformers"),
        ).eval()

    def inference(self, volume: np.ndarray | str | Path, prompt: str, *,
                  anatomy_region: str | None = "chest", enable_thinking: bool = True,
                  max_new_tokens: int = 2048) -> dict[str, str]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if anatomy_region not in (None, "chest", "abdomen"):
            raise ValueError("anatomy_region must be 'chest', 'abdomen', or None")

        def generate(ct_path: str | Path) -> str:
            import torch

            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": prompt.strip()},
            ]}]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            inputs = self.processor(
                text=text, images3d=[str(ct_path)], anatomy_region=anatomy_region,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, use_cache=True,
                )
            new_tokens = generated[:, inputs.input_ids.shape[1]:]
            return self.processor.batch_decode(
                new_tokens, skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

        if isinstance(volume, (str, Path)):
            path = Path(volume).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            response = generate(path)
        else:
            array = validate_volume(volume)
            with temporary_nifti(array, self.weights_dir / "tmp") as path:
                response = generate(path)
        return {"response": response}

NVReasonCT = NVReasonCTModel
__all__ = ["NVReasonCTModel", "NVReasonCT"]
