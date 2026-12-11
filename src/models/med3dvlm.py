"""Adapter for the local Med3DVLM implementation."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any, Union
import numpy as np

from ._volume import validate_volume
from ._paths import MODEL_SPECS_ROOT, model_storage

PathLike = Union[str, Path]


class Med3DVLMModel:
    """Run Med3DVLM on a NIfTI volume with a text question."""

    _upstream_dir = MODEL_SPECS_ROOT / "med3dvlm" / "repo"

    @staticmethod
    def _patch_local_remote_code(model_path: str) -> None:
        """Fix a syntax error in the published Med3DVLM remote module."""
        source = Path(model_path) / "modeling.py"
        if not source.is_file():
            return
        text = source.read_text()
        broken = 'k.split(keyword + ".")[2]'
        fixed = "k.split(keyword + '.')[2]"
        if broken in text:
            text = text.replace(broken, fixed)
        # The published custom generate() computes attention_mask but drops
        # it when delegating to Transformers, which is unsafe when pad == eos.
        dropped_mask = "super().generate(inputs_embeds=inputs_embeds, **kwargs)"
        keeps_mask = "super().generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)"
        if dropped_mask in text:
            text = text.replace(dropped_mask, keeps_mask)
        source.write_text(text)

    def __init__(self, model_name_or_path: PathLike = "MagicXin/Med3DVLM-Qwen-2.5-7B",
                 model_dir: PathLike = model_storage("med3dvlm"), device: str = "cuda",
                 dtype: Any = None, model_max_length: int = 512) -> None:
        model_dir = Path(model_dir).expanduser().resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
        cache_root = model_dir / "huggingface"
        for variable, path in {
            "HF_HOME": cache_root,
            "HF_HUB_CACHE": cache_root / "hub",
            "HUGGINGFACE_HUB_CACHE": cache_root / "hub",
            "HF_MODULES_CACHE": cache_root / "modules",
            "HF_XET_CACHE": cache_root / "xet",
            "HF_ASSETS_CACHE": cache_root / "assets",
            "HF_DATASETS_CACHE": cache_root / "datasets",
            "TRANSFORMERS_CACHE": cache_root / "transformers",
            "TORCH_HOME": model_dir / "torch",
            "TORCH_EXTENSIONS_DIR": model_dir / "torch_extensions",
            "XDG_CACHE_HOME": model_dir / ".cache",
        }.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if str(self._upstream_dir / "src") not in sys.path:
            sys.path.insert(0, str(self._upstream_dir / "src"))
        # Import the upstream implementation so its custom config/model
        # registration is performed before AutoModel loads the checkpoint.
        # import model.llm  # noqa: F401

        if not Path(model_name_or_path).expanduser().is_dir():
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=str(model_name_or_path), local_dir=str(model_dir),
                              cache_dir=str(cache_root / "hub"))
            model_path = str(model_dir)
        else:
            model_path = str(model_name_or_path)

        self._patch_local_remote_code(model_path)

        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if dtype is None else dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, model_max_length=model_max_length,
            padding_side="right", use_fast=False, trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=self.dtype,
            device_map=self.device, trust_remote_code=True,
        ).eval()
        self.proj_out_num = getattr(self.model.get_model().config, "proj_out_num", 256)

    @staticmethod
    def _load_volume(volume: np.ndarray) -> Any:
        import torch
        import torch.nn.functional as F
        volume = np.clip(validate_volume(volume), -1200, 600)
        volume = (volume + 1200.0) / 1800.0 * 2.0 - 1.0
        # Public volumes use the benchmark's (D,H,W) layout.
        tensor = torch.from_numpy(volume)[None, None]
        tensor = F.interpolate(tensor, size=(128, 256, 256), mode="trilinear", align_corners=False)
        return tensor[0]

    def inference(self, volume: np.ndarray, prompt: str, *, max_new_tokens: int = 512,
                  do_sample: bool = True, top_p: float = 0.9,
                  temperature: float = 1.0) -> dict[str, str]:
        import torch

        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        # _load_volume already returns a torch tensor shaped (C,D,H,W).
        image = self._load_volume(volume).unsqueeze(0)
        image = image.to(dtype=self.dtype, device=self.device)
        tokenized = self.tokenizer(
            "<im_patch>" * self.proj_out_num + prompt.strip(), return_tensors="pt"
        )
        input_ids = tokenized["input_ids"].to(self.device)
        attention_mask = tokenized["attention_mask"].to(self.device)
        with torch.inference_mode():
            generation = self.model.generate(
                images=image, inputs=input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample, top_p=top_p, temperature=temperature,
            )
        response = self.tokenizer.batch_decode(
            generation, skip_special_tokens=True
        )[0].strip()
        return {"response": response}

Med3D = Med3DVLMModel
__all__ = ["Med3DVLMModel", "Med3D"]
