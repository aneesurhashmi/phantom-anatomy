"""Adapter for the local RadFM implementation."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any, Union
from ._paths import MODEL_SPECS_ROOT, model_storage

PathLike = Union[str, Path]


class RadFMModel:
    """Run RadFM on a NIfTI volume with a text question."""

    _upstream_dir = MODEL_SPECS_ROOT / "radfm" / "repo" / "Quick_demo"

    def __init__(self, checkpoint_path: PathLike | None = None,
                 tokenizer_path: PathLike | None = None,
                 model_dir: PathLike = model_storage("radfm"),
                 language_model_path: PathLike | None = None,
                 device: str = "cuda", image_size: int = 256, depth: int = 128,
                 image_num: int = 1) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # RadFM uses a local checkpoint, but its tokenizer and Torch/HF
        # libraries may still create cache files during initialization.
        cache_root = self.model_dir / "huggingface"
        for variable, path in {
            "HF_HOME": cache_root,
            "HF_HUB_CACHE": cache_root / "hub",
            "TRANSFORMERS_CACHE": cache_root / "transformers",
            "TORCH_HOME": self.model_dir / "torch",
            "XDG_CACHE_HOME": self.model_dir / ".cache",
        }.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)

        import torch
        from transformers import LlamaTokenizer

        if str(self._upstream_dir) not in sys.path:
            sys.path.insert(0, str(self._upstream_dir))
        from Model.RadFM.multimodality_model import MultiLLaMAForCausalLM
        if image_num != 1:
            raise ValueError("RadFMModel currently supports one NIfTI volume per inference")
        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.image_size, self.depth, self.image_num = image_size, depth, image_num
        if tokenizer_path is not None:
            self.tokenizer_path = Path(tokenizer_path).expanduser()
        else:
            shared_tokenizer = self.model_dir / "Language_files"
            bundled_tokenizer = self._upstream_dir / "Language_files"
            # The tokenizer is part of the checked-out RadFM implementation;
            # use it in place when available. Only generated/downloaded data
            # belongs in the shared model directory.
            shared_has_model = (shared_tokenizer / "config.json").is_file() and (
                (shared_tokenizer / "pytorch_model.bin.index.json").is_file()
                or (shared_tokenizer / "model.safetensors.index.json").is_file()
                or (shared_tokenizer / "pytorch_model.bin").is_file()
                or (shared_tokenizer / "model.safetensors").is_file()
            )
            self.tokenizer_path = (shared_tokenizer if shared_has_model
                                   else bundled_tokenizer)
        self.language_model_path = Path(
            language_model_path or self.model_dir / "Language_files"
        ).expanduser()
        checkpoint_path = Path(checkpoint_path or self.model_dir / "pytorch_model.bin").expanduser()
        if not self.tokenizer_path.is_dir():
            raise FileNotFoundError(
                "RadFM tokenizer directory does not exist: "
                f"{self.tokenizer_path}. Populate the shared radfm model directory "
                "or pass tokenizer_path explicitly."
            )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "RadFM checkpoint does not exist: "
                f"{checkpoint_path}. Populate the shared radfm model directory "
                "or pass checkpoint_path explicitly."
            )
        has_language_weights = any(
            (self.language_model_path / filename).is_file()
            for filename in (
                "pytorch_model.bin", "model.safetensors",
                "pytorch_model.bin.index.json", "model.safetensors.index.json",
            )
        ) or any(self.language_model_path.glob("*.safetensors"))
        if not (self.language_model_path / "config.json").is_file() or not has_language_weights:
            raise FileNotFoundError(
                "RadFM base language-model files do not exist in: "
                f"{self.language_model_path}. RadFM requires the full LLaMA "
                "model there; tokenizer files alone are insufficient, or pass "
                "language_model_path explicitly."
            )
        self.tokenizer = self._build_tokenizer(LlamaTokenizer)
        self.model = MultiLLaMAForCausalLM(lang_model_path=str(self.language_model_path))
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        # This buffer is present in some RadFM exports but is not registered
        # by the bundled MyEmbedding implementation.
        checkpoint.pop("embedding_layer.bert_model.embeddings.position_ids", None)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device).eval()

    def _build_tokenizer(self, tokenizer_cls: Any) -> Any:
        tokenizer = tokenizer_cls.from_pretrained(str(self.tokenizer_path))
        special_tokens = ["<image>", "</image>"]
        for i in range(self.image_num * 32):
            special_tokens.append(f"<image{i}>")
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id = 0, 1, 2
        return tokenizer

    def _load_volume(self, volume: Any) -> Any:
        import numpy as np
        import torch
        import torch.nn.functional as F

        volume = np.asarray(volume, dtype=np.float32)
        if volume.ndim != 3:
            raise ValueError(f"Expected a 3D NIfTI volume, got shape {volume.shape}")
        # Optional clipping is external, followed
        # by per-volume min-max normalization and H,W,D layout.
        volume = volume - volume.min()
        volume = volume / max(float(volume.max()), 1e-6)
        volume = torch.from_numpy(volume.transpose(1, 2, 0))[None, None]
        volume = F.interpolate(volume, size=(self.image_size, self.image_size, self.depth),
                               mode="trilinear", align_corners=False)
        # RadFM expects (batch, scan_count, channels, height, width, depth).
        return volume.repeat(1, 3, 1, 1, 1).unsqueeze(1)

    def inference(self, volume: Any, prompt: str, *, max_new_tokens: int = 200) -> dict[str, str]:
        import torch

        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        vision_x = self._load_volume(volume).to(self.device)
        image_tokens = "<image>" + "<image0>" * 32 + "</image>"
        lang_x = self.tokenizer(image_tokens + prompt.strip(), max_length=2048,
                                truncation=True, return_tensors="pt")["input_ids"].to(self.device)
        with torch.inference_mode():
            generation = self.model.generate(lang_x, vision_x)
        return {"response": self.tokenizer.batch_decode(generation, skip_special_tokens=True)[0].strip()}

RadFM = RadFMModel
__all__ = ["RadFMModel", "RadFM"]
