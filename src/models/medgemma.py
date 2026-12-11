"""MedGemma 2D VLM adapter with slice-wise NIfTI inference."""

from __future__ import annotations

import os
import numpy as np
from pathlib import Path
from typing import Any, Sequence, Union

from ._volume import validate_volume
from ._paths import model_storage
from ._prompt import prepend_instruction
from .preprocessing.slices import (
    MEDGEMMA_WINDOWS,
    make_windowed_rgb,
    sample_uniform_indices,
    select_slice_indices,
)

PathLike = Union[str, Path]


class MedGemmaModel:
    def __init__(
        self,
        model_name: str = "google/medgemma-1.5-4b-it",
        device: str = "cuda",
        torch_dtype: Any = None,
        weights_dir: PathLike = model_storage("medgemma"),
    ) -> None:
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.weights_dir.mkdir(parents=True, exist_ok=True)

        # Route all persistent model, Hugging Face, Torch, pip, and temporary
        # files into the model-specific directory. These are set before
        # importing Transformers so no library-level cache is initialized at
        # its default location.
        hf_root = self.weights_dir / "huggingface"
        cache_paths = {
            "HF_HOME": hf_root,
            "HF_HUB_CACHE": hf_root / "hub",
            "HF_XET_CACHE": hf_root / "xet",
            "HF_ASSETS_CACHE": hf_root / "assets",
            "HF_DATASETS_CACHE": hf_root / "datasets",
            "TRANSFORMERS_CACHE": hf_root / "transformers",
            "TORCH_HOME": self.weights_dir / "torch",
            "XDG_CACHE_HOME": self.weights_dir / ".cache",
            "MPLCONFIGDIR": self.weights_dir / "matplotlib",
            "PIP_CACHE_DIR": self.weights_dir / "pip-cache",
            "TMPDIR": self.weights_dir / "tmp",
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
            model_path = model_name

        pipeline_device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch_dtype is None else torch_dtype
        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=True,
                                                        cache_dir=str(hf_root / "transformers"))
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=dtype, device_map="auto",
            cache_dir=str(hf_root / "transformers"),
        )
        self.model.eval()

    def _infer_slices(
        self,
        images: list[Any],
        prompt: str,
        max_new_tokens: int,
        slice_indices: list[int],
        prompt_prefix: str | None = None,
    ) -> tuple[str, list[int]]:
        instruction = ("You are an instructor teaching medical students. You are "
                       "analyzing a contiguous block of CT slices. Please review the "
                       "slices provided below carefully.")
        suffix = ("\n\nBased on the visual evidence in the slices provided above, "
                  "answer the question below. Provide concise reasoning and conclude "
                  "with a final answer.")
        instruction = prepend_instruction(instruction, prompt_prefix)
        content = [{"type": "text", "text": instruction}]
        for i, image in enumerate(images, 1):
            content += [{"type": "image", "image": image},
                        {"type": "text", "text": f"SLICE {i}"}]
        content.append({"type": "text", "text": f"{suffix}\n\nQuestion: {prompt.strip()}"})
        messages = [{"role": "user", "content": content}]
        used_indices = list(slice_indices)
        max_ctx = getattr(self.model.config, "max_position_embeddings", None)
        if max_ctx is None and hasattr(self.model.config, "text_config"):
            max_ctx = getattr(self.model.config.text_config, "max_position_embeddings", None)
        while True:
            messages[0]["content"] = [{"type": "text", "text": instruction}]
            for i, image in enumerate(images, 1):
                messages[0]["content"] += [{"type": "image", "image": image},
                                             {"type": "text", "text": f"SLICE {i}"}]
            messages[0]["content"].append({"type": "text", "text": f"{suffix}\n\nQuestion: {prompt.strip()}"})
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, continue_final_message=False,
                return_tensors="pt", tokenize=True, return_dict=True,
            )
            if not max_ctx or inputs["input_ids"].shape[1] + max_new_tokens <= max_ctx or len(images) <= 1:
                break
            keep = max(1, len(images) - 1, int(len(images) * 0.8))
            positions = sample_uniform_indices(len(images), keep)
            images = [images[i] for i in positions]
            used_indices = [used_indices[i] for i in positions]
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        import torch
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                            do_sample=False, min_new_tokens=4,
                                            pad_token_id=self.processor.tokenizer.eos_token_id,
                                            eos_token_id=self.processor.tokenizer.eos_token_id)
        raw = self.processor.post_process_image_text_to_text(generated, skip_special_tokens=True)[0]
        decoded_inputs = self.processor.post_process_image_text_to_text(
            inputs["input_ids"], skip_special_tokens=True)[0]
        if decoded_inputs in raw:
            raw = raw.split(decoded_inputs, 1)[1]
        return raw.strip(), used_indices

    def inference(self, volume: np.ndarray, prompt: str, *, axis: int = 0,
                  slice_step: int = 1, max_slices: int | None = None,
                  max_new_tokens: int = 256,
                  slice_indices: Sequence[int] | None = None,
                  prompt_prefix: str | None = None) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        volume = validate_volume(volume)
        if axis != 0 or slice_step != 1:
            volume = np.moveaxis(volume, axis, 0)[::slice_step]
        indices = select_slice_indices(
            volume.shape[0], max_slices or 85, slice_indices, expand_adjacent=True
        )
        images = [make_windowed_rgb(volume[i], MEDGEMMA_WINDOWS, resize=896) for i in indices]
        response, used_indices = self._infer_slices(
            images, prompt, max_new_tokens, indices, prompt_prefix=prompt_prefix
        )
        return {"response": response, "slice_indices": used_indices}

MedGemma = MedGemmaModel
__all__ = ["MedGemmaModel", "MedGemma"]
