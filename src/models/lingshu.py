"""Lingshu 2D VLM adapter with slice-wise NIfTI inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np
from ._volume import validate_volume
from ._paths import model_storage
from ._prompt import prepend_instruction
from .preprocessing.slices import (
    LINGSHU_WINDOWS,
    make_windowed_rgb,
    select_slice_indices,
)

PathLike = Union[str, Path]


class LingshuModel:
    def __init__(self, model_name: str = "lingshu-medical-mllm/Lingshu-32B",
                 model_dir: PathLike = model_storage("lingshu"),
                 device: str | dict[str, int] = "auto", torch_dtype: Any = None,
                 attn_implementation: str | None = None,
                 max_memory: dict[Any, str] | None = None,
                 offload_folder: PathLike | None = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model_name = model_name
        model_dir = Path(model_dir).expanduser()
        if not Path(model_name).expanduser().is_dir():
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=model_name, local_dir=str(model_dir),
                              cache_dir=str(model_dir / ".huggingface-cache"))
            model_path = str(model_dir)
        else:
            model_path = model_name
        load_kwargs = {"torch_dtype": torch.bfloat16 if torch_dtype is None else torch_dtype,
                       "device_map": device}
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        if max_memory:
            load_kwargs["max_memory"] = max_memory
        if offload_folder:
            offload_path = Path(offload_folder).expanduser()
            offload_path.mkdir(parents=True, exist_ok=True)
            load_kwargs["offload_folder"] = str(offload_path)
            load_kwargs["offload_state_dict"] = True
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model.eval()

    def _infer_slices(
        self, images: list[Any], prompt: str, max_new_tokens: int,
        prompt_prefix: str | None = None,
    ) -> str:
        import torch
        from qwen_vl_utils import process_vision_info
        instruction = ("You are an instructor teaching medical students. You are analyzing a "
                       "contiguous block of CT slices. Please review the slices provided below carefully.")
        suffix = ("\n\nBased on the visual evidence in the slices provided above, answer the question below. "
                  "Provide concise reasoning and conclude with a final answer.")
        content = [{"type": "text", "text": instruction}]
        for i, image in enumerate(images, 1):
            content += [{"type": "image", "image": image}, {"type": "text", "text": f"SLICE {i}"}]
        content.append({"type": "text", "text": f"{suffix}\n\nQuestion: {prompt.strip()}"})
        messages = [{"role": "user", "content": content}]
        if prompt_prefix:
            # The checkpoint supplies this default system text for user-only chats.
            messages.insert(0, {
                "role": "system",
                "content": prepend_instruction("You are a helpful assistant.", prompt_prefix),
            })
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, use_cache=True
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()

    def inference(self, volume: np.ndarray, prompt: str, *, axis: int = 0,
                  slice_step: int = 1, max_slices: int | None = None,
                  max_new_tokens: int = 128,
                  max_slice_edge: int | None = None,
                  slice_indices: Sequence[int] | None = None,
                  prompt_prefix: str | None = None) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        volume = validate_volume(volume)
        if axis != 0 or slice_step != 1:
            volume = np.moveaxis(volume, axis, 0)[::slice_step]
        indices = select_slice_indices(
            volume.shape[0], max_slices or 32, slice_indices, expand_adjacent=True
        )
        resize_longest = (
            max_slice_edge
            if max_slice_edge is not None and max(volume.shape[1:]) > max_slice_edge
            else 0
        )
        images = [
            make_windowed_rgb(volume[i], LINGSHU_WINDOWS, resize_longest=resize_longest)
            for i in indices
        ]
        response = self._infer_slices(images, prompt, max_new_tokens, prompt_prefix=prompt_prefix)
        return {"response": response, "slice_indices": indices}

Lingshu = LingshuModel
__all__ = ["LingshuModel", "Lingshu"]
