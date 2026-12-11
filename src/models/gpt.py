"""OpenAI API adapters for text-only and CT image inference."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any, Sequence

import numpy as np
from openai import OpenAI

from ._openai import OPENAI_API_URL
from ._volume import validate_volume
from ._prompt import prepend_instruction
from .preprocessing.slices import MEDGEMMA_WINDOWS, make_windowed_rgb, select_slice_indices

class GPTAPI:
    def __init__(self, model_name="gpt-5.4", *, client=None, **kwargs):
        self.model_name = model_name
        self._client = client
        self._client_options = kwargs
        self.init_model()

    def init_model(self):
        self.model = self._client if self._client is not None else OpenAI(base_url=OPENAI_API_URL, **self._client_options)

    def inference(self, prompt):
        response = self.model.responses.create(
            model=self.model_name,
            input=prompt,
        )
        return {"response": response.output_text}

class GPTMultimodalModel:
    """Vision API adapter that answers from uniformly sampled CT slices.

    Volumes use the project's ``(D, H, W)`` convention. The default sends eight
    windowed axial slices in one request; callers can adjust the image count or
    specify exact slice indices through :meth:`inference`.
    """

    def __init__(self, model_name: str = "gpt-5.4", *, client: Any = None,
                 image_detail: str = "high", resize: int = 768,
                 **client_options: Any) -> None:
        if image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be 'low', 'high', or 'auto'")
        if resize < 0:
            raise ValueError("resize must be non-negative")
        self.model_name = model_name
        self.image_detail = image_detail
        self.resize = resize
        self.model = client if client is not None else OpenAI(
            base_url=OPENAI_API_URL, **client_options
        )

    @staticmethod
    def _image_data_url(image: Any) -> str:
        buffer = BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def inference(self, volume: np.ndarray, prompt: str, *, axis: int = 0,
                  slice_step: int = 1, max_slices: int = 8,
                  max_output_tokens: int = 512,
                  slice_indices: Sequence[int] | None = None,
                  prompt_prefix: str | None = None) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if slice_step < 1:
            raise ValueError("slice_step must be at least 1")
        if max_slices < 1:
            raise ValueError("max_slices must be at least 1")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")

        volume = validate_volume(volume)
        index_stride = slice_step
        if axis != 0 or slice_step != 1:
            volume = np.moveaxis(volume, axis, 0)[::slice_step]
        selected_positions = select_slice_indices(
            volume.shape[0], max_slices, slice_indices
        )
        indices = [position * index_stride for position in selected_positions]
        if not indices:
            raise ValueError("at least one CT slice must be selected")

        instruction = (
            "You are an instructor teaching medical students. You are analyzing a "
            "contiguous block of CT slices. Please review the slices provided below "
            "carefully."
        )
        suffix = (
            "Based on the visual evidence in the slices provided above, answer the "
            "question below. Provide concise reasoning and conclude with a final answer."
        )
        instruction = prepend_instruction(instruction, prompt_prefix)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": instruction}]
        for slice_number, position in enumerate(selected_positions, 1):
            image = make_windowed_rgb(
                volume[position], MEDGEMMA_WINDOWS, resize=self.resize
            )
            content.extend((
                {"type": "input_image", "image_url": self._image_data_url(image),
                 "detail": self.image_detail},
                {"type": "input_text", "text": f"SLICE {slice_number}"},
            ))
        question_text = f"\n\n{suffix}\n\nQuestion: {prompt.strip()}"
        content.append({"type": "input_text", "text": question_text})
        response = self.model.responses.create(
            model=self.model_name,
            input=[{"role": "user", "content": content}],
            max_output_tokens=max_output_tokens,
        )
        answer = response.output_text
        return {"response": answer or "", "slice_indices": indices}

GPTMultimodal = GPTMultimodalModel
__all__ = ["GPTAPI", "GPTMultimodalModel", "GPTMultimodal"]
