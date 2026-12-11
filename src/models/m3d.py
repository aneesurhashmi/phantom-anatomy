"""M3D-LaMed 3D VLM adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union
import numpy as np

from ._volume import validate_volume
from ._paths import model_storage

PathLike = Union[str, Path]


class M3DModel:
    """Run M3D-LaMed on a NIfTI volume using its expected 3D tensor input."""

    DEFAULT_MODEL_NAME = "GoodBaiBai88/M3D-LaMed-Phi-3-4B"
    DEFAULT_MODEL_DIR = model_storage("m3d")

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME,
                 model_dir: PathLike = DEFAULT_MODEL_DIR, device: str = "cuda",
                 dtype: Any = None, proj_out_num: int = 256) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(model_dir).expanduser()
        if not Path(model_name).expanduser().is_dir():
            # Keep the complete Hugging Face snapshot in the requested shared
            # directory, rather than allowing Transformers to use ~/.cache.
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=model_name,
                local_dir=str(model_dir),
                cache_dir=str(model_dir / ".huggingface-cache"),
            )
            model_path = str(model_dir)
        else:
            # A caller-supplied local checkpoint should remain fully local.
            model_path = model_name

        self.device = device if device != "cuda" or torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if dtype is None else dtype
        self.proj_out_num = proj_out_num
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=self.dtype, device_map=self.device, trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, model_max_length=512, padding_side="right", use_fast=False,
            trust_remote_code=True,
        )
        self.model.eval()

    @staticmethod
    def _module_device(module: Any, fallback: str) -> Any:
        """Return the device hosting a dispatched module's parameters."""
        import torch
        try:
            return next(module.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device(fallback)

    def _load_volume(self, volume: np.ndarray) -> Any:
        import torch
        import torch.nn.functional as F
        volume = validate_volume(volume)
        # M3D's original README and benchmark runner expect min-max [0,1]
        # data with 32 depth slices.
        volume = volume - volume.min()
        volume = volume / max(float(volume.max()), 1e-6)
        # M3D's ViT expects (batch, channel, depth, height, width).
        tensor = torch.from_numpy(volume)[None, None]
        return F.interpolate(tensor, size=(32, 256, 256), mode="trilinear", align_corners=False)

    def inference(self, volume: np.ndarray, prompt: str, *, max_new_tokens: int = 256,
                  do_sample: bool = True, top_p: float = 0.9, temperature: float = 1.0,
                  return_segmentation: bool = False) -> dict[str, Any]:
        import torch
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        vision_tower = self.model.get_model().get_vision_tower()
        image_device = self._module_device(vision_tower, self.device)
        input_device = self._module_device(self.model.get_input_embeddings(), self.device)
        image = self._load_volume(volume).to(device=image_device, dtype=self.dtype)
        image_tokens = "<im_patch>" * self.proj_out_num
        input_ids = self.tokenizer(image_tokens + prompt.strip(), return_tensors="pt")["input_ids"].to(input_device)
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample,
                  "top_p": top_p, "temperature": temperature}
        with torch.inference_mode():
            generation = self.model.generate(image, input_ids, seg_enable=return_segmentation, **kwargs)
        if return_segmentation:
            generation, seg_logit = generation
        else:
            seg_logit = None
        response = self.tokenizer.batch_decode(generation, skip_special_tokens=True)[0].strip()
        result: dict[str, Any] = {"response": response}
        if seg_logit is not None:
            result["segmentation_logits"] = seg_logit
        return result

M3D = M3DModel
__all__ = ["M3DModel", "M3D"]
