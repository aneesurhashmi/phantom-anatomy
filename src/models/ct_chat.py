"""Inference wrapper for CT-CHAT (LLaMA 3.1 70B).

The upstream CT-CHAT checkout is intentionally treated as read-only.  This
module adds the small amount of orchestration needed by Phantom Anatomy:

    NIfTI volume -> CT-ViT encoding -> CT-CHAT prompt -> generated answer

The heavy CT-CHAT dependencies are imported only when :class:`CTChat` is
constructed.  This keeps the rest of the project importable on machines that
do not have CUDA or the CT-CHAT environment installed.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any, Optional, Union
import numpy as np

from ._prompt import prepend_instruction
from ._volume import temporary_nifti
from ._paths import MODEL_SPECS_ROOT, model_storage


PathLike = Union[str, Path]


class CTChat:
    """Run inference with a CT-CHAT checkpoint on a NIfTI volume.

    Parameters
    ----------
    model_path:
        CT-CHAT LLaMA checkpoint directory.
    model_base:
        Base LLaMA directory when ``model_path`` contains a LoRA checkpoint or
        only the multimodal projector.  For a merged checkpoint, use ``None``.
    encoder_path:
        CT-CLIP/CT-ViT visual encoder checkpoint, usually
        ``CT_CLIP_encoder/clip_visual_encoder.pth``.
    device:
        Device passed to CT-CHAT.  Large models generally use ``"cuda"`` so
        the upstream loader can shard them with ``device_map="auto"``.
    """

    # Use the shared checkout alongside the CT-CHAT weights.  It contains the
    # matching CT-CLIP/VILA integration; the lightweight model-spec copy may
    # have a stale builder import for ``ct_clip``.
    _upstream_dir = model_storage("CT-CHAT")

    def __init__(
        self,
        model_path: PathLike = model_storage("CT-CHAT") / "llama_3.1_70b",
        encoder_path: PathLike = model_storage("CT-CHAT") / "CT-CLIP-Related" / "CT-CLIP_v2.pt",
        model_base: Optional[PathLike] = model_storage("CT-CHAT") / "Llama-3.1-70B-Instruct",
        device: str = "cuda",
        load_8bit: bool = False,
        load_4bit: bool = False,
        use_flash_attn: bool = False,
        conv_mode: str = "llama3",
        model_name: Optional[str] = None,
    ) -> None:
        model_dir = model_storage("CT-CHAT")
        hf_root = model_dir / "huggingface"
        for variable, path in {
            "HF_HOME": hf_root,
            "HF_HUB_CACHE": hf_root / "hub",
            "HUGGINGFACE_HUB_CACHE": hf_root / "hub",
            "HF_MODULES_CACHE": hf_root / "modules",
            "TRANSFORMERS_CACHE": hf_root / "transformers",
            "TORCH_HOME": model_dir / "torch",
            "XDG_CACHE_HOME": model_dir / ".cache",
        }.items():
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)
        self.model_path = Path(model_path).expanduser()
        self.encoder_path = Path(encoder_path).expanduser()
        self.model_base = Path(model_base).expanduser() if model_base else None
        self.device = device
        self.conv_mode = conv_mode
        self.model_name = model_name

        if not self.model_path.exists():
            raise FileNotFoundError(f"CT-CHAT model path does not exist: {self.model_path}")
        if not self.encoder_path.is_file():
            raise FileNotFoundError(f"CT-ViT encoder checkpoint does not exist: {self.encoder_path}")

        self._import_upstream()
        self._load_models(load_8bit, load_4bit, use_flash_attn)

    @classmethod
    def _import_upstream(cls) -> None:
        """Make the unmodified CT-CHAT checkout importable as ``llava``."""
        upstreams = [
            MODEL_SPECS_ROOT / "ct-chat" / "repo",
            cls._upstream_dir,
        ]
        for upstream_path in reversed(upstreams):
            upstream = str(upstream_path)
            if upstream not in sys.path:
                sys.path.insert(0, upstream)
        # CT-CLIP ships the CT-ViT implementation in a nested package. Put it
        # before any separately installed transformer_maskgit distribution so
        # the encoder architecture matches the CT-CLIP checkpoint.
        for ctclip_maskgit in (
            cls._upstream_dir / "CT-CLIP" / "transformer_maskgit",
            MODEL_SPECS_ROOT / "ct-clip" / "repo" / "transformer_maskgit",
        ):
            ctclip_maskgit = str(ctclip_maskgit)
            if ctclip_maskgit not in sys.path:
                sys.path.insert(0, ctclip_maskgit)

    def _load_models(self, load_8bit: bool, load_4bit: bool, use_flash_attn: bool) -> None:
        import torch
        from transformer_maskgit import CTViT
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path
        from llava.utils import disable_torch_init

        disable_torch_init()
        # This is the architecture used by CT-CHAT's encode_script.py.
        self.image_encoder = CTViT(
            dim=512,
            codebook_size=8192,
            image_size=480,
            patch_size=20,
            temporal_patch_size=10,
            spatial_depth=4,
            temporal_depth=4,
            dim_head=32,
            heads=8,
        ).to(self.device).eval()
        checkpoint = torch.load(str(self.encoder_path), map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported CT-ViT checkpoint format: {type(checkpoint)!r}")

        # CT-CLIP_v2.pt is a full CLIP checkpoint. CT-CHAT needs only the
        # visual_transformer portion, with that module prefix removed.
        visual_prefix = "visual_transformer."
        visual_state = {
            key[len(visual_prefix):]: value
            for key, value in checkpoint.items()
            if key.startswith(visual_prefix)
        }
        if visual_state:
            checkpoint = visual_state
        self.image_encoder.load_state_dict(checkpoint, strict=True)

        model_name = self.model_name or get_model_name_from_path(str(self.model_path))
        # The checkpoint directory is named ``llama_3.1_70b`` rather than
        # containing "lora", but it is an adapter checkpoint. Force the
        # builder's LLaVA-LoRA path so the multimodal generate() method is
        # retained instead of returning a plain AutoModelForCausalLM.
        if self.model_base is not None and (
            "lora" not in model_name.lower() or "llava" not in model_name.lower()
        ):
            model_name = f"llava-lora-{model_name}"
        self.tokenizer, self.model, _, self.context_len = load_pretrained_model(
            str(self.model_path),
            str(self.model_base) if self.model_base else None,
            model_name,
            load_8bit,
            load_4bit,
            device=self.device,
            use_flash_attn=use_flash_attn,
        )
        self.model.eval()

    def _encode_nifti(
        self,
        nifti_path: PathLike,
        *,
        slope: Optional[float] = None,
        intercept: Optional[float] = None,
        xy_spacing: Optional[float] = None,
        z_spacing: Optional[float] = None,
    ) -> Any:
        """Use CT-CHAT's own NIfTI preprocessing and encode the volume."""
        import torch
        from llava.serve.encode_script import nii_img_to_tensor

        if not self.device.startswith("cuda"):
            raise RuntimeError(
                "CT-CHAT's upstream nii_img_to_tensor currently hard-codes CUDA; "
                "use a CUDA device for NIfTI inference."
            )

        # Reuse the unmodified CT-CHAT implementation for HU conversion,
        # resampling, center crop/padding, and tensor layout.
        tensor = nii_img_to_tensor(
            path=str(Path(nifti_path).expanduser()),
            slope=1.0 if slope is None else float(slope),
            intercept=0.0 if intercept is None else float(intercept),
            xy_spacing=1.0 if xy_spacing is None else float(xy_spacing),
            z_spacing=1.0 if z_spacing is None else float(z_spacing),
        )
        with torch.inference_mode():
            return self.image_encoder(tensor[None], return_encoded_tokens=True).to(dtype=torch.float16)

    def inference(self, volume: np.ndarray | PathLike, prompt: str,
                  *, affine: np.ndarray | None = None, header: Any | None = None,
                  prompt_prefix: str | None = None,
                  **generation_kwargs: Any) -> dict[str, str]:
        """Return CT-CHAT's answer for a NumPy volume or NIfTI path.

        Passing a NIfTI path is preferred when voxel spacing/orientation must
        be preserved. It is sent directly to CT-CHAT's untouched upstream
        preprocessing. NumPy inputs require their source ``affine`` and
        ``header`` so the temporary NIfTI retains geometry and voxel spacing.
        """
        import torch
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        source_path: Path | None = None
        if isinstance(volume, (str, Path)):
            if affine is not None or header is not None:
                raise ValueError("affine/header are only valid with a NumPy volume")
            # Preserve the visible NIfTI suffix when a Hugging Face cache
            # symlink points to an extensionless content-addressed blob.
            source_path = Path(os.path.abspath(Path(volume).expanduser()))
            if not source_path.is_file():
                raise FileNotFoundError(f"NIfTI file does not exist: {source_path}")

        # CT-CHAT's untouched preprocessing accepts a NIfTI path. Use the
        # original path when supplied so spacing/orientation metadata survive.
        if source_path is not None:
            images = self._encode_nifti(source_path)
        else:
            if affine is None or header is None:
                raise ValueError("NumPy volume input requires both affine and header metadata")
            with temporary_nifti(volume, model_storage("CT-CHAT") / "tmp",
                                 affine=affine, header=header) as path:
                images = self._encode_nifti(path)
        conv = conv_templates[self.conv_mode].copy()
        if prompt_prefix:
            # These templates store their opening role markers in the system field.
            for header in (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
                "<|im_start|>system\n",
            ):
                if conv.system.startswith(header):
                    conv.system = header + prepend_instruction(conv.system[len(header):], prompt_prefix)
                    break
            else:
                conv.system = prepend_instruction(conv.system, prompt_prefix)
        user_prompt = prompt.strip()
        if DEFAULT_IMAGE_TOKEN not in user_prompt:
            marker = DEFAULT_IMAGE_TOKEN
            if getattr(self.model.config, "mm_use_im_start_end", False):
                marker = DEFAULT_IM_START_TOKEN + marker + DEFAULT_IM_END_TOKEN
            user_prompt = marker + "\n <provided>" + user_prompt
        elif "<provided>" not in user_prompt:
            user_prompt = user_prompt.replace(DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_TOKEN + "\n <provided>", 1)
        conv.append_message(conv.roles[0], user_prompt)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(full_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")[None].to(self.model.device)
        kwargs = {"do_sample": False, "max_new_tokens": 512, "use_cache": True}
        kwargs.update(generation_kwargs)
        with torch.inference_mode():
            output_ids = self.model.generate(input_ids, images=images, image_sizes=[images.numel()], **kwargs)
        # CT-CHAT's multimodal generate path does not preserve a one-to-one
        # input-token offset after image embeddings are injected. Match the
        # official validation code and decode the returned sequence intact.
        answer = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        stop = conv.sep if conv.sep_style.name != "TWO" else conv.sep2
        if stop and stop in answer:
            answer = answer.split(stop, 1)[0].rstrip()
        return {"response": answer}

# Keep a descriptive name available alongside the concise public name.
CTChatModel = CTChat

__all__ = ["CTChat", "CTChatModel"]
