"""Model registry for the masked CT VQA benchmark.

Adapters are created lazily so listing the available models does not import
their heavyweight inference dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.models._paths import model_storage
from src.models._prompt import prepend_instruction
from src.models.preprocessing.slices import sample_uniform_indices


UNIFORM_INPUT_SLICE_COUNTS = {
    "medgemma": 85,
    "lingshu": 32,
    "gpt6.1sol": 8,
}


def default_input_slices(model_name: str, depth: int) -> list[int] | None:
    """Return the benchmark's initial axial inputs for a slice-based model."""
    if model_name == "vila_m3":
        return [depth // 2]
    count = UNIFORM_INPUT_SLICE_COUNTS.get(model_name)
    return sample_uniform_indices(depth, count) if count is not None else None


@dataclass
class MaskedVQAModel:
    """Normalize model calls while preserving geometry for NIfTI adapters."""

    model: Any
    predict: Callable[
        [np.ndarray, str, np.ndarray | None, Any | None, list[int] | None, str | None],
        Any,
    ]

    def inference(
        self,
        volume: np.ndarray,
        prompt: str,
        *,
        affine: np.ndarray | None = None,
        header: Any | None = None,
        slice_indices: list[int] | None = None,
        prompt_prefix: str | None = None,
    ) -> Any:
        return self.predict(volume, prompt, affine, header, slice_indices, prompt_prefix)


def _plain(
    model: Any, *, pass_slice_indices: bool = False,
    handles_prompt_prefix: bool = False, **options: Any,
) -> MaskedVQAModel:
    def infer(
        volume: np.ndarray, prompt: str, _affine: np.ndarray | None,
        _header: Any | None, slice_indices: list[int] | None, prompt_prefix: str | None,
    ) -> Any:
        model_options = dict(options)
        if pass_slice_indices:
            model_options["slice_indices"] = slice_indices
        if prompt_prefix and handles_prompt_prefix:
            model_options["prompt_prefix"] = prompt_prefix
        else:
            prompt = prepend_instruction(prompt, prompt_prefix)
        return model.inference(volume=volume, prompt=prompt, **model_options)

    return MaskedVQAModel(
        model,
        infer,
    )


def _with_geometry(
    model: Any, *, pass_slice_indices: bool = False, **options: Any
) -> MaskedVQAModel:
    def infer(
        volume: np.ndarray, prompt: str, affine: np.ndarray | None,
        header: Any | None, slice_indices: list[int] | None, prompt_prefix: str | None,
    ) -> Any:
        model_options = dict(options)
        if pass_slice_indices:
            model_options["slice_indices"] = slice_indices
        if prompt_prefix:
            model_options["prompt_prefix"] = prompt_prefix
        return model.inference(
            volume=volume, prompt=prompt, affine=affine, header=header,
            **model_options,
        )

    return MaskedVQAModel(
        model,
        infer,
    )


def _root(name: str, model_dir: str | Path | None) -> Path:
    return Path(model_dir).expanduser() if model_dir else model_storage(name)


def _checkpoint(value: str | None, root: Path, repository: str) -> str:
    """Prefer a populated local checkpoint, otherwise use its Hub repository."""
    if value:
        return str(Path(value).expanduser()) if Path(value).expanduser().exists() else value
    return str(root) if (root / "config.json").is_file() else repository


def _local_snapshot(cache: Path) -> Path | None:
    ref = cache / "refs/main"
    if not ref.is_file():
        return None
    snapshot = cache / "snapshots" / ref.read_text().strip()
    return snapshot if (snapshot / "config.json").is_file() else None


def _ctchat(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.ct_chat import CTChat

    root = _root("CT-CHAT", model_dir)
    model = CTChat(
        model_path=model_path or root / "llama_3.1_70b",
        model_base=root / "Llama-3.1-70B-Instruct",
        encoder_path=root / "CT-CLIP-Related/CT-CLIP_v2.pt",
        device=device,
    )
    return _with_geometry(model, do_sample=False, max_new_tokens=128)


def _merlin(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.merlin import MerlinModel

    root = _root("merlin", model_dir)
    model = MerlinModel(
        weights_dir=model_path or root,
        cache_dir=root / "data_cache",
        device=device,
    )

    def infer(
        volume: np.ndarray, question: str, affine: np.ndarray | None,
        header: Any | None, _slice_indices: list[int] | None, prompt_prefix: str | None,
    ) -> Any:
        prompt = (
            "Answer the question concisely using this CT. Output only the answer "
            f"(no preamble). Question: {question}\nAnswer:"
        )
        return model.inference(
            volume=volume, prompt=prepend_instruction(prompt, prompt_prefix),
            affine=affine, header=header, append_delimiter=False, max_new_tokens=64,
        )

    return MaskedVQAModel(model, infer)


def _med3dvlm(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.med3dvlm import Med3DVLMModel

    root = _root("med3dvlm", model_dir)
    model = Med3DVLMModel(
        model_name_or_path=_checkpoint(
            model_path, root, "MagicXin/Med3DVLM-Qwen-2.5-7B"
        ),
        model_dir=root,
        device=device,
    )
    return _plain(model, do_sample=False, max_new_tokens=512)


def _m3d(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.m3d import M3DModel

    root = _root("m3d", model_dir)
    model = M3DModel(
        model_name=_checkpoint(model_path, root, M3DModel.DEFAULT_MODEL_NAME),
        model_dir=root,
        device=device,
    )
    return _plain(model, do_sample=False, max_new_tokens=256)


def _radfm(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.radfm import RadFMModel

    root = _root("radfm", model_dir)
    model = RadFMModel(
        checkpoint_path=model_path or root / "pytorch_model.bin",
        tokenizer_path=root / "Language_files",
        language_model_path=root / "Language_files",
        model_dir=root,
        device=device,
    )
    return _plain(model, max_new_tokens=200)


def _vila_m3(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.vila_m3 import VILAM3Model

    root = _root("vila-m3", model_dir)
    cache = root / "huggingface/hub/models--MONAI--Llama3-VILA-M3-8B"
    checkpoint = Path(model_path).expanduser() if model_path else (
        _local_snapshot(cache) or Path("MONAI/Llama3-VILA-M3-8B")
    )
    model = VILAM3Model(model_path=str(checkpoint), cache_dir=root / "cache", device=device)
    return _with_geometry(
        model, pass_slice_indices=True,
        max_new_tokens=256, temperature=0.2, top_p=0.9,
    )


def _medgemma(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.medgemma import MedGemmaModel

    root = _root("medgemma", model_dir)
    checkpoint = Path(model_path).expanduser() if model_path else (
        _local_snapshot(root / "huggingface/transformers/models--google--medgemma-1.5-4b-it")
        or Path("google/medgemma-1.5-4b-it")
    )
    model = MedGemmaModel(model_name=str(checkpoint), weights_dir=root, device=device)
    return _plain(
        model, pass_slice_indices=True,
        handles_prompt_prefix=True,
        max_slices=UNIFORM_INPUT_SLICE_COUNTS["medgemma"], max_new_tokens=512,
    )


def _lingshu(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.lingshu import LingshuModel

    root = _root("lingshu", model_dir)
    model = LingshuModel(
        model_name=_checkpoint(
            model_path, root, "lingshu-medical-mllm/Lingshu-32B"
        ),
        model_dir=root,
        # Lingshu's 32B weights fit on the allocated 80 GiB H100. Pin the
        # full model to that GPU so Accelerate cannot silently offload layers.
        device={"": 0},
    )
    return _plain(
        model, pass_slice_indices=True,
        handles_prompt_prefix=True,
        max_slices=UNIFORM_INPUT_SLICE_COUNTS["lingshu"], max_new_tokens=256,
        # Keep all selected slices and cap the visual token count on high-resolution CTs.
        max_slice_edge=768,
    )


def _nv_reason_ct(model_path: str | None, model_dir: str | None, device: str) -> MaskedVQAModel:
    from src.models.nv_reason_ct import NVReasonCTModel

    root = _root("nv_reason_ct", model_dir)
    model = NVReasonCTModel(
        model_name=_checkpoint(model_path, root, "nvidia/NV-Reason-CT"),
        weights_dir=root,
        device=device,
    )
    return _plain(model, enable_thinking=True, max_new_tokens=2048)


def _gpt_multimodal(
    api_model_name: str, benchmark_name: str,
) -> Callable[[str | None, str | None, str], MaskedVQAModel]:
    def build(model_path: str | None, _model_dir: str | None, _device: str) -> MaskedVQAModel:
        from src.models.gpt import GPTMultimodalModel

        model = GPTMultimodalModel(model_name=model_path or api_model_name)
        return _plain(model, pass_slice_indices=True, handles_prompt_prefix=True,
                      max_slices=UNIFORM_INPUT_SLICE_COUNTS[benchmark_name])

    return build


MODEL_BUILDERS: dict[str, Callable[[str | None, str | None, str], MaskedVQAModel]] = {
    "ctchat": _ctchat,
    "merlin": _merlin,
    "med3dvlm": _med3dvlm,
    "m3d": _m3d,
    "radfm": _radfm,
    "vila_m3": _vila_m3,
    "medgemma": _medgemma,
    "lingshu": _lingshu,
    "nv_reason_ct": _nv_reason_ct,
    "gpt6.1sol": _gpt_multimodal("gpt-6.1-sol", "gpt6.1sol"),
}

SLICE_INDEX_MODELS = frozenset({
    "vila_m3", "medgemma", "lingshu", "gpt6.1sol",
})


def model_input_type(model: str) -> str | None:
    """Classify the VQA input as axial slices (2D) or a volume (3D)."""
    if model in SLICE_INDEX_MODELS:
        return "2D"
    if model in MODEL_BUILDERS:
        return "3D"
    return None


def create_model(
    name: str, *, model_path: str | None = None, model_dir: str | None = None,
    device: str = "cuda",
) -> MaskedVQAModel:
    """Create one registered model, importing its dependencies on demand."""
    try:
        builder = MODEL_BUILDERS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model {name!r}; choose from: {', '.join(MODEL_BUILDERS)}") from exc
    return builder(model_path, model_dir, device)


__all__ = ["MODEL_BUILDERS", "SLICE_INDEX_MODELS", "MaskedVQAModel", "create_model", "model_input_type"]
