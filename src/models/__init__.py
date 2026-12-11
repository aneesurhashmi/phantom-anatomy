"""Model wrappers, loaded only when requested to keep API-only installs light."""

from importlib import import_module

_MODULES = {
    "SegmentationModel": "segmentation_models",
    "SATModel": "segmentation_models",
    "TotalSegmentatorModel": "segmentation_models",
    "CADSModel": "segmentation_models",
    "SAT_CT_LABELS_PATH": "segmentation_models",
    "load_sat_ct_labels": "segmentation_models",
    "MerlinModel": "merlin",
    "LingshuModel": "lingshu",
    "M3DModel": "m3d",
    "MedGemmaModel": "medgemma",
    "Med3DVLMModel": "med3dvlm",
    "RadFMModel": "radfm",
    "VILAM3Model": "vila_m3",
    "NVReasonCTModel": "nv_reason_ct",
    "GPTAPI": "gpt",
    "GPTMultimodalModel": "gpt",
    "GPTMultimodal": "gpt",
    "DecisionsAPI": "decisions",
}
__all__ = list(_MODULES)


def __getattr__(name):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
