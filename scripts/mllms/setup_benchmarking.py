#!/usr/bin/env python3
"""Install the Phantom Anatomy model environments."""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import ENV_ROOT, MODEL_ROOT

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_SPECS = REPO_ROOT / "src" / "models" / "model_specs"
MODELS = {
    "ctchat": ("ctchat_vlm", "ct-chat", "3.10"), "m3d": ("m3d_vlm", "m3d", "3.10"),
    "med3dvlm": ("med3dvlm", "med3dvlm", "3.10"), "medevalkit": ("medevalkit_vlm", "medevalkit", "3.10"),
    "medgemma": ("medgemma_vlm", "medgemma", "3.11"), "merlin": ("merlin_vlm", "merlin", "3.10"),
    "radfm": ("radfm_vlm", "radfm", "3.10"), "vila_m3": ("vila_m3", "vila-m3", "3.10"),
    "nv_reason_ct": ("nv_reason_ct", "nv-reason-ct", "3.11"),
    "lingshu": ("medevalkit_vlm", "medevalkit", "3.10"),
}

SOURCES = {
    "ct-chat": "https://github.com/ibrahimethemhamamci/CT-CHAT.git",
    "ct-clip": "https://github.com/ibrahimethemhamamci/CT-CLIP.git",
    "radfm": "https://github.com/chaoyi-wu/RadFM.git",
    "vila-m3": "https://github.com/Project-MONAI/VLM-Radiology-Agent-Framework.git",
}
STORAGE_NAMES = {"ctchat": "CT-CHAT", "vila_m3": "vila-m3", "medevalkit": "lingshu"}


def prepare_source(name: str, revision: str | None, *, submodules: bool) -> str:
    url = SOURCES[name]
    destination = MODEL_SPECS / name / "repo"
    created = not destination.exists()
    if created:
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", url, str(destination)])
        if revision:
            run(["git", "-C", str(destination), "checkout", "--detach", revision])
    git = ["git", "-C", str(destination)]
    actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision:
        expected = subprocess.check_output([*git, "rev-parse", revision], text=True).strip()
        if expected != actual:
            raise ValueError(f"{name} is already checked out at {actual}; expected {expected}")
    if submodules:
        run([*git, "submodule", "update", "--init", "--recursive"])
    return actual


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, env=env)

def model_cache_environment(root: Path) -> dict[str, str]:
    """Route tool caches and temporary files into this model's storage root."""
    hf_root = root / "huggingface"
    paths = {
        "HF_HOME": hf_root,
        "HF_HUB_CACHE": hf_root / "hub",
        "HUGGINGFACE_HUB_CACHE": hf_root / "hub",
        "HF_XET_CACHE": hf_root / "xet",
        "HF_ASSETS_CACHE": hf_root / "assets",
        "HF_DATASETS_CACHE": hf_root / "datasets",
        "HF_MODULES_CACHE": hf_root / "modules",
        "TRANSFORMERS_CACHE": hf_root / "transformers",
        "TORCH_HOME": root / "torch",
        "TORCH_EXTENSIONS_DIR": root / "torch_extensions",
        "XDG_CACHE_HOME": root / ".cache",
        "MPLCONFIGDIR": root / "matplotlib",
        "PIP_CACHE_DIR": root / "pip-cache",
        "TMPDIR": root / "tmp",
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
        "WANDB_DIR": root / "wandb",
        "WANDB_CACHE_DIR": root / "wandb_cache",
        "WANDB_CONFIG_DIR": root / "wandb_config",
        "CONDA_PKGS_DIRS": root / "conda_pkgs",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return {name: str(path) for name, path in paths.items()}

def setup_env(env_name: str, model_dir: str, pyver: str, install: bool,
              model_root: Path) -> None:
    child_env = {**os.environ, **model_cache_environment(model_root)}
    conda = shutil.which("conda")
    if not conda:
        raise SystemExit("conda is unavailable; install Miniforge or another Conda distribution")
    env = ENV_ROOT / env_name
    python = env / "bin" / "python"
    if not python.exists():
        run([conda, "create", "-y", "-p", str(env), f"python={pyver}"], env=child_env)
    if install:
        req = MODEL_SPECS / model_dir / "requirements.txt"
        if req.exists():
            clean = model_root / "tmp" / f"spatialct-{model_dir}-requirements.txt"
            raw_lines = req.read_text().splitlines()
            torch_lines = [x.replace("+cu121", "").replace("+cu124", "") for x in raw_lines
                           if x.lower().startswith("torch==")]
            if torch_lines:
                run([str(python), "-m", "pip", "install", torch_lines[0]], env=child_env)
            lines = []
            for line in raw_lines:
                # This old CT-CHAT export pins a source-only sklearn release
                # that cannot build on the existing Python 3.12 environment;
                # it is not imported by the inference harness.
                if tuple(map(int, pyver.split("."))) >= (3, 12) and line.lower().startswith("scikit-learn==1.2.2"):
                    continue
                if line.lower().startswith("nvidia-"):
                    # Torch declares the exact CUDA component versions. The
                    # captured exports mix CUDA 12.1 and 12.4 pins, which
                    # makes a fresh pip solve impossible.
                    continue
                if line.lower().startswith("causal-conv1d"):
                    # Optional Mamba kernel; the supplied Med3DVLM evaluator
                    # does not import it, and its sdist requires torch inside
                    # pip's isolated build environment.
                    continue
                if line.lower().startswith("numcodecs=="):
                    # The captured Med3DVLM environment used a Python-3.11
                    # only numcodecs release; it is unrelated to inference.
                    continue
                if line.lower().startswith("zarr=="):
                    continue
                if "git+https://github.com/NVlabs/VILA.git" in line:
                    # The exported requirement embeds a machine-relative
                    # subdirectory path; install the checked-out submodule
                    # below instead.
                    continue
                if line.lower().startswith("flash-attn"):
                    # Optional CUDA attention extension; its sdist uses an
                    # isolated build that cannot see the already installed
                    # torch package.
                    continue
                if " @ file://" not in line:
                    # PyPI does not expose the local +cuXXX version spelling;
                    # the matching CUDA wheels are listed separately in these
                    # captured exports and are resolved by pip.
                    lines.append(line.replace("+cu121", "").replace("+cu124", ""))
            clean.write_text("\n".join(lines) + "\n")
            run([str(python), "-m", "pip", "install", "-r", str(clean),
                 "-r", str(REPO_ROOT / "requirements-inference.txt")], env=child_env)
        repo = MODEL_SPECS / model_dir / "repo"
        if model_dir == "vila-m3":
            # The VILA-M3 repository root has a pyproject.toml for formatter
            # configuration, not for packaging. The actual installable
            # project is the nested VILA checkout.
            repo = repo / "thirdparty" / "VILA"
        if repo.is_dir() and ((repo / "setup.py").exists() or (repo / "pyproject.toml").exists()):
            run([str(python), "-m", "pip", "install", "-e", str(repo)], env=child_env)

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--skip-submodules", action="store_true")
    p.add_argument("--skip-sources", action="store_true", help="Use preinstalled upstream checkouts")
    p.add_argument("--source-revision", action="append", default=[], metavar="SOURCE=GIT_REF",
                   help="Pin an upstream checkout (ct-chat, ct-clip, radfm or vila-m3)")
    a = p.parse_args()
    revisions = {}
    for value in a.source_revision:
        name, _, revision = value.partition("=")
        if name not in SOURCES or not revision:
            p.error(f"Invalid source revision {value!r}")
        revisions[name] = revision
    manifest = {}
    model_dirs = {MODELS[model][1] for model in a.models}
    if "ct-chat" in model_dirs:
        model_dirs.add("ct-clip")
    if not a.skip_sources:
        for name in sorted(model_dirs & SOURCES.keys()):
            manifest[name] = {
                "repository": SOURCES[name],
                "revision": prepare_source(name, revisions.get(name),
                                           submodules=name == "vila-m3" and not a.skip_submodules),
            }
        if manifest:
            MODEL_ROOT.mkdir(parents=True, exist_ok=True)
            (MODEL_ROOT / "source_revisions.json").write_text(json.dumps(manifest, indent=2) + "\n")
    failed: list[tuple[str, str]] = []
    for env, folder, pyver in dict.fromkeys(MODELS[model] for model in a.models):
        model = next(name for name in a.models if MODELS[name] == (env, folder, pyver))
        try:
            setup_env(env, folder, pyver, not a.skip_install, MODEL_ROOT / STORAGE_NAMES.get(model, model))
        except subprocess.CalledProcessError as exc:
            failed.append((model, f"command exited with status {exc.returncode}"))
            print(f"Setup failed for {model}; continuing with the remaining environments.", flush=True)
        except Exception as exc:
            failed.append((model, str(exc)))
            print(f"Setup failed for {model}: {exc}; continuing with the remaining environments.", flush=True)
    print(f"Model specs root: {MODEL_SPECS}\nModel root: {MODEL_ROOT}")
    if failed:
        print("\nEnvironment setup failures:", flush=True)
        for model, reason in failed:
            print(f"- {model}: {reason}", flush=True)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
