#!/usr/bin/env python3
"""Install SAT, TotalSegmentator, and CADS. Records revisions in manifest.json."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.project_paths import ENV_ROOT, SEGMENTATION_MODEL_ROOT


DEFAULT_ROOT = SEGMENTATION_MODEL_ROOT
DEFAULT_ENV_ROOT = ENV_ROOT
REPOS = {
    "sat": "https://github.com/zhaoziheng/SAT.git",
    "totalsegmentator": "https://github.com/wasserth/TotalSegmentator.git",
    "cads": "https://github.com/murong-xu/CADS.git",
}


@dataclass
class Config:
    root: Path
    env_root: Path
    python: str
    python_sat: str
    python_modern: str
    torch_spec: str
    torch_index_url: str | None
    cads_license: str
    totalseg_tasks: tuple[str, ...]
    download_weights: bool
    update: bool
    revisions: dict[str, str]


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def git_checkout(url: str, destination: Path, *, update: bool, revision: str | None) -> str:
    created = not (destination / ".git").exists()
    if created:
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", url, str(destination)])
    elif update:
        run(["git", "fetch", "--all", "--tags", "--prune"], cwd=destination)
    if revision and (created or update):
        run(["git", "checkout", "--detach", revision], cwd=destination)
    elif update:
        run(["git", "checkout", "--force", "origin/HEAD"], cwd=destination)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=destination, text=True).strip()
    if revision:
        expected = subprocess.check_output(["git", "rev-parse", revision], cwd=destination, text=True).strip()
        if expected != actual:
            raise ValueError(f"{destination} is at {actual}; expected {expected}. Use a new --root.")
    return actual


def patch_sat_for_local_biolord(source: Path) -> None:
    """Make SAT's hard-coded BioLORD dependency overridable and offline-safe."""
    path = source / "model" / "knowledge_encoder.py"
    text = path.read_text()
    if "SAT_BIOLORD_CHECKPOINT" in text:
        return
    text = text.replace("import torch.nn as nn", "import os\nimport torch.nn as nn")
    text = text.replace(
        "def __init__(self, biolord_checkpoint='FremyCompany/BioLORD-2023-C'):",
        "def __init__(self, biolord_checkpoint=None):",
    )
    text = text.replace(
        "        super().__init__()\n        # LP",
        "        super().__init__()\n        biolord_checkpoint = biolord_checkpoint or os.environ.get(\n            'SAT_BIOLORD_CHECKPOINT', 'FremyCompany/BioLORD-2023-C')\n        # LP",
    )
    path.write_text(text)


def patch_sat_for_original_geometry(source: Path) -> None:
    """Persist SAT preprocessing metadata and restore masks to CT geometry."""
    dataset = source / "data" / "inference_dataset.py"
    text = dataset.read_text()
    if "processed_affine" not in text:
        text = text.replace("    img = dictionary['image']\n",
            "    img = dictionary['image']\n"
            "    processed_affine = np.asarray(dictionary['image'].affine)\n"
            "    original = nib.load(datum['image'])\n"
            "    image_meta = {'original_shape': list(original.shape[:3]),\n"
            "                  'original_affine': np.asarray(original.affine).tolist(),\n"
            "                  'processed_affine': processed_affine.tolist()}\n", 1)
        text = text.replace("    return img, datum['label'], datum['modality'], datum['image']\n",
            "    return img, datum['label'], datum['modality'], datum['image'], image_meta\n", 1)
        text = text.replace("        img, labels, modality, image_path = load_image(datum)\n",
            "        img, labels, modality, image_path, image_meta = load_image(datum)\n", 1)
        text = text.replace("            'modality':modality,\n",
            "            'modality':modality,\n            'image_meta': image_meta,\n", 1)
        dataset.write_text(text)

    collect = source / "data" / "collect_fn.py"
    text = collect.read_text()
    if "image_meta = []" not in text:
        text = text.replace("    y1x1z1_y2x2z2 = []\n", "    y1x1z1_y2x2z2 = []\n    image_meta = []\n", 1)
        text = text.replace("        y1x1z1_y2x2z2.append(sample['y1x1z1_y2x2z2'])\n",
                            "        y1x1z1_y2x2z2.append(sample['y1x1z1_y2x2z2'])\n        image_meta.append(sample['image_meta'])\n", 1)
        text = text.replace("'y1x1z1_y2x2z2':y1x1z1_y2x2z2}", "'y1x1z1_y2x2z2':y1x1z1_y2x2z2, 'image_meta':image_meta}", 1)
        collect.write_text(text)

    engine = source / "evaluate" / "inference_engine.py"
    text = engine.read_text()
    if "resample_from_to" not in text:
        text = text.replace("import nibabel as nib\n", "import nibabel as nib\nfrom nibabel.processing import resample_from_to\n", 1)
        text = text.replace("            modality = batch['modality']\n", "            modality = batch['modality']\n            image_meta = batch['image_meta']\n", 1)
        text = text.replace("            results = np.zeros((h, w, d)) # hwd\n",
            "            original_shape = tuple(image_meta['original_shape'])\n"
            "            original_affine = np.asarray(image_meta['original_affine'])\n"
            "            processed_affine = np.asarray(image_meta['processed_affine'])\n"
            "            results = np.zeros(original_shape, dtype=np.float32)\n", 1)
        text = text.replace("                results += prediction[j, :, :, :] * (j+1)   # 0 --> 1 (skip background)\n",
            "                processed_seg = nib.Nifti1Image(prediction[j, :, :, :].astype(np.uint8), processed_affine)\n"
            "                restored_seg = resample_from_to(processed_seg, (original_shape, original_affine), order=0)\n"
            "                restored_data = np.asarray(restored_seg.dataobj, dtype=np.uint8)\n"
            "                results += restored_data * (j+1)\n", 1)
        text = text.replace("                segobj = nib.nifti2.Nifti1Image(prediction[j, :, :, :], np.eye(4))\n                nib.save(segobj, f'{nib_dir}/{dataset_name}/seg_{sample_id}/{label}.nii.gz')\n",
            "                nib.save(restored_seg, f'{nib_dir}/{dataset_name}/seg_{sample_id}/{label}.nii.gz')\n", 1)
        text = text.replace("            segobj = nib.nifti2.Nifti1Image(results, np.eye(4))\n",
                            "            segobj = nib.nifti2.Nifti1Image(results, original_affine)\n", 1)
    # SAT's built-in progress bar covers model prediction, but historically
    # looked idle during the much slower per-label full-resolution restore.
    # Keep this patch idempotent so existing installations gain the progress
    # messages on the next setup run too.
    restore_loop = "            for j, label in enumerate(labels):\n"
    if "[SAT restore]" not in text:
        if restore_loop not in text:
            raise RuntimeError(f"Could not find SAT restore loop in {engine}")
        text = text.replace(
            restore_loop,
            restore_loop
            + "                print(f'[SAT restore] {j + 1}/{len(labels)}: {label}', flush=True)\n",
            1,
        )
    engine.write_text(text)


def patch_cads_for_absolute_paths(source: Path) -> None:
    """Make CADS output independent of the process working directory."""
    path = source / "cads" / "scripts" / "predict_images.py"
    text = path.read_text()
    marker = "    args = parser.parse_args()\n"
    addition = (
        "    args.input_folder = os.path.abspath(os.path.expanduser(args.input_folder))\n"
        "    args.output_folder = os.path.abspath(os.path.expanduser(args.output_folder))\n"
        "    os.makedirs(args.output_folder, exist_ok=True)\n"
    )
    if addition not in text:
        if marker not in text:
            raise RuntimeError(f"CADS parser changed; cannot patch {path}")
        path.write_text(text.replace(marker, marker + addition, 1))


def patch_cads_for_writable_temp_dir(source: Path) -> None:
    """Keep CADS preprocessing artifacts outside read-only site-packages."""
    path = source / "cads" / "dataset_utils" / "preprocessing.py"
    text = path.read_text()
    old = "        temp_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
    new = ("        temp_dir = os.environ.get('CADS_TEMP_DIR', os.path.dirname(\n"
           "            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))\n")
    if old in text:
        path.write_text(text.replace(old, new, 1).replace(
            "        temp_subdir = os.path.join(temp_dir, 'cads', 'temp_results', basename)\n",
            "        temp_subdir = os.path.join(temp_dir, 'temp_results', basename)\n", 1))


def patch_cads_output_options(source: Path) -> None:
    """Expose readable per-class and combined-mask exports in CADS."""
    path = source / "cads" / "scripts" / "predict_images.py"
    text = path.read_text()
    if "--save-per-class" in text:
        return
    marker = '    args = parser.parse_args()\n'
    options = ('    parser.add_argument("--save-per-class", action="store_true")\n'
               '    parser.add_argument("--save-combined", action="store_true")\n\n')
    text = text.replace(marker, options + marker, 1)
    text = text.replace('    from cads.utils.inference import predict\n',
                        '    from cads.utils.inference import predict\n'
                        '    from cads.dataset_utils.bodyparts_labelmaps import map_taskid_to_labelmaps\n', 1)
    text = text.replace('    task_ids.sort()\n    predict(input_images, output_seg_folder, model_folder, task_ids, folds=folds, use_cpu=args.cpu,\n',
                        '    task_ids.sort()\n    class_names = sorted({name for task_id in task_ids for name in map_taskid_to_labelmaps[task_id].values() if name != "background"})\n    predict(input_images, output_seg_folder, model_folder, task_ids, folds=folds, use_cpu=args.cpu,\n', 1)
    text = text.replace('            save_all_combined_seg=False, snapshot=False, save_separate_targets=False,\n',
                        '            save_all_combined_seg=args.save_combined, snapshot=False,\n            save_separate_targets=class_names if args.save_per_class else False,\n', 1)
    path.write_text(text)


def venv_python(path: Path, requested_python: str) -> Path:
    executable = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not executable.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run([requested_python, "-m", "venv", str(path)])
    return executable


def pip_install(python: Path, packages: list[str], index_url: str | None = None) -> None:
    command = [str(python), "-m", "pip", "install", "--upgrade", "pip"]
    run(command)
    # Keep model packages on PyPI when a separate PyTorch wheel index is used.
    torch_packages = [p for p in packages if p.split("@", 1)[0].strip().startswith("torch")]
    other_packages = [p for p in packages if p not in torch_packages]
    if torch_packages:
        command = [str(python), "-m", "pip", "install", *torch_packages]
        if index_url:
            command += ["--index-url", index_url]
        run(command)
    if other_packages:
        run([str(python), "-m", "pip", "install", *other_packages])


def download_sat_weights(python: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    run([
        str(python), "-c",
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='zzh99/SAT', local_dir={str(destination)!r}, "
        "local_dir_use_symlinks=False)",
    ])


def download_sat_text_encoder(python: Path, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    run([
        str(python), "-c",
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='FremyCompany/BioLORD-2023-C', cache_dir={str(cache_dir)!r})",
    ])


def setup_model(name: str, cfg: Config, manifest: dict) -> None:
    root = cfg.root
    source = root / "source" / name
    env_dir = cfg.env_root / name
    weights = root / "models" / name
    weights.mkdir(parents=True, exist_ok=True)
    revision = git_checkout(REPOS[name], source, update=cfg.update, revision=cfg.revisions.get(name))
    if name == "sat":
        patch_sat_for_local_biolord(source)
        patch_sat_for_original_geometry(source)
    elif name == "cads":
        patch_cads_for_absolute_paths(source)
        patch_cads_for_writable_temp_dir(source)
        patch_cads_output_options(source)
    requested_python = cfg.python_sat if name == "sat" else cfg.python_modern
    python = venv_python(env_dir, requested_python)
    entry = {"repository": REPOS[name], "revision": revision, "environment": str(env_dir), "weights": str(weights)}

    if name == "sat":
        pip_install(python, [cfg.torch_spec, "numpy==1.21.5", "monai==1.1.0", "transformers==4.21.3",
                             "nibabel==4.0.2", "einops==0.6.1", "positional_encodings==6.0.1",
                             "scipy", "pandas", "openpyxl", "huggingface_hub==0.24.7"], cfg.torch_index_url)
        dynamic_arch = source / "model" / "dynamic-network-architectures-main"
        if dynamic_arch.is_dir():
            run([str(python), "-m", "pip", "install", "-e", str(dynamic_arch)])
        if cfg.download_weights:
            download_sat_weights(python, weights)
            download_sat_text_encoder(python, cfg.root / "cache" / "huggingface")
            entry["weight_source"] = "https://huggingface.co/zzh99/SAT"
    elif name == "totalsegmentator":
        pip_install(python, [cfg.torch_spec, "TotalSegmentator @ file://" + str(source.resolve())], cfg.torch_index_url)
        total_home = weights / ".totalsegmentator"
        total_home.mkdir(parents=True, exist_ok=True)
        entry["environment_variables"] = {"TOTALSEG_HOME_DIR": str(total_home)}
        if cfg.download_weights:
            for task in cfg.totalseg_tasks:
                downloader = python.parent / "totalseg_download_weights"
                run([str(downloader), "-t", task],
                    env={**os.environ, "TOTALSEG_HOME_DIR": str(total_home)})
    elif name == "cads":
        pip_install(python, [cfg.torch_spec, "torchvision", "torchaudio", "CADS @ file://" + str(source.resolve())], cfg.torch_index_url)
        # Keep the package editable so the reproducibility patches above are
        # used by the isolated CADS environment.
        run([str(python), "-m", "pip", "install", "--no-deps", "-e", str(source)])
        cads_weights = weights / cfg.cads_license
        cads_weights.mkdir(parents=True, exist_ok=True)
        if cfg.download_weights:
            command = (
                "from cads.utils.libs import check_or_download_model_weights; "
                f"[check_or_download_model_weights(t, {cfg.cads_license!r}) for t in range(551, 560)]"
            )
            run([str(python), "-c", command], env={**os.environ, "CADS_WEIGHTS_PATH": str(weights)})
            entry["downloaded_weights"] = [str(p) for p in sorted(cads_weights.glob("Dataset*"))]
        entry["weight_license"] = cfg.cads_license
    manifest[name] = entry


def verify(cfg: Config) -> int:
    manifest_path = cfg.root / "manifest.json"
    if not manifest_path.exists():
        print(f"Missing {manifest_path}; run setup first.", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text())
    for name, info in manifest["models"].items():
        if not Path(info["environment"]).exists() or not Path(info["weights"]).exists():
            print(f"FAIL {name}: environment or weights directory is missing")
            return 1
        print(f"OK   {name} @ {info['revision']}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=[*REPOS], default=list(REPOS))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--env-root", type=Path, default=DEFAULT_ENV_ROOT)
    parser.add_argument("--python", default=shutil.which("python3.10") or sys.executable)
    parser.add_argument("--python-sat", default=None, help="Python executable for SAT (3.9-3.10 recommended)")
    parser.add_argument("--python-modern", default=None, help="Python executable for TotalSegmentator/CADS (>=3.10)")
    parser.add_argument("--torch-spec", default="torch==2.5.1")
    parser.add_argument("--torch-index-url", default=None, help="Optional PyTorch wheel index, e.g. CUDA 12.4")
    parser.add_argument("--cads-license", choices=["reference", "research", "open"], default="research")
    parser.add_argument("--totalseg-tasks", nargs="+", default=["total"], help="Tasks whose weights to prefetch")
    parser.add_argument("--skip-weights", action="store_true")
    parser.add_argument("--update", action="store_true", help="Fetch and force-update existing source checkouts")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--source-revision", action="append", default=[], metavar="MODEL=GIT_REF",
                        help="Pin a source checkout (sat, totalsegmentator or cads)")
    args = parser.parse_args()
    args.revisions = {}
    for value in args.source_revision:
        name, _, revision = value.partition("=")
        if name not in REPOS or not revision:
            parser.error(f"Invalid source revision {value!r}")
        args.revisions[name] = revision
    return args


def main() -> int:
    args = parse_args()
    cfg = Config(args.root, args.env_root, args.python, args.python_sat or args.python,
                 args.python_modern or args.python, args.torch_spec, args.torch_index_url,
                 args.cads_license, tuple(args.totalseg_tasks), not args.skip_weights, args.update, args.revisions)
    cfg.root.mkdir(parents=True, exist_ok=True)
    # Keep package/model caches out of a login node's home directory too.
    cache = cfg.root / "cache"
    os.environ.update({
        "PIP_CACHE_DIR": str(cache / "pip"),
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
    })
    if args.verify:
        return verify(cfg)
    manifest = {"root": str(cfg.root), "models": {}, "configuration": asdict(cfg)}
    manifest["configuration"]["root"] = str(cfg.root)
    for name in args.models:
        print(f"\n=== Setting up {name} ===")
        setup_model(name, cfg, manifest["models"])
        (cfg.root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"\nSetup complete. Manifest: {cfg.root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
