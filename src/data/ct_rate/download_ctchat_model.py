import argparse
import logging
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import enable_progress_bars


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.project_paths import MODEL_ROOT


# --- CONFIG (used as defaults if not overridden via CLI) ---
REPO_ID = "ibrahimhamamci/CT-RATE"      # e.g. "org_or_user/repo_name"
SUBFOLDER = "models/CT-CHAT/llama_3.1_70b"  # full path of the folder inside the repo
REPO_TYPE = "dataset"                   # "model", "dataset", or "space"
LOCAL_DIR = MODEL_ROOT / "CT-CHAT" / "llama_3.1_70b"
# -------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

# Make sure progress bars actually print (some environments/CI disable them by default)
enable_progress_bars()




def parse_args():
    parser = argparse.ArgumentParser(description="Download a single subfolder from a Hugging Face repo.")
    parser.add_argument("--repo-id", default=REPO_ID, help="Repo id, e.g. org_or_user/repo_name")
    parser.add_argument("--subfolder", default=SUBFOLDER, help="Subfolder inside the repo to download")
    parser.add_argument("--repo-type", default=REPO_TYPE, choices=["model", "dataset", "space"])
    parser.add_argument("--local-dir", default=LOCAL_DIR, help="Local folder to download into")
    parser.add_argument(
        "--token",
        default=os.getenv("HF_ACCESS_TOKEN") or os.getenv("HF_TOKEN"),
        help="Hugging Face access token (or set HF_TOKEN / HF_ACCESS_TOKEN env var).",
    )
    return parser.parse_args()


def check_subfolder_exists(api, repo_id, repo_type, subfolder, token):
    """List repo files and confirm the requested subfolder actually has files in it."""
    log.info("Listing files in repo %s (%s) ...", repo_id, repo_type)
    all_files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type, token=token)
    matches = [f for f in all_files if f.startswith(f"{subfolder}/")]
    log.info("Repo has %d files total; %d match subfolder '%s/'", len(all_files), len(matches), subfolder)
    if not matches:
        log.warning(
            "No files found under '%s/'. Nothing will be downloaded. "
            "Check the exact folder name -- here are some top-level paths in the repo:",
            subfolder,
        )
        top_level = sorted({f.split("/")[0] for f in all_files})[:20]
        for name in top_level:
            log.warning("  - %s", name)
    return matches


def main():
    args = parse_args()
    log.info("Args: %s", args)

    local_dir = Path(args.local_dir).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    log.info("Local target directory: %s", local_dir)

    api = HfApi(token=args.token)

    matches = check_subfolder_exists(api, args.repo_id, args.repo_type, args.subfolder, args.token)
    if not matches:
        sys.exit(1)

    log.info("Starting download of %d files ...", len(matches))
    try:
        result_path = snapshot_download(
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            allow_patterns=[f"{args.subfolder}/*"],
            local_dir=str(local_dir),
            token=args.token,
        )
    except Exception:
        log.exception("Download failed")
        sys.exit(1)

    log.info("snapshot_download reported path: %s", result_path)

    # snapshot_download preserves the repo's internal path structure, so files
    # actually end up at <local_dir>/<subfolder>/... -- verify and report that.
    nested_dir = local_dir / args.subfolder
    search_root = nested_dir if nested_dir.is_dir() else local_dir

    downloaded = sorted(p for p in search_root.rglob("*") if p.is_file())
    if not downloaded:
        log.warning("Download finished but no files were found under %s -- something is off.", search_root)
    else:
        total_bytes = sum(p.stat().st_size for p in downloaded)
        log.info("Downloaded %d files (%.2f MB) into: %s", len(downloaded), total_bytes / 1e6, search_root)
        for p in downloaded[:20]:
            log.info("  - %s (%.2f MB)", p.relative_to(search_root), p.stat().st_size / 1e6)
        if len(downloaded) > 20:
            log.info("  ... and %d more", len(downloaded) - 20)


if __name__ == "__main__":
    main()