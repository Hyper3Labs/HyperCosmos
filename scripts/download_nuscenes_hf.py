"""Download and extract nuScenes frames from Hugging Face.

Usage:
    uv run python scripts/download_nuscenes_hf.py
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import tarfile
import zipfile
from pathlib import Path

DEFAULT_HF_REPO_ID = "Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT"
DEFAULT_HF_ARCHIVE = "samples.zip"


def _default_download_dir() -> Path:
    return Path.cwd() / "data" / "hf" / "nuscenes"


def _default_extract_dir() -> Path:
    return _default_download_dir() / "extracted"


def _normalize_dir(path_like: str | Path, *, create: bool = False) -> Path:
    path = Path(path_like).expanduser().resolve()
    if create:
        path.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    return path


def _find_cam_front_frames(root: Path) -> Path:
    direct_candidates = [
        root / "sweeps" / "CAM_FRONT",
        root / "samples" / "CAM_FRONT",
        root / "CAM_FRONT",
    ]
    for candidate in direct_candidates:
        if candidate.exists() and any(candidate.glob("*.jpg")):
            return candidate

    for candidate in sorted(root.rglob("CAM_FRONT")):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate

    raise FileNotFoundError(f"Could not find CAM_FRONT jpg frames under: {root}")


def _resolve_frames_dir(path: Path) -> Path:
    if any(path.glob("*.jpg")) or any(path.glob("*.png")):
        return path
    return _find_cam_front_frames(path)


def _try_link_existing_local_frames(extract_dir: Path) -> Path | None:
    local_candidates = [
        Path.home() / "nuscenes" / "sweeps" / "CAM_FRONT",
        Path.home() / "nuscenes" / "samples" / "CAM_FRONT",
        Path.home() / "nuscenes",
    ]

    for candidate in local_candidates:
        if not candidate.exists():
            continue

        try:
            local_frames = _resolve_frames_dir(candidate)
        except FileNotFoundError:
            continue

        target = extract_dir / "CAM_FRONT"
        if target.exists() or target.is_symlink():
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)

        try:
            target.symlink_to(local_frames, target_is_directory=True)
        except OSError:
            continue

        try:
            return _find_cam_front_frames(extract_dir)
        except FileNotFoundError:
            continue

    return None


def _extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(extract_dir)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as tf:
            tf.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported archive format: {archive_path}")

    return _find_cam_front_frames(extract_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract nuScenes Hugging Face archive")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help="Hugging Face dataset repo ID")
    parser.add_argument("--archive", default=DEFAULT_HF_ARCHIVE, help="Archive filename in the dataset repo")
    parser.add_argument(
        "--download-dir",
        default=str(_default_download_dir()),
        help="Where to store downloaded archive (default: ./data/hf/nuscenes)",
    )
    parser.add_argument(
        "--extract-dir",
        default=str(_default_extract_dir()),
        help="Where to extract the archive (default: ./data/hf/nuscenes/extracted)",
    )
    parser.add_argument(
        "--force-extract",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force extraction even if CAM_FRONT frames are already present",
    )
    args = parser.parse_args()

    download_dir = _normalize_dir(args.download_dir, create=True)
    extract_dir = _normalize_dir(args.extract_dir, create=True)

    if not args.force_extract:
        try:
            frames_dir = _find_cam_front_frames(extract_dir)
            print(f"Frames already extracted at: {frames_dir}")
            return
        except FileNotFoundError:
            pass

        reused_frames = _try_link_existing_local_frames(extract_dir)
        if reused_frames is not None:
            print(f"Reused local frames at: {reused_frames}")
            return

    try:
        hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "huggingface_hub is required. Install dependencies with `uv sync` before running this script."
        ) from exc

    print(f"Downloading {args.archive} from {args.repo_id} to {download_dir} ...")
    archive_path = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            filename=args.archive,
            repo_type="dataset",
            local_dir=str(download_dir),
        )
    ).resolve()

    print(f"Extracting archive into {extract_dir} ...")
    frames_dir = _extract_archive(archive_path, extract_dir)

    print(f"Archive downloaded: {archive_path}")
    print(f"Frames extracted at: {frames_dir}")


if __name__ == "__main__":
    main()
