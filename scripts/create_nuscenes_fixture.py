"""Create a lightweight nuScenes fixture that mimics Cosmos-Curate outputs.

Default behavior:
1) Uses local camera frames (default search path: ./data/hf/nuscenes/extracted).
2) Splits frames into short MP4 clips.
3) Builds fixture artifacts in a project-local artifacts directory.

Use `scripts/download_nuscenes_hf.py` to download/extract frames from Hugging Face.

Output structure:
    <output-root>/
        source_clips/*.mp4
        split_output/
            clips/*.mp4
            metas/v0/*.json
            previews/*_0_20.webp
            ce1_embd/*.pickle
            summary.json
        dedup_output/
            kmeans_centroids.npy

Example:
    uv run python scripts/create_nuscenes_fixture.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _extract_frame_from_mp4(clip_path: Path, *, time_offset: float = 0.5) -> Image.Image | None:
    """Extract a single frame from an MP4 at *time_offset* seconds.

    Returns an RGB PIL Image, or ``None`` when ffmpeg is unavailable or fails.
    """
    if shutil.which("ffmpeg") is None:
        return None
    import tempfile as _tf

    fd, tmp = _tf.mkstemp(suffix=".png")
    import os as _os

    _os.close(fd)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", str(time_offset),
                "-i", str(clip_path),
                "-frames:v", "1",
                str(tmp),
            ],
            check=True,
        )
        img = Image.open(tmp)
        img.load()
        return img.convert("RGB")
    except Exception:
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)


CAPTION_TEMPLATES = [
    (
        "The ego vehicle approaches an intersection with moderate traffic. "
        "A lead vehicle slows down near a traffic signal while pedestrians remain on the sidewalk."
    ),
    (
        "The car continues through an urban road segment with lane markers clearly visible. "
        "Oncoming traffic is sparse and no sudden hazards are observed."
    ),
    (
        "The vehicle moves past parked cars and approaches a crosswalk. "
        "A cyclist appears on the right edge of the scene and the ego car reduces speed."
    ),
    (
        "The camera captures a highway merge with multiple vehicles changing lanes. "
        "The ego vehicle keeps steady distance and follows lane guidance."
    ),
]

def _default_output_root() -> Path:
    return Path.cwd() / "artifacts" / "nuscenes_fixture"


def _default_source_frames_root() -> Path:
    return Path.cwd() / "data" / "hf" / "nuscenes" / "extracted"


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
    jpgs = any(path.glob("*.jpg"))
    pngs = any(path.glob("*.png"))
    if jpgs or pngs:
        return path
    return _find_cam_front_frames(path)


def _build_mp4_clips_from_frames(
    *,
    frames_dir: Path,
    output_dir: Path,
    num_clips: int,
    frames_per_clip: int,
    stride: int,
    fps: int,
    width: int,
    height: int,
) -> list[Path]:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required but was not found in PATH")

    frames = sorted(frames_dir.glob("*.jpg"))
    if not frames:
        frames = sorted(frames_dir.glob("*.png"))
    if len(frames) < frames_per_clip:
        raise RuntimeError(
            f"Not enough frames in {frames_dir}. Need >= {frames_per_clip}, got {len(frames)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("*.mp4"):
        old.unlink()

    work_root = output_dir.parent / "_frame_windows"
    work_root.mkdir(parents=True, exist_ok=True)

    max_possible = 1 + (len(frames) - frames_per_clip) // max(1, stride)
    clips_to_make = min(num_clips, max_possible)

    for clip_idx in range(clips_to_make):
        start = clip_idx * stride
        chunk = frames[start : start + frames_per_clip]
        if len(chunk) < frames_per_clip:
            break

        clip_work = work_root / f"clip_{clip_idx + 1:03d}"
        if clip_work.exists():
            shutil.rmtree(clip_work)
        clip_work.mkdir(parents=True, exist_ok=True)

        for frame_idx, src in enumerate(chunk, start=1):
            dst = clip_work / f"{frame_idx:04d}{src.suffix.lower()}"
            dst.symlink_to(src)

        extension = chunk[0].suffix.lower()
        out_mp4 = output_dir / f"clip_{clip_idx + 1:03d}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(clip_work / f"%04d{extension}"),
            "-vf",
            (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            ),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    clips = sorted(output_dir.glob("*.mp4"))
    if not clips:
        raise RuntimeError(f"No MP4 clips were generated in: {output_dir}")
    return clips


def _resolve_source_clips(args: argparse.Namespace, output_root: Path) -> list[Path]:
    if args.source_clips_path:
        source_dir = _normalize_dir(args.source_clips_path)
        clips = sorted(source_dir.glob("*.mp4"))
        if not clips:
            raise RuntimeError(f"No .mp4 files found under {source_dir}")
        return clips

    frames_dir: Path | None = None

    if args.source_frames_path:
        explicit_root = _normalize_dir(args.source_frames_path)
        frames_dir = _resolve_frames_dir(explicit_root)
    else:
        fallback_candidates = [
            _default_source_frames_root(),
            Path.home() / "nuscenes" / "sweeps" / "CAM_FRONT",
            Path.home() / "nuscenes" / "samples" / "CAM_FRONT",
        ]
        for candidate in fallback_candidates:
            if not candidate.exists():
                continue
            try:
                frames_dir = _resolve_frames_dir(candidate)
                break
            except FileNotFoundError:
                continue

    if frames_dir is None:
        raise RuntimeError(
            "No source frames found. Run `uv run python scripts/download_nuscenes_hf.py`, "
            "or provide --source-frames-path / --source-clips-path."
        )

    source_clips_dir = _normalize_dir(output_root / args.source_clips_dirname, create=True)
    print(f"Building MP4 source clips from frames in: {frames_dir}")
    clips = _build_mp4_clips_from_frames(
        frames_dir=frames_dir,
        output_dir=source_clips_dir,
        num_clips=args.num_clips,
        frames_per_clip=args.frames_per_clip,
        stride=args.stride,
        fps=args.fps,
        width=args.clip_width,
        height=args.clip_height,
    )
    return clips


def _make_preview(path: Path, *, index: int, clip_id: str) -> None:
    width, height = 640, 360
    img = Image.new("RGB", (width, height), color=(20 + (index * 17) % 120, 40, 70 + (index * 11) % 120))
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, width - 16, height - 16), outline=(255, 255, 255), width=2)
    draw.text((28, 28), f"nuScenes Fixture Clip {index + 1}", fill=(255, 255, 255))
    draw.text((28, 60), clip_id[:18], fill=(220, 220, 220))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "WEBP", quality=92)


def _make_caption(index: int) -> str:
    base = CAPTION_TEMPLATES[index % len(CAPTION_TEMPLATES)]
    reasoning = f"{base} The model reasons over traffic flow, relative motion, and road context."
    return (
        "<think>\n"
        f"{reasoning}\n"
        "</think>\n\n"
        "<answer>\n"
        f"{base}\n"
        "</answer>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic nuScenes Cosmos-Curate fixture")
    parser.add_argument(
        "--source-clips-path",
        default=None,
        help="Directory containing source MP4 clips (skips frame download/splitting)",
    )
    parser.add_argument(
        "--source-frames-path",
        default=None,
        help="Directory containing source frames or a parent directory with CAM_FRONT frames",
    )
    parser.add_argument(
        "--output-root",
        default=str(_default_output_root()),
        help="Fixture output root (default: ./artifacts/nuscenes_fixture)",
    )
    parser.add_argument(
        "--source-clips-dirname",
        default="source_clips",
        help="Subdirectory under output root where generated source clips are written",
    )
    parser.add_argument("--num-clips", type=int, default=40, help="Number of clips to include")
    parser.add_argument("--frames-per-clip", type=int, default=20, help="Frame window size per generated clip")
    parser.add_argument("--stride", type=int, default=12, help="Frame stride between clip windows")
    parser.add_argument("--fps", type=int, default=10, help="Target fps for generated clips")
    parser.add_argument("--clip-width", type=int, default=640, help="Generated clip width")
    parser.add_argument("--clip-height", type=int, default=360, help="Generated clip height")
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=256,
        help="Embedding vector dimension (default matches cosmos-embed1-224p)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--real-embeddings",
        action="store_true",
        default=False,
        help="Compute real embeddings from video frames (CLIP via EmbedAnything, runs on CPU)",
    )
    parser.add_argument(
        "--cosmos-embed",
        action="store_true",
        default=False,
        help="Compute Cosmos-Embed1 embeddings from video clips (requires CUDA GPU + decord)",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help=(
            "HuggingFace model ID for embeddings. "
            "Defaults to 'nvidia/Cosmos-Embed1-224p' when --cosmos-embed is set, "
            "'openai/clip-vit-base-patch32' when --real-embeddings is set."
        ),
    )
    parser.add_argument(
        "--real-previews",
        action="store_true",
        default=False,
        help="Extract real preview frames from source clips instead of synthetic placeholders",
    )
    args = parser.parse_args()

    # Resolve embedding model default
    if args.embedding_model is None:
        if args.cosmos_embed:
            args.embedding_model = "nvidia/Cosmos-Embed1-224p"
        elif args.real_embeddings:
            args.embedding_model = "openai/clip-vit-base-patch32"

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    output_root = _normalize_dir(args.output_root, create=True)
    source_clips = _resolve_source_clips(args, output_root)

    split_output = _normalize_dir(str(output_root / "split_output"), create=True)
    dedup_output = _normalize_dir(str(output_root / "dedup_output"), create=True)

    clips_dir = _normalize_dir(str(split_output / "clips"), create=True)
    metas_dir = _normalize_dir(str(split_output / "metas" / "v0"), create=True)
    previews_dir = _normalize_dir(str(split_output / "previews"), create=True)
    embd_dir = _normalize_dir(str(split_output / "ce1_embd"), create=True)

    selected = source_clips[: max(1, min(args.num_clips, len(source_clips)))]

    # ---------- Embedding compute setup ----------
    embedding_computer = None  # EmbedAnything (CLIP, CPU)
    cosmos_model = None  # Cosmos-Embed1 (GPU)
    cosmos_processor = None

    if args.cosmos_embed:
        # Cosmos-Embed1 – needs CUDA + decord + transformers
        _has_cuda = False
        try:
            import torch  # noqa: E402

            _has_cuda = torch.cuda.is_available()
        except ImportError:
            pass

        if not _has_cuda:
            print(
                "WARNING: --cosmos-embed requires CUDA + torch. "
                "Falling back to random embeddings. "
                "Run this command on a CUDA-capable GPU node to compute real embeddings."
            )
        else:
            from transformers import AutoModel, AutoProcessor  # noqa: E402

            print(f"Loading Cosmos-Embed1 model: {args.embedding_model}")
            cosmos_model = AutoModel.from_pretrained(
                args.embedding_model, trust_remote_code=True,
            ).to("cuda", dtype=torch.bfloat16)
            cosmos_processor = AutoProcessor.from_pretrained(
                args.embedding_model, trust_remote_code=True,
            )
            print("Cosmos-Embed1 model loaded.")

    elif args.real_embeddings:
        from hyperview.embeddings.compute import EmbeddingComputer  # noqa: E402

        embedding_computer = EmbeddingComputer(model=args.embedding_model)
        print(f"Computing real embeddings with model: {args.embedding_model}")

    for index, src_clip in enumerate(selected):
        clip_id = str(uuid.uuid4())
        dst_clip = clips_dir / f"{clip_id}.mp4"
        shutil.copy2(src_clip, dst_clip)

        preview_path = previews_dir / f"{clip_id}_0_20.webp"
        real_frame: Image.Image | None = None
        if args.real_previews or args.real_embeddings:
            real_frame = _extract_frame_from_mp4(dst_clip, time_offset=0.5)

        if args.real_previews and real_frame is not None:
            thumb = real_frame.copy()
            thumb.thumbnail((640, 360), Image.LANCZOS)
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            thumb.save(preview_path, "WEBP", quality=92)
        else:
            _make_preview(preview_path, index=index, clip_id=clip_id)

        # --- Cosmos-Embed1 path (GPU, directly from video) ---
        if cosmos_model is not None:
            import torch  # noqa: E402

            import decord  # noqa: E402

            reader = decord.VideoReader(str(dst_clip))
            total = len(reader)
            indices = np.linspace(0, total - 1, 8, dtype=int).tolist()
            frames = reader.get_batch(indices).asnumpy()  # (8, H, W, 3)
            batch = np.transpose(np.expand_dims(frames, 0), (0, 1, 4, 2, 3))  # (1,8,3,H,W)

            video_inputs = cosmos_processor(videos=batch)
            video_inputs = video_inputs.to(cosmos_model.device, dtype=torch.bfloat16)
            with torch.no_grad():
                video_out = cosmos_model.get_video_embeddings(**video_inputs)
            vec = video_out.visual_proj.cpu().float().numpy().squeeze()
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vec = vec.astype(np.float32)
            print(f"  [{index + 1}/{len(selected)}] cosmos-embed1 dim={vec.shape[0]} for {clip_id[:12]}…")

            # Also extract a real preview while we have decord loaded
            if not (args.real_previews and real_frame is not None):
                mid_frame = reader[total // 2].asnumpy()
                thumb = Image.fromarray(mid_frame)
                thumb.thumbnail((640, 360), Image.LANCZOS)
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                thumb.save(preview_path, "WEBP", quality=92)

        caption = _make_caption(index)
        span = [0.0, 2.0]
        start_frame = 0
        end_frame = 20
        meta = {
            "span_uuid": clip_id,
            "clip_uuid": clip_id,
            "source_video": str(src_clip),
            "clip_location": str(dst_clip),
            "duration_span": span,
            "span": span,
            "dimensions": [1600, 900],
            "framerate": 10.0,
            "num_frames": end_frame,
            "aesthetic_score": round(random.uniform(4.8, 9.6), 2),
            "motion_score": round(random.uniform(3.1, 9.8), 2),
            "windows": [
                {
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "cosmos_r2_caption": caption,
                }
            ],
            "has_caption": True,
            "valid": True,
            "captions": {"cosmos_r2": caption},
        }
        (metas_dir / f"{clip_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if embedding_computer is not None and real_frame is not None:
            import os as _os
            import tempfile as _tf

            fd, tmp_png = _tf.mkstemp(suffix=".png")
            _os.close(fd)
            try:
                real_frame.save(tmp_png, format="PNG")
                vec = embedding_computer._embed_file(tmp_png)  # noqa: SLF001
            finally:
                Path(tmp_png).unlink(missing_ok=True)
            print(f"  [{index + 1}/{len(selected)}] real embedding dim={vec.shape[0]} for {clip_id[:12]}…")
        elif cosmos_model is None:
            # No real model available – generate random placeholder
            vec = rng.normal(loc=0.0, scale=1.0, size=(args.embedding_dim,)).astype(np.float32)
        with (embd_dir / f"{clip_id}.pickle").open("wb") as f:
            pickle.dump(vec, f)

    emb_algo = "cosmos-embed1-224p"  # default: report as cosmos-embed1
    models_used = ["transnetv2", "cosmos_r2"]
    if args.cosmos_embed and cosmos_model is not None:
        emb_algo = args.embedding_model
        models_used.append(args.embedding_model)
    elif args.real_embeddings:
        emb_algo = args.embedding_model
        models_used.append(args.embedding_model)
    else:
        models_used.append("cosmos_embed1_224p")
    summary = {
        "total_videos_processed": len(selected),
        "total_clips_generated": len(selected),
        "pipeline_duration_seconds": round(2.5 + len(selected) * 0.05, 2),
        "models_used": models_used,
        "embedding_algorithm": emb_algo,
        "total_num_clips_passed": len(selected),
        "total_num_clips_with_caption": len(selected),
        "total_num_clips_with_embeddings": len(selected),
        "num_input_videos": len(selected),
        "num_processed_videos": len(selected),
        "pipeline_run_time": round(0.2 + len(selected) * 0.02, 2),
        "total_video_duration": float(len(selected) * 2),
        "total_clip_duration": float(len(selected) * 2),
    }
    (split_output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    np.save(dedup_output / "kmeans_centroids.npy", rng.normal(size=(4, args.embedding_dim)).astype(np.float32))

    print(f"Created fixture at: {output_root}")
    print(f"Clips: {len(selected)}")


if __name__ == "__main__":
    main()
