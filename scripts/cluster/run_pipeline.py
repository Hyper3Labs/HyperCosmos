"""Run Cosmos Reason2 annotation + Cosmos Embed1 embeddings on video clips.

This script runs directly on a GPU compute node (no cosmos-curate container).
It processes video clips and produces output in cosmos-curate-compatible format
that load_cosmos_curate.py can ingest.

Output structure (under --output-dir):
    split_output/
        clips/*.mp4          (symlinks or copies from input)
        metas/v0/*.json      (per-clip metadata with captions)
        ce1_embd_parquet/*.parquet (per-clip embedding vectors)
        previews/*.webp      (preview thumbnails)
        summary.json         (pipeline summary)

Usage (on compute node):
    python run_pipeline.py \
        --input-dir /path/to/video_clips/ \
        --output-dir /path/to/output/ \
        --reason2-model nvidia/Cosmos-Reason2-8B \
        --embed-model nvidia/Cosmos-Embed1-448p
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ClipResult:
    clip_id: str
    source_video: str
    clip_path: str
    duration_span: list[float]
    dimensions: list[int]
    framerate: float
    num_frames: int
    caption: str | None = None
    embedding: np.ndarray | None = None
    preview_path: str | None = None


# ---------------------------------------------------------------------------
# Video utilities
# ---------------------------------------------------------------------------

def _probe_video(video_path: str) -> dict[str, Any]:
    """Get video metadata using decord, with PyAV fallback."""
    try:
        import decord

        reader = decord.VideoReader(video_path)
        num_frames = len(reader)
        fps = float(reader.get_avg_fps() or 0.0)
        frame = reader[0].asnumpy()
        height, width = frame.shape[:2]
        duration = num_frames / fps if fps > 0 else 0.0
        return {
            "num_frames": int(num_frames),
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
            "duration": float(duration),
        }
    except ModuleNotFoundError:
        import av

        with av.open(video_path) as container:
            stream = container.streams.video[0]
            width = int(stream.width or 0)
            height = int(stream.height or 0)
            fps = float(stream.average_rate) if stream.average_rate else 0.0
            num_frames = int(stream.frames or 0)

            if num_frames <= 0:
                num_frames = 0
                for _ in container.decode(video=0):
                    num_frames += 1

        duration = num_frames / fps if fps > 0 else 0.0
        return {
            "num_frames": int(num_frames),
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
            "duration": float(duration),
        }


def _sample_frames(video_path: str, num_frames: int = 8) -> np.ndarray:
    """Sample evenly-spaced frames from a video, return as (N, H, W, 3) uint8."""
    try:
        import decord

        reader = decord.VideoReader(video_path)
        total = len(reader)
        if total == 0:
            raise ValueError(f"Empty video: {video_path}")
        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()
        frames = reader.get_batch(indices).asnumpy()  # (N, H, W, 3)
        return frames
    except ModuleNotFoundError:
        import av

        decoded_frames: list[np.ndarray] = []
        with av.open(video_path) as container:
            for frame in container.decode(video=0):
                decoded_frames.append(frame.to_ndarray(format="rgb24"))

        total = len(decoded_frames)
        if total == 0:
            raise ValueError(f"Empty video: {video_path}")

        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()
        return np.stack([decoded_frames[i] for i in indices], axis=0)


def _create_preview(video_path: str, output_path: str) -> None:
    """Create a small webp preview from the middle frame."""
    from PIL import Image

    try:
        import decord

        reader = decord.VideoReader(video_path)
        mid_idx = len(reader) // 2
        frame = reader[mid_idx].asnumpy()
    except ModuleNotFoundError:
        frames = _sample_frames(video_path, num_frames=3)
        frame = frames[1]

    img = Image.fromarray(frame)
    img.thumbnail((320, 320))
    img.save(output_path, "WEBP", quality=80)


# ---------------------------------------------------------------------------
# Cosmos Reason2 captioning
# ---------------------------------------------------------------------------

def _load_reason2_model(model_name: str, device: str = "cuda"):
    """Load Cosmos Reason2 using transformers (Qwen3-VL architecture)."""
    import torch
    import transformers

    print(f"[Reason2] Loading model: {model_name}")
    t0 = time.time()

    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    processor = transformers.AutoProcessor.from_pretrained(model_name)

    print(f"[Reason2] Model loaded in {time.time() - t0:.1f}s")
    return model, processor


def _caption_video(
    model,
    processor,
    video_path: str,
    *,
    fps: int = 4,
    max_new_tokens: int = 512,
    prompt: str | None = None,
) -> str:
    """Run Cosmos Reason2 on a single video and return the caption text."""
    import torch

    if prompt is None:
        prompt = (
            "Describe this driving video clip in detail. "
            "Include information about the road scene, weather, traffic conditions, "
            "vehicle behavior, pedestrians, and any notable events."
        )

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a helpful assistant. Answer the question in the "
                        "following format:\n<think>\nyour reasoning\n</think>\n\n"
                        "<answer>\nyour answer\n</answer>."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "video", "video": f"file://{video_path}", "fps": fps},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        fps=fps,
    )
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_ids_trimmed = [
        out[len(inp) :] for inp, out in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    return output_text[0] if output_text else ""


# ---------------------------------------------------------------------------
# Cosmos Embed1 embeddings
# ---------------------------------------------------------------------------

def _load_embed_model(model_name: str, device: str = "cuda"):
    """Load Cosmos Embed1 model."""
    import torch
    from transformers import AutoModel, AutoProcessor

    print(f"[Embed] Loading model: {model_name}")
    t0 = time.time()

    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True
    ).to(device, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True
    )

    print(f"[Embed] Model loaded in {time.time() - t0:.1f}s")
    return model, processor


def _embed_video(
    model,
    processor,
    video_path: str,
    *,
    num_frames: int = 8,
) -> np.ndarray:
    """Compute embedding for a video clip. Returns L2-normalized float32 vector."""
    import torch

    frames = _sample_frames(video_path, num_frames=num_frames)
    # (N, H, W, C) -> (1, N, C, H, W) for BTCHW
    batch = np.transpose(np.expand_dims(frames, 0), (0, 1, 4, 2, 3))

    video_inputs = processor(videos=batch)
    video_inputs = video_inputs.to(model.device, dtype=torch.bfloat16)

    with torch.no_grad():
        video_out = model.get_video_embeddings(**video_inputs)

    embedding = video_out.visual_proj.cpu().float().numpy().squeeze()
    # L2 normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding.astype(np.float32)


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

def _find_videos(input_dir: Path) -> list[Path]:
    """Find all video files in the input directory."""
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    videos = []
    for f in sorted(input_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in extensions:
            videos.append(f)
    return videos


def _build_meta_json(result: ClipResult, clip_out_path: str) -> dict[str, Any]:
    """Build a cosmos-curate compatible metadata JSON for a clip."""
    meta: dict[str, Any] = {
        "span_uuid": result.clip_id,
        "clip_uuid": result.clip_id,
        "source_video": result.source_video,
        "clip_location": clip_out_path,
        "duration_span": result.duration_span,
        "span": result.duration_span,
        "dimensions": result.dimensions,
        "framerate": result.framerate,
        "num_frames": result.num_frames,
        "aesthetic_score": None,
        "motion_score": None,
        "windows": [
            {
                "start_frame": 0,
                "end_frame": result.num_frames,
                "cosmos_r2_caption": result.caption,
            }
        ],
        "has_caption": result.caption is not None,
        "valid": True,
    }

    if result.caption:
        meta["captions"] = {"cosmos_r2": result.caption}

    return meta


def run_pipeline(args: argparse.Namespace) -> None:
    """Main pipeline: probe clips -> caption with Reason2 -> embed with Embed1."""
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    clips_dir = output_dir / "split_output" / "clips"
    metas_dir = output_dir / "split_output" / "metas" / "v0"
    embeds_dir = output_dir / "split_output" / "ce1_embd_parquet"
    previews_dir = output_dir / "split_output" / "previews"

    for d in [clips_dir, metas_dir, embeds_dir, previews_dir]:
        d.mkdir(parents=True, exist_ok=True)

    videos = _find_videos(input_dir)
    if args.limit and args.limit > 0:
        videos = videos[: args.limit]

    print(f"Found {len(videos)} video clips in {input_dir}")

    if not videos:
        print("No videos found, exiting.")
        return

    # Phase 1: Probe all videos
    print("\n=== Phase 1: Probing videos ===")
    results: list[ClipResult] = []
    for video_path in videos:
        try:
            info = _probe_video(str(video_path))
            clip_id = str(uuid.uuid4())
            results.append(
                ClipResult(
                    clip_id=clip_id,
                    source_video=str(video_path),
                    clip_path=str(video_path),
                    duration_span=[0.0, info["duration"]],
                    dimensions=[info["width"], info["height"]],
                    framerate=info["fps"],
                    num_frames=info["num_frames"],
                )
            )
        except Exception as e:
            print(f"  SKIP {video_path.name}: {e}")

    print(f"  Probed {len(results)} clips successfully")

    # Phase 2: Copy/symlink clips + create previews
    print("\n=== Phase 2: Copying clips & creating previews ===")
    for r in results:
        clip_dst = clips_dir / f"{r.clip_id}.mp4"
        if not clip_dst.exists():
            shutil.copy2(r.clip_path, clip_dst)

        preview_path = previews_dir / f"{r.clip_id}_0_{r.num_frames}.webp"
        if not preview_path.exists():
            try:
                _create_preview(r.clip_path, str(preview_path))
                r.preview_path = str(preview_path)
            except Exception as e:
                print(f"  Preview failed for {r.clip_id}: {e}")

    # Phase 3: Caption with Cosmos Reason2
    if not args.skip_reason2:
        print(f"\n=== Phase 3: Captioning with {args.reason2_model} ===")
        reason2_model, reason2_proc = _load_reason2_model(args.reason2_model)
        for i, r in enumerate(results):
            t0 = time.time()
            try:
                caption = _caption_video(
                    reason2_model,
                    reason2_proc,
                    r.clip_path,
                    fps=args.caption_fps,
                    max_new_tokens=args.max_caption_tokens,
                    prompt=args.caption_prompt,
                )
                r.caption = caption
                elapsed = time.time() - t0
                # Truncate for display
                short = caption[:120].replace("\n", " ")
                print(f"  [{i+1}/{len(results)}] {r.clip_id[:8]}... ({elapsed:.1f}s) -> {short}...")
            except Exception as e:
                print(f"  [{i+1}/{len(results)}] FAIL {r.clip_id[:8]}...: {e}")

        # Free Reason2 GPU memory before loading Embed model
        del reason2_model, reason2_proc
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
        print("  Freed Reason2 GPU memory")
    else:
        print("\n=== Phase 3: SKIPPED (--skip-reason2) ===")

    # Phase 4: Embed with Cosmos Embed1
    if not args.skip_embed:
        print(f"\n=== Phase 4: Embedding with {args.embed_model} ===")
        embed_model, embed_proc = _load_embed_model(args.embed_model)
        for i, r in enumerate(results):
            t0 = time.time()
            try:
                emb = _embed_video(embed_model, embed_proc, r.clip_path, num_frames=8)
                r.embedding = emb
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(results)}] {r.clip_id[:8]}... ({elapsed:.1f}s) dim={emb.shape}")
            except Exception as e:
                print(f"  [{i+1}/{len(results)}] FAIL {r.clip_id[:8]}...: {e}")
        del embed_model, embed_proc
    else:
        print("\n=== Phase 4: SKIPPED (--skip-embed) ===")

    # Phase 5: Write outputs in cosmos-curate format
    print("\n=== Phase 5: Writing outputs ===")
    n_captioned = 0
    n_embedded = 0
    embed_dim: int | None = None

    for r in results:
        clip_out_path = str(clips_dir / f"{r.clip_id}.mp4")

        # Write metadata JSON
        meta = _build_meta_json(r, clip_out_path)
        meta_path = metas_dir / f"{r.clip_id}.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        if r.caption:
            n_captioned += 1

        # Write embedding parquet
        if r.embedding is not None:
            emb_path = embeds_dir / f"{r.clip_id}.parquet"
            table = pa.table(
                {
                    "id": pa.array([r.clip_id], type=pa.string()),
                    "embedding": pa.array([r.embedding.tolist()], type=pa.list_(pa.float32())),
                }
            )
            pq.write_table(table, emb_path)
            n_embedded += 1
            if embed_dim is None:
                embed_dim = r.embedding.shape[0]

    # Determine embedding algorithm name from model
    embed_algo = "cosmos-embed1-448p"
    if "224" in args.embed_model:
        embed_algo = "cosmos-embed1-224p"
    elif "336" in args.embed_model:
        embed_algo = "cosmos-embed1-336p"

    # Write summary
    summary = {
        "total_videos_processed": len(videos),
        "total_clips_generated": len(results),
        "pipeline_duration_seconds": None,
        "models_used": ["cosmos_r2", embed_algo.replace("-", "_")],
        "embedding_algorithm": embed_algo,
        "embedding_dim": embed_dim,
        "total_num_clips_passed": len(results),
        "total_num_clips_with_caption": n_captioned,
        "total_num_clips_with_embeddings": n_embedded,
        "num_input_videos": len(videos),
        "num_processed_videos": len(videos),
        "reason2_model": args.reason2_model,
        "embed_model": args.embed_model,
    }
    summary_path = output_dir / "split_output" / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone! {n_captioned} captioned, {n_embedded} embedded")
    print(f"Output: {output_dir / 'split_output'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cosmos Reason2 + Embed1 pipeline on video clips"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing input video clips (.mp4 etc.)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output root directory for cosmos-curate format artifacts",
    )
    parser.add_argument(
        "--reason2-model",
        default="nvidia/Cosmos-Reason2-8B",
        help="HuggingFace model ID for Cosmos Reason2",
    )
    parser.add_argument(
        "--embed-model",
        default="nvidia/Cosmos-Embed1-448p",
        help="HuggingFace model ID for Cosmos Embed1",
    )
    parser.add_argument(
        "--caption-fps",
        type=int,
        default=4,
        help="FPS for video sampling during captioning",
    )
    parser.add_argument(
        "--max-caption-tokens",
        type=int,
        default=512,
        help="Maximum output tokens for captioning",
    )
    parser.add_argument(
        "--caption-prompt",
        default=None,
        help="Custom prompt for captioning (default: driving scene description)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of clips to process (0 = all)",
    )
    parser.add_argument(
        "--skip-reason2",
        action="store_true",
        help="Skip Cosmos Reason2 captioning",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip Cosmos Embed1 embedding",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
