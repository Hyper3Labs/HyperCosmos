"""Compute Cosmos-Embed1 embeddings for video clips on a GPU node.

Reads clips from a directory, computes L2-normalised embeddings with
``nvidia/Cosmos-Embed1-{224,336,448}p``, and writes one ``.parquet`` file per
clip into an output directory.  The output is directly compatible with
``load_cosmos_curate.py`` (which prefers ``*_embd_parquet/*.parquet``).

Usage (on a GPU node - e.g. via ``sbatch`` or ``srun``):

    python compute_embeddings.py \
        --clips-dir /path/to/split_output/clips \
        --output-dir /path/to/split_output/ce1_embd_parquet \
        --model nvidia/Cosmos-Embed1-224p

The output directory will contain ``<clip_uuid>.parquet`` files, each with
columns ``id`` and ``embedding`` (list<float32>) where embedding dimension is
256 (224p) or 768 (336p/448p).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Frame sampling (shared with run_pipeline.py)
# ---------------------------------------------------------------------------

def _sample_frames(video_path: str, num_frames: int = 8) -> np.ndarray:
    """Sample evenly-spaced frames from a video. Returns ``(N, H, W, 3)`` uint8."""
    import decord  # noqa: PLC0415 - heavy import deferred

    reader = decord.VideoReader(video_path)
    total = len(reader)
    if total == 0:
        raise ValueError(f"Empty video: {video_path}")
    indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()
    return reader.get_batch(indices).asnumpy()


# ---------------------------------------------------------------------------
# Cosmos-Embed1
# ---------------------------------------------------------------------------

def _load_model(model_name: str, device: str = "cuda"):
    import torch  # noqa: PLC0415
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    print(f"[Embed] Loading model: {model_name}")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True,
    ).to(device, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True,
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
    """Return an L2-normalised float32 embedding vector for *video_path*."""
    import torch  # noqa: PLC0415

    frames = _sample_frames(video_path, num_frames=num_frames)
    # (N, H, W, C) -> (1, N, C, H, W) - BTCHW layout expected by the model.
    batch = np.transpose(np.expand_dims(frames, 0), (0, 1, 4, 2, 3))

    video_inputs = processor(videos=batch)
    video_inputs = video_inputs.to(model.device, dtype=torch.bfloat16)

    with torch.no_grad():
        video_out = model.get_video_embeddings(**video_inputs)

    embedding = video_out.visual_proj.cpu().float().numpy().squeeze()
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding.astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Cosmos-Embed1 embeddings for video clips",
    )
    parser.add_argument(
        "--clips-dir",
        required=True,
        help="Directory containing .mp4 clip files",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for .parquet embedding files",
    )
    parser.add_argument(
        "--model",
        default="nvidia/Cosmos-Embed1-224p",
        help="HuggingFace model ID (default: nvidia/Cosmos-Embed1-224p)",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=8,
        help="Number of frames to sample per clip (default: 8)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device for inference (default: cuda)",
    )
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    clips = sorted(clips_dir.glob("*.mp4"))
    if not clips:
        raise RuntimeError(f"No .mp4 files found in {clips_dir}")

    print(f"Found {len(clips)} clips in {clips_dir}")
    model, processor = _load_model(args.model, device=args.device)

    for idx, clip_path in enumerate(clips, 1):
        clip_id = clip_path.stem
        out_path = output_dir / f"{clip_id}.parquet"
        if out_path.exists():
            print(f"  [{idx}/{len(clips)}] skip (exists): {clip_id}")
            continue

        t0 = time.time()
        vec = _embed_video(
            model, processor, str(clip_path), num_frames=args.num_frames,
        )
        elapsed = time.time() - t0

        table = pa.table(
            {
                "id": pa.array([clip_id], type=pa.string()),
                "embedding": pa.array([vec.tolist()], type=pa.list_(pa.float32())),
            }
        )
        pq.write_table(table, out_path)

        print(f"  [{idx}/{len(clips)}] dim={vec.shape[0]} ({elapsed:.1f}s): {clip_id}")

    print(f"\nDone - wrote embeddings to {output_dir}")


if __name__ == "__main__":
    main()
