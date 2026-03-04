"""Create a lightweight nuScenes fixture that mimics Cosmos-Curate outputs.

This script builds a synthetic split output using existing MP4 clips so the
frontend/backend can be developed without running full cosmos-curate pipelines.

Output structure:
  <output-root>/
    split_output/
      clips/*.mp4
      metas/v0/*.json
      previews/*_0_20.webp
      ce1_embd/*.pickle
      summary.json
    dedup_output/
      kmeans_centroids.npy

Usage:
  uv run python scripts/create_nuscenes_fixture.py \
    --source-clips-path /path/to/mp4s \
    --output-root /tmp/nuscenes_fixture \
    --num-clips 40
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import shutil
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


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


def _normalize_dir(path_str: str, *, create: bool = False) -> Path:
    path = Path(path_str).expanduser().resolve()
    if create:
        path.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    return path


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
    return (
        f"<think>{base} The model reasons over traffic flow, relative motion, and road context.</think>\n"
        f"<answer>{base}</answer>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic nuScenes Cosmos-Curate fixture")
    parser.add_argument("--source-clips-path", required=True, help="Directory containing source MP4 clips")
    parser.add_argument("--output-root", default="/tmp/nuscenes_fixture", help="Fixture output root")
    parser.add_argument("--num-clips", type=int, default=40, help="Number of clips to include")
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=256,
        help="Embedding vector dimension (default matches cosmos-embed1-224p)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    source_dir = _normalize_dir(args.source_clips_path)
    output_root = _normalize_dir(args.output_root, create=True)

    split_output = _normalize_dir(str(output_root / "split_output"), create=True)
    dedup_output = _normalize_dir(str(output_root / "dedup_output"), create=True)

    clips_dir = _normalize_dir(str(split_output / "clips"), create=True)
    metas_dir = _normalize_dir(str(split_output / "metas" / "v0"), create=True)
    previews_dir = _normalize_dir(str(split_output / "previews"), create=True)
    embd_dir = _normalize_dir(str(split_output / "ce1_embd"), create=True)

    source_clips = sorted(source_dir.glob("*.mp4"))
    if not source_clips:
        raise RuntimeError(f"No .mp4 files found under {source_dir}")

    selected = source_clips[: max(1, min(args.num_clips, len(source_clips)))]

    for index, src_clip in enumerate(selected):
        clip_id = str(uuid.uuid4())
        dst_clip = clips_dir / f"{clip_id}.mp4"
        shutil.copy2(src_clip, dst_clip)

        preview_path = previews_dir / f"{clip_id}_0_20.webp"
        _make_preview(preview_path, index=index, clip_id=clip_id)

        caption = _make_caption(index)
        meta = {
            "clip_uuid": clip_id,
            "source_video": str(src_clip),
            "clip_location": str(dst_clip),
            "span": [0.0, 2.0],
            "dimensions": [1600, 900],
            "framerate": 10.0,
            "num_frames": 20,
            "aesthetic_score": round(random.uniform(4.8, 9.6), 2),
            "motion_score": round(random.uniform(3.1, 9.8), 2),
            "captions": {"cosmos_r2": caption},
        }
        (metas_dir / f"{clip_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        vec = rng.normal(loc=0.0, scale=1.0, size=(args.embedding_dim,)).astype(np.float32)
        with (embd_dir / f"{clip_id}.pickle").open("wb") as f:
            pickle.dump(vec, f)

    summary = {
        "total_videos_processed": len(selected),
        "total_clips_generated": len(selected),
        "pipeline_duration_seconds": round(2.5 + len(selected) * 0.05, 2),
        "models_used": ["transnetv2", "cosmos_r2", "cosmos_embed1_224p"],
        "embedding_algorithm": "cosmos-embed1-224p",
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
