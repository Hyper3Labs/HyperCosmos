"""Load Cosmos-Curate outputs into HyperView for hackathon demos.

This script builds a HyperView dataset directly from Cosmos-Curate artifacts:
- split output metadata (`metas/v0/*.json` or `metas_jsonl/v0/*.jsonl`)
- split output embeddings parquet (`*_embd_parquet/*.parquet`)
- optional dedup output (`extraction/semdedup_pruning_tables/*.parquet`)

It then:
1) adds clip samples with preview thumbnails,
2) imports precomputed embeddings as a HyperView space,
3) computes Euclidean (and optional Poincaré) 2D layouts,
4) launches HyperView.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import hyperview as hv
from hyperview.core.sample import SAMPLE_TAGS_METADATA_KEY, Sample, normalize_tags
from hyperview.storage.schema import make_layout_key


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    filepath: str
    label: str | None
    metadata: dict[str, Any]
    thumbnail_base64: str | None = None


def _normalize_embedding_algorithm(raw_name: str | None) -> str:
    name = (raw_name or "").strip().lower().replace("_", "-")
    aliases = {
        "internvideo2-mm": "internvideo2",
        "iv2": "internvideo2",
        "cosmos-embed1": "cosmos-embed1-224p",
        # HuggingFace model IDs → short canonical names
        "nvidia/cosmos-embed1-224p": "cosmos-embed1-224p",
        "nvidia/cosmos-embed1-336p": "cosmos-embed1-336p",
        "nvidia/cosmos-embed1-448p": "cosmos-embed1-448p",
    }
    return aliases.get(name, name)


def _infer_embedding_algorithm(split_output_path: Path, split_summary: dict[str, Any]) -> str:
    summary_value = _normalize_embedding_algorithm(split_summary.get("embedding_algorithm"))
    if summary_value:
        return summary_value

    for model_name in split_summary.get("models_used", []) or []:
        model_norm = _normalize_embedding_algorithm(str(model_name))
        if "cosmos-embed1" in model_norm:
            if model_norm == "cosmos-embed1":
                return "cosmos-embed1-224p"
            return model_norm
        if "internvideo2" in model_norm:
            return "internvideo2"

    if (split_output_path / "ce1_embd_parquet").exists() or (split_output_path / "ce1_embd").exists():
        return "cosmos-embed1-224p"
    if (split_output_path / "iv2_embd_parquet").exists() or (split_output_path / "iv2_embd").exists():
        return "internvideo2"

    raise ValueError(
        "Could not infer embedding algorithm from split summary or directory structure. "
        "Expected summary.embedding_algorithm/models_used or one of ce1_embd[_parquet]/iv2_embd[_parquet]."
    )


def _normalize_path(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _embedding_parquet_dir(split_output_path: Path, embedding_algorithm: str) -> Path:
    algo = _normalize_embedding_algorithm(embedding_algorithm)
    if algo == "internvideo2":
        return split_output_path / "iv2_embd_parquet"
    if algo.startswith("cosmos-embed1"):
        return split_output_path / "ce1_embd_parquet"
    # For arbitrary models, try a named dir first, fall back to ce1_embd_parquet.
    candidate = split_output_path / f"{algo.replace('/', '_')}_embd_parquet"
    if candidate.exists():
        return candidate
    fallback = split_output_path / "ce1_embd_parquet"
    if fallback.exists():
        return fallback
    return candidate


def _embedding_pickle_dir(split_output_path: Path, embedding_algorithm: str) -> Path:
    algo = _normalize_embedding_algorithm(embedding_algorithm)
    if algo == "internvideo2":
        return split_output_path / "iv2_embd"
    if algo.startswith("cosmos-embed1"):
        return split_output_path / "ce1_embd"
    # For arbitrary models, try a named dir first, fall back to ce1_embd.
    candidate = split_output_path / f"{algo.replace('/', '_')}_embd"
    if candidate.exists():
        return candidate
    fallback = split_output_path / "ce1_embd"
    if fallback.exists():
        return fallback
    return candidate


def _embedding_model_id(embedding_algorithm: str) -> str:
    algo = _normalize_embedding_algorithm(embedding_algorithm)
    mapping = {
        "cosmos-embed1-224p": "nvidia/Cosmos-Embed1-224p",
        "cosmos-embed1-336p": "nvidia/Cosmos-Embed1-336p",
        "cosmos-embed1-448p": "nvidia/Cosmos-Embed1-448p",
        "internvideo2": "OpenGVLab/InternVideo2-Stage2_1B-224p-f4",
    }
    return mapping.get(algo, embedding_algorithm)


def _expected_embedding_dim(embedding_algorithm: str) -> int | None:
    algo = _normalize_embedding_algorithm(embedding_algorithm)
    expected = {
        "cosmos-embed1-224p": 256,
        "cosmos-embed1-336p": 768,
        "cosmos-embed1-448p": 768,
    }
    return expected.get(algo)


def _dedup_summary_path(dedup_output_path: Path, dedup_eps: float) -> Path:
    tag = f"{dedup_eps:.6g}".rstrip("0").rstrip(".")
    return dedup_output_path / "extraction" / f"dedup_summary_{tag}.csv"


def _load_dedup_maps(dedup_output_path: Path, dedup_eps: float) -> tuple[dict[str, bool], dict[str, float]]:
    keep_map: dict[str, bool] = {}
    score_map: dict[str, float] = {}
    pruning_dir = dedup_output_path / "extraction" / "semdedup_pruning_tables"
    if not pruning_dir.exists():
        return keep_map, score_map

    threshold = 1.0 - dedup_eps
    for parquet_path in sorted(pruning_dir.glob("cluster_*.parquet")):
        table = pq.read_table(parquet_path, columns=["id", "cosine_sim_score"])
        ids = table.column("id").to_pylist()
        scores = table.column("cosine_sim_score").to_pylist()
        for clip_id, score in zip(ids, scores):
            if clip_id is None or score is None:
                continue
            clip_id_str = str(clip_id)
            score_f = float(score)
            keep_map[clip_id_str] = score_f <= threshold
            score_map[clip_id_str] = score_f
    return keep_map, score_map


def _select_caption(window: dict[str, Any], caption_field: str | None) -> str | None:
    if caption_field and caption_field in window:
        value = window.get(caption_field)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for key, value in window.items():
        if key.endswith("_caption") and isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _select_caption_from_row(row: dict[str, Any], caption_field: str | None) -> str | None:
    windows = row.get("windows") or []
    first_window = windows[0] if isinstance(windows, list) and windows else {}
    if isinstance(first_window, dict):
        caption = _select_caption(first_window, caption_field)
        if caption:
            return caption

    captions_obj = row.get("captions")
    if isinstance(captions_obj, dict):
        preferred_keys = [caption_field] if caption_field else []
        preferred_keys += ["cosmos_r2", "cosmos_r2_caption", "caption", "default"]

        for key in preferred_keys:
            if not key:
                continue
            value = captions_obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        for value in captions_obj.values():
            if isinstance(value, str) and value.strip():
                return value.strip()

    for key in ("caption", "first_caption", "cosmos_r2_caption"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return None


def _extract_reasoning_and_answer(caption_text: str | None) -> tuple[str | None, str | None]:
    if not caption_text:
        return None, None

    text = caption_text.strip()
    if not text:
        return None, None

    lowered = text.lower()

    reasoning: str | None = None
    answer: str | None = None

    think_start = lowered.find("<think>")
    think_end = lowered.find("</think>")
    answer_start = lowered.find("<answer>")
    answer_end = lowered.find("</answer>")

    if think_start != -1:
        section_start = think_start + len("<think>")
        section_end_candidates = [
            idx
            for idx in (think_end, answer_start)
            if idx != -1 and idx > section_start
        ]
        section_end = min(section_end_candidates) if section_end_candidates else len(text)
        reasoning = text[section_start:section_end].strip() or None

    if answer_start != -1:
        section_start = answer_start + len("<answer>")
        section_end = answer_end if answer_end != -1 and answer_end > section_start else len(text)
        answer = text[section_start:section_end].strip() or None

    if answer is None:
        cleaned = text

        # If we have a think section but no parsable answer section, remove it first.
        if think_start != -1:
            if think_end != -1 and think_end > think_start:
                cleaned = cleaned[:think_start] + cleaned[think_end + len("</think>") :]
            elif answer_start != -1 and answer_start > think_start:
                cleaned = cleaned[:think_start] + cleaned[answer_start:]
            else:
                cleaned = cleaned[:think_start]

        cleaned = re.sub(r"</?\\s*(think|answer)\\s*>", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\\s+", " ", cleaned).strip()
        answer = cleaned or text

    return reasoning, answer


def _resolve_clip_video_path(*, split_output_path: Path, clip_id: str, clip_location: Any) -> str | None:
    candidates: list[Path] = []

    if isinstance(clip_location, str) and clip_location.strip():
        raw_path = Path(clip_location.strip()).expanduser()
        candidates.append(raw_path if raw_path.is_absolute() else split_output_path / raw_path)

    candidates.append(split_output_path / "clips" / f"{clip_id}.mp4")

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return str(candidate.resolve())

    if candidates:
        # Keep a normalized absolute path for debuggability even when file is missing.
        return str(candidates[0].resolve())

    return None


def _infer_scene_type_label(*, caption_answer: str | None, caption_text: str | None) -> str | None:
    text = (caption_answer or caption_text or "").strip().lower()
    if not text:
        return None

    def _has_any(keywords: tuple[str, ...]) -> bool:
        return any(keyword in text for keyword in keywords)

    if _has_any((
        "highway merge",
        "merge lane",
        "merging",
        "on-ramp",
        "off-ramp",
        "freeway",
        "highway",
        "expressway",
    )):
        return "highway-merge"

    if _has_any((
        "crosswalk",
        "zebra crossing",
        "pedestrian crossing",
        "pedestrians crossing",
    )):
        return "crosswalk"

    if _has_any((
        "intersection",
        "junction",
        "traffic signal",
        "traffic light",
        "no turn on red",
        "turn lane",
    )):
        return "intersection"

    if _has_any((
        "urban road",
        "city street",
        "street",
        "road",
        "lane",
        "lane marker",
        "oncoming traffic",
        "vehicle",
        "cars",
        "bus",
        "truck",
        "pedestrian",
    )):
        return "urban-road"

    return None


def _default_label(
    *,
    label_mode: str,
    source_video: str,
    keep_flag: bool | None,
    caption: str | None,
    caption_answer: str | None,
) -> str:
    if label_mode == "dedup-status":
        if keep_flag is True:
            return "kept"
        if keep_flag is False:
            return "removed"
        return "unknown"

    if label_mode == "scene-type":
        scene_label = _infer_scene_type_label(caption_answer=caption_answer, caption_text=caption)
        if scene_label:
            return scene_label
        if (caption_answer or caption):
            # Favor a broad, useful road-scene bucket over unknown for captioned clips.
            return "urban-road"
        return "unknown"

    return Path(source_video).stem or "unknown"


def _iter_clip_metadata_rows(split_output_path: Path) -> list[dict[str, Any]]:
    metas_dir = split_output_path / "metas" / "v0"
    metas_jsonl_dir = split_output_path / "metas_jsonl" / "v0"

    rows: list[dict[str, Any]] = []
    if metas_dir.exists():
        for json_path in sorted(metas_dir.glob("*.json")):
            rows.append(_read_json(json_path))
        return rows

    if metas_jsonl_dir.exists():
        for jsonl_path in sorted(metas_jsonl_dir.glob("*.jsonl")):
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return rows

    raise FileNotFoundError(
        "No clip metadata found. Expected one of: "
        f"{metas_dir} or {metas_jsonl_dir}."
    )


def _placeholder_image(split_output_path: Path) -> Path:
    placeholder_path = split_output_path / "_hyperview_placeholder.jpg"
    if not placeholder_path.exists():
        placeholder_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (96, 96), color=(35, 35, 35)).save(placeholder_path, "JPEG", quality=92)
    return placeholder_path


def _thumbnail_base64_from_image(path: Path, fallback: Path) -> str | None:
    for candidate in (path, fallback):
        try:
            with Image.open(candidate) as img:
                if img.mode in ("RGBA", "P"):
                    img = img.convert("RGB")
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=85)
                return base64.b64encode(buffer.getvalue()).decode("utf-8")
        except Exception:
            continue
    return None


def _build_clip_records(
    *,
    split_output_path: Path,
    metadata_rows: list[dict[str, Any]],
    dedup_keep_map: dict[str, bool],
    dedup_score_map: dict[str, float],
    caption_field: str | None,
    label_mode: str,
    max_samples: int,
    allow_placeholder: bool,
) -> list[ClipRecord]:
    records: list[ClipRecord] = []
    placeholder_path = _placeholder_image(split_output_path)
    previews_dir = split_output_path / "previews"

    for row in metadata_rows:
        clip_id = str(row.get("span_uuid") or row.get("clip_uuid") or row.get("id") or "").strip()
        if not clip_id:
            continue

        windows = row.get("windows") or []
        first_window = windows[0] if windows else {}
        start_frame = first_window.get("start_frame") if isinstance(first_window, dict) else None
        end_frame = first_window.get("end_frame") if isinstance(first_window, dict) else None
        if start_frame is None or end_frame is None:
            num_frames = row.get("num_frames")
            if isinstance(num_frames, int) and num_frames > 0:
                start_frame = 0
                end_frame = num_frames

        preview_path: Path | None = None
        if start_frame is not None and end_frame is not None:
            nested_candidate = previews_dir / clip_id / f"{start_frame}_{end_frame}.webp"
            flat_candidate = previews_dir / f"{clip_id}_{start_frame}_{end_frame}.webp"
            if nested_candidate.exists():
                preview_path = nested_candidate
            elif flat_candidate.exists():
                preview_path = flat_candidate

        if preview_path is None:
            flat_matches = sorted(previews_dir.glob(f"{clip_id}_*.webp"))
            if flat_matches:
                preview_path = flat_matches[0]

        if preview_path is None:
            nested_matches = sorted((previews_dir / clip_id).glob("*.webp")) if (previews_dir / clip_id).exists() else []
            if nested_matches:
                preview_path = nested_matches[0]

        if preview_path is None and allow_placeholder:
            preview_path = placeholder_path
        if preview_path is None:
            continue

        source_video = str(row.get("source_video", ""))
        clip_location = row.get("clip_location")
        video_path = _resolve_clip_video_path(
            split_output_path=split_output_path,
            clip_id=clip_id,
            clip_location=clip_location,
        ) or ""

        keep_flag = dedup_keep_map.get(clip_id)
        cosine_sim_score = dedup_score_map.get(clip_id)
        caption = _select_caption_from_row(row, caption_field)
        caption_reasoning, caption_answer = _extract_reasoning_and_answer(caption)

        span = row.get("duration_span")
        if span is None:
            span = row.get("span")

        metadata = {
            "clip_id": clip_id,
            "source_video": source_video,
            "clip_location": clip_location,
            "video_path": video_path or None,
            "duration_span": span,
            "span": row.get("span"),
            "window_count": len(windows),
            "first_caption": caption,
            "caption_raw": caption,
            "caption_answer": caption_answer,
            "caption_reasoning": caption_reasoning,
            "has_caption": bool(row.get("has_caption", False) or caption),
            "aesthetic_score": row.get("aesthetic_score"),
            "motion_score": row.get("motion_score"),
            "dimensions": row.get("dimensions"),
            "framerate": row.get("framerate"),
            "num_frames": row.get("num_frames"),
            "dedup_keep": keep_flag,
            "dedup_status": "kept" if keep_flag is True else ("removed" if keep_flag is False else "unknown"),
            "cosine_sim_score": cosine_sim_score,
            "dedup_cosine_similarity": cosine_sim_score,
            "preview_path": str(preview_path),
            "preview_is_placeholder": preview_path == placeholder_path,
        }

        label = _default_label(
            label_mode=label_mode,
            source_video=source_video,
            keep_flag=keep_flag,
            caption=caption,
            caption_answer=caption_answer,
        )
        sample_filepath = video_path or str(preview_path)

        records.append(
            ClipRecord(
                clip_id=clip_id,
                filepath=sample_filepath,
                label=label,
                metadata=metadata,
                thumbnail_base64=_thumbnail_base64_from_image(preview_path, placeholder_path),
            )
        )

        if max_samples > 0 and len(records) >= max_samples:
            break

    return records


def _score_bucket(value: Any, *, prefix: str) -> str | None:
    if not isinstance(value, (int, float)):
        return None

    score = float(value)
    if not np.isfinite(score):
        return None

    if score >= 7.0:
        return f"{prefix}/high"
    if score >= 4.0:
        return f"{prefix}/medium"
    return f"{prefix}/low"


def _bootstrap_clip_tags(metadata: dict[str, Any]) -> list[str]:
    tags: list[str] = []

    dedup_status = metadata.get("dedup_status")
    if dedup_status in {"kept", "removed", "unknown"}:
        tags.append(f"dedup/{dedup_status}")

    has_caption = bool(metadata.get("has_caption"))
    tags.append("caption/present" if has_caption else "caption/missing")

    if bool(metadata.get("preview_is_placeholder")):
        tags.append("preview/placeholder")
    else:
        tags.append("preview/real")

    aesthetic_bucket = _score_bucket(metadata.get("aesthetic_score"), prefix="aesthetic")
    if aesthetic_bucket:
        tags.append(aesthetic_bucket)

    motion_bucket = _score_bucket(metadata.get("motion_score"), prefix="motion")
    if motion_bucket:
        tags.append(motion_bucket)

    cosine = metadata.get("cosine_sim_score")
    if isinstance(cosine, (int, float)) and np.isfinite(float(cosine)):
        similarity = float(cosine)
        if similarity >= 0.95:
            tags.append("duplicate/high-confidence")
        elif similarity >= 0.9:
            tags.append("duplicate/possible")

    if dedup_status == "removed":
        tags.append("review/rejected")
    elif dedup_status == "kept":
        tags.append("review/candidate")
    else:
        tags.append("review/needs-review")

    if not has_caption:
        tags.append("review/needs-caption")

    if aesthetic_bucket == "aesthetic/low" or motion_bucket == "motion/low":
        tags.append("quality/low")

    return normalize_tags(tags)


def _seed_sample_tags(records: list[ClipRecord]) -> None:
    for record in records:
        record.metadata[SAMPLE_TAGS_METADATA_KEY] = _bootstrap_clip_tags(record.metadata)


def _extract_dimensions(metadata: dict[str, Any]) -> tuple[int | None, int | None]:
    dims = metadata.get("dimensions")
    if not isinstance(dims, (list, tuple)) or len(dims) < 2:
        return None, None

    try:
        width = int(dims[0])
        height = int(dims[1])
    except (TypeError, ValueError):
        return None, None

    if width <= 0 or height <= 0:
        return None, None

    return width, height


def _load_embeddings(
    split_output_path: Path,
    embedding_algorithm: str,
    *,
    clip_ids: set[str],
) -> tuple[list[str], np.ndarray]:
    algo = _normalize_embedding_algorithm(embedding_algorithm)
    parquet_dir = _embedding_parquet_dir(split_output_path, algo)
    pickle_dir = _embedding_pickle_dir(split_output_path, algo)

    vectors_by_id: dict[str, np.ndarray] = {}

    def _store_vector(clip_id: str, payload: Any) -> None:
        if clip_id in vectors_by_id:
            return
        if clip_id not in clip_ids:
            return

        vec: np.ndarray | None = None
        if isinstance(payload, np.ndarray):
            vec = payload.astype(np.float32)
        elif isinstance(payload, (list, tuple)):
            vec = np.asarray(payload, dtype=np.float32)
        elif isinstance(payload, dict):
            for key in ("embedding", "vector", "emb", "embd"):
                if key in payload:
                    vec = np.asarray(payload[key], dtype=np.float32)
                    break

        if vec is None or vec.ndim != 1 or vec.size == 0 or np.any(~np.isfinite(vec)):
            return
        vectors_by_id[clip_id] = vec

    if parquet_dir.exists():
        for parquet_path in sorted(parquet_dir.glob("*.parquet")):
            table = pq.read_table(parquet_path)
            cols = {name.lower(): name for name in table.column_names}

            id_col_name = next((cols[c] for c in ("id", "clip_uuid", "span_uuid", "uuid") if c in cols), None)
            vec_col_name = next(
                (cols[c] for c in ("embedding", "vector", "embeddings", "embd") if c in cols),
                None,
            )

            if id_col_name is None or vec_col_name is None:
                continue

            id_values = table.column(id_col_name).to_pylist()
            emb_values = table.column(vec_col_name).to_pylist()

            for clip_id_raw, emb in zip(id_values, emb_values):
                if clip_id_raw is None or emb is None:
                    continue
                _store_vector(str(clip_id_raw), emb)

    if (not vectors_by_id) and pickle_dir.exists():
        for pickle_path in sorted(pickle_dir.glob("*.pickle")):
            clip_id = pickle_path.stem
            if clip_id not in clip_ids:
                continue
            try:
                with pickle_path.open("rb") as f:
                    payload = pickle.load(f)
            except Exception:
                continue
            _store_vector(clip_id, payload)

    if not vectors_by_id:
        return [], np.empty((0, 0), dtype=np.float32)

    ids = list(vectors_by_id.keys())
    vectors = list(vectors_by_id.values())

    if not vectors:
        return [], np.empty((0, 0), dtype=np.float32)

    dim = vectors[0].shape[0]
    filtered_ids: list[str] = []
    filtered_vectors: list[np.ndarray] = []
    for clip_id, vec in zip(ids, vectors):
        if vec.shape[0] == dim:
            filtered_ids.append(clip_id)
            filtered_vectors.append(vec)

    if not filtered_vectors:
        return [], np.empty((0, 0), dtype=np.float32)

    return filtered_ids, np.vstack(filtered_vectors).astype(np.float32)


def _dedup_summary_metrics(dedup_output_path: Path, dedup_eps: float) -> dict[str, Any] | None:
    summary_path = _dedup_summary_path(dedup_output_path, dedup_eps)
    if not summary_path.exists():
        return None

    with summary_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None

    row = rows[0]
    total = int(row.get("total", 0))
    kept = int(row.get("kept", 0))
    removed = int(row.get("removed", 0))
    reduction_pct = (removed / total * 100.0) if total > 0 else 0.0

    return {
        "eps": float(row.get("eps", dedup_eps)),
        "kept": kept,
        "removed": removed,
        "total": total,
        "reduction_pct": reduction_pct,
    }


def _manual_small_layout_coords(num_points: int, *, poincare: bool) -> np.ndarray:
    if num_points <= 0:
        return np.empty((0, 2), dtype=np.float32)
    if num_points == 1:
        coords = np.array([[0.0, 0.0]], dtype=np.float32)
    elif num_points == 2:
        coords = np.array([[-0.35, 0.0], [0.35, 0.0]], dtype=np.float32)
    else:
        angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False, dtype=np.float32)
        radius = 0.6 if poincare else 1.0
        coords = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1).astype(np.float32)

    if poincare:
        norms = np.linalg.norm(coords, axis=1, keepdims=True)
        mask = norms >= 0.98
        if np.any(mask):
            scale = (0.98 / np.maximum(norms[mask], 1e-9)).reshape(-1, 1)
            coords[mask[:, 0]] *= scale
    return coords


def _create_small_layouts(
    dataset: hv.Dataset,
    *,
    space_key: str,
    ids: list[str],
    include_poincare: bool,
) -> None:
    euclidean_key = make_layout_key(space_key, method="manual", geometry="euclidean")

    dataset._storage.ensure_layout(
        layout_key=euclidean_key,
        space_key=space_key,
        method="manual",
        geometry="euclidean",
        params={"reason": "too_few_samples_for_umap"},
    )

    dataset._storage.add_layout_coords(euclidean_key, ids, _manual_small_layout_coords(len(ids), poincare=False))

    if include_poincare:
        poincare_key = make_layout_key(space_key, method="manual", geometry="poincare")
        dataset._storage.ensure_layout(
            layout_key=poincare_key,
            space_key=space_key,
            method="manual",
            geometry="poincare",
            params={"reason": "too_few_samples_for_umap"},
        )
        dataset._storage.add_layout_coords(
            poincare_key,
            ids,
            _manual_small_layout_coords(len(ids), poincare=True),
        )


def _purge_layouts_by_geometry(dataset: hv.Dataset, *, space_key: str, geometry: str) -> int:
    removed = 0
    for layout in dataset.list_layouts():
        if getattr(layout, "space_key", None) != space_key:
            continue
        if getattr(layout, "geometry", None) != geometry:
            continue
        layout_key = getattr(layout, "layout_key", None)
        if isinstance(layout_key, str) and dataset._storage.delete_layout(layout_key):
            removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Cosmos-Curate outputs into HyperView")
    parser.add_argument(
        "--profile",
        choices=["fixture", "real"],
        default=None,
        help="Use built-in defaults for fixture or real Cosmos-Curate outputs",
    )
    parser.add_argument("--split-output-path", default=None, help="Path to Cosmos-Curate split output directory")
    parser.add_argument("--dedup-output-path", default=None, help="Path to Cosmos-Curate dedup output directory")
    parser.add_argument("--dedup-eps", type=float, default=0.01, help="Epsilon used for semantic dedup")
    parser.add_argument("--caption-field", default="cosmos_r2_caption", help="Preferred caption field in windows")
    parser.add_argument(
        "--label-mode",
        choices=["source-video", "dedup-status", "scene-type"],
        default="scene-type",
        help="How labels are assigned in HyperView",
    )
    parser.add_argument("--dataset-name", default=None, help="HyperView dataset name")
    parser.add_argument(
        "--persist",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Persist dataset in LanceDB (--persist) or keep in-memory (--no-persist)",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Max clips to load (0 = all)")
    parser.add_argument(
        "--allow-placeholder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a generated placeholder image when preview webp is missing",
    )
    parser.add_argument("--port", type=int, default=6263, help="Port for HyperView")
    parser.add_argument(
        "--poincare",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compute and keep a Poincaré/hyperbolic layout in addition to Euclidean",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--reuse-server", action="store_true", help="Reuse compatible running HyperView server")
    args = parser.parse_args()

    if args.profile == "fixture":
        if not args.split_output_path:
            args.split_output_path = "./artifacts/nuscenes_fixture/split_output"
        if args.dataset_name is None:
            args.dataset_name = "nuscenes_fixture_live"
    elif args.profile == "real":
        if not args.split_output_path:
            args.split_output_path = "~/cosmos_curate_local_workspace/cookoff/split_output"
        if not args.dedup_output_path:
            args.dedup_output_path = "~/cosmos_curate_local_workspace/cookoff/dedup_output"
        if args.dataset_name is None:
            args.dataset_name = "cosmos_cookoff_submission"
    else:
        if not args.split_output_path:
            parser.error("--split-output-path is required unless --profile is set")
        if args.dataset_name is None:
            args.dataset_name = "cosmos_curate_submission"

    if args.persist is None:
        args.persist = False if args.profile == "fixture" else True

    split_output_path = _normalize_path(args.split_output_path)
    dedup_output_path = _normalize_path(args.dedup_output_path) if args.dedup_output_path else None

    summary_path = split_output_path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing split summary file: {summary_path}")
    split_summary = _read_json(summary_path)
    embedding_algorithm = _infer_embedding_algorithm(split_output_path, split_summary)

    print(f"Loading split output from: {split_output_path}")
    print(f"Embedding algorithm: {embedding_algorithm}")
    print(f"Poincaré layout enabled: {args.poincare}")

    dedup_keep_map: dict[str, bool] = {}
    dedup_score_map: dict[str, float] = {}
    dedup_metrics: dict[str, Any] | None = None
    if dedup_output_path is not None:
        dedup_keep_map, dedup_score_map = _load_dedup_maps(dedup_output_path, args.dedup_eps)
        dedup_metrics = _dedup_summary_metrics(dedup_output_path, args.dedup_eps)
        print(f"Loaded dedup flags for {len(dedup_keep_map)} clips")

    metadata_rows = _iter_clip_metadata_rows(split_output_path)
    records = _build_clip_records(
        split_output_path=split_output_path,
        metadata_rows=metadata_rows,
        dedup_keep_map=dedup_keep_map,
        dedup_score_map=dedup_score_map,
        caption_field=args.caption_field,
        label_mode=args.label_mode,
        max_samples=args.max_samples,
        allow_placeholder=args.allow_placeholder,
    )
    if not records:
        raise RuntimeError("No clip samples loaded from split output")

    _seed_sample_tags(records)

    dataset = hv.Dataset(args.dataset_name, persist=args.persist)
    samples: list[Sample] = []
    for record in records:
        width, height = _extract_dimensions(record.metadata)
        samples.append(
            Sample(
                id=record.clip_id,
                filepath=record.filepath,
                label=record.label,
                metadata=record.metadata,
                thumbnail_base64=record.thumbnail_base64,
                width=width,
                height=height,
            )
        )
    dataset._storage.add_samples_batch(samples)
    print(f"Added/updated {len(samples)} samples in dataset '{args.dataset_name}'")

    ids, vectors = _load_embeddings(
        split_output_path,
        embedding_algorithm,
        clip_ids={record.clip_id for record in records},
    )
    if len(ids) == 0:
        raise RuntimeError(
            "No embeddings found for loaded clips. Checked both parquet and pickle embedding directories."
        )

    expected_dim = _expected_embedding_dim(embedding_algorithm)
    if expected_dim is not None and int(vectors.shape[1]) != expected_dim:
        print(
            "WARNING: Loaded embedding dimension does not match expected model output: "
            f"algorithm={embedding_algorithm} expected_dim={expected_dim} loaded_dim={vectors.shape[1]}"
        )

    model_id = _embedding_model_id(embedding_algorithm)
    space_key = f"cosmos_curate__{embedding_algorithm.replace('/', '_')}"
    dataset._storage.ensure_space(
        model_id=model_id,
        dim=int(vectors.shape[1]),
        config={
            "provider": "cosmos-curate",
            "geometry": "euclidean",
            "algorithm": embedding_algorithm,
            "source": "cosmos-curate",
        },
        space_key=space_key,
    )
    dataset._storage.add_embeddings(space_key=space_key, ids=ids, vectors=vectors)
    print(f"Imported {len(ids)} embeddings (dim={vectors.shape[1]}) into space '{space_key}'")

    if not args.poincare:
        removed = _purge_layouts_by_geometry(dataset, space_key=space_key, geometry="poincare")
        if removed > 0:
            print(f"Removed {removed} persisted Poincaré layout(s) for space '{space_key}'")

    if len(ids) >= 3:
        print("Computing Euclidean layout...")
        dataset.compute_visualization(space_key=space_key, geometry="euclidean")
        if args.poincare:
            print("Computing Poincaré layout...")
            dataset.compute_visualization(space_key=space_key, geometry="poincare")
    else:
        if args.poincare:
            print("Too few samples for UMAP; creating manual Euclidean/Poincaré layouts...")
        else:
            print("Too few samples for UMAP; creating manual Euclidean layout...")
        _create_small_layouts(
            dataset,
            space_key=space_key,
            ids=ids,
            include_poincare=args.poincare,
        )

    if dedup_metrics is not None:
        print(
            "Dedup summary: "
            f"kept={dedup_metrics['kept']} removed={dedup_metrics['removed']} "
            f"total={dedup_metrics['total']} reduction={dedup_metrics['reduction_pct']:.2f}%"
        )

    print(f"Launching HyperView at http://127.0.0.1:{args.port}")
    hv.launch(
        dataset,
        port=args.port,
        open_browser=not args.no_browser,
        reuse_server=args.reuse_server,
    )


if __name__ == "__main__":
    main()
