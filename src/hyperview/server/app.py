"""FastAPI application for HyperView."""

import base64
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from hyperview.core.dataset import Dataset
from hyperview.core.sample import normalize_tags
from hyperview.core.selection import points_in_polygon

# Global dataset reference (set by launch())
_current_dataset: Dataset | None = None
_current_session_id: str | None = None

COSMOS_CURATE_CAPTION_CHOICES = [
    "cosmos_r1",
    "cosmos_r2",
    "gemini",
    "nemotron",
    "phi4",
    "qwen",
    "qwen3_vl_30b",
    "qwen3_vl_30b_fp8",
    "qwen3_vl_235b",
    "qwen3_vl_235b_fp8",
]
COSMOS_CURATE_EMBEDDING_CHOICES = [
    "cosmos-embed1-224p",
    "cosmos-embed1-336p",
    "cosmos-embed1-448p",
    "internvideo2",
]
COSMOS_CURATE_SPLITTING_CHOICES = ["fixed-stride", "transnetv2"]
COSMOS_CURATE_FILTER_CHOICES = ["disable", "enable", "score-only"]


def _dataset_from_env() -> Dataset | None:
    dataset_name = os.getenv("HYPERVIEW_DATASET", "").strip()
    if not dataset_name:
        return None
    return Dataset(dataset_name)


class SelectionRequest(BaseModel):
    """Request model for selection sync."""

    sample_ids: list[str]


class LassoSelectionRequest(BaseModel):
    """Request model for lasso selection queries."""

    layout_key: str  # e.g., "openai_clip-vit-base-patch32__umap"
    # Polygon vertices in data space, interleaved: [x0, y0, x1, y1, ...]
    polygon: list[float]
    offset: int = 0
    limit: int = 100
    include_thumbnails: bool = True


class CurationFilterRequest(BaseModel):
    """Request model for curation filtering."""

    min_aesthetic_score: float | None = None
    min_motion_score: float | None = None
    max_cosine_similarity: float | None = None
    caption_query: str | None = None
    dedup_status: str | None = None
    include_tags_any: list[str] | None = None
    include_tags_all: list[str] | None = None
    exclude_tags_any: list[str] | None = None
    offset: int = 0
    limit: int = 100
    include_thumbnails: bool = True


class SampleTagMutationRequest(BaseModel):
    """Request model for bulk sample tag mutations."""

    sample_ids: list[str]
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)


class CosmosCurateSubmitRequest(BaseModel):
    """Request model for submitting Cosmos-Curate split+dedup jobs."""

    raw_videos_dir: str = "/config/cookoff/raw_videos/"
    split_output_dir: str = "/config/cookoff/split_output/"
    dedup_output_dir: str = "/config/cookoff/dedup_output/"
    captioning_algorithm: Literal[
        "cosmos_r1",
        "cosmos_r2",
        "gemini",
        "nemotron",
        "phi4",
        "qwen",
        "qwen3_vl_30b",
        "qwen3_vl_30b_fp8",
        "qwen3_vl_235b",
        "qwen3_vl_235b_fp8",
    ] = "cosmos_r2"
    embedding_algorithm: Literal[
        "cosmos-embed1-224p",
        "cosmos-embed1-336p",
        "cosmos-embed1-448p",
        "internvideo2",
    ] = "cosmos-embed1-448p"
    splitting_algorithm: Literal["fixed-stride", "transnetv2"] = "transnetv2"
    split_limit: int = Field(default=0, ge=0)
    dedup_eps: float = Field(default=0.01, gt=0.0)
    dedup_clusters: int = Field(default=64, ge=1)
    transnetv2_threshold: float = Field(default=0.4, ge=0.0)
    transnetv2_min_length_s: float = Field(default=2.0, ge=0.0)
    transnetv2_max_length_s: float = Field(default=60.0, ge=0.0)
    motion_filter: Literal["disable", "enable", "score-only"] = "disable"
    qwen_filter: Literal["disable", "enable", "score-only"] = "disable"
    captioning_max_output_tokens: int = Field(default=512, ge=1)
    generate_previews: bool = True
    split_extra_args: str | None = None
    dedup_extra_args: str | None = None
    dry_run: bool = False


class CosmosCurateSubmitResponse(BaseModel):
    """Response model for Cosmos-Curate split+dedup submission."""

    submitted: bool
    dry_run: bool
    job_id: str | None
    command_preview: str
    output: str


class SampleResponse(BaseModel):
    """Response model for a sample."""

    id: str
    filepath: str
    filename: str
    label: str | None
    tags: list[str]
    thumbnail: str | None
    metadata: dict
    width: int | None = None
    height: int | None = None


class LayoutInfoResponse(BaseModel):
    """Response model for layout info."""

    layout_key: str
    space_key: str
    method: str
    geometry: str
    count: int
    params: dict[str, Any] | None


class SpaceInfoResponse(BaseModel):
    """Response model for embedding space info."""

    space_key: str
    model_id: str
    dim: int
    count: int
    provider: str
    geometry: str
    config: dict[str, Any] | None


class DatasetResponse(BaseModel):
    """Response model for dataset info."""

    name: str
    num_samples: int
    labels: list[str]
    spaces: list[SpaceInfoResponse]
    layouts: list[LayoutInfoResponse]


class EmbeddingsResponse(BaseModel):
    """Response model for embeddings data (for scatter plot)."""

    layout_key: str
    geometry: str
    ids: list[str]
    labels: list[str | None]
    coords: list[list[float]]


class SimilarSampleResponse(BaseModel):
    """Response model for a similar sample with distance."""

    id: str
    filepath: str
    filename: str
    label: str | None
    thumbnail: str | None
    distance: float
    metadata: dict


class SimilaritySearchResponse(BaseModel):
    """Response model for similarity search results."""

    query_id: str
    k: int
    results: list[SimilarSampleResponse]


def _extract_caption_sections(caption_text: str | None) -> tuple[str | None, str | None]:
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


def _contains_caption_section_tags(text: str | None) -> bool:
    return bool(text and re.search(r"</?\\s*(think|answer)\\s*>", text, flags=re.IGNORECASE))


def _strip_caption_section_tags(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"</?\\s*(think|answer)\\s*>", "", text, flags=re.IGNORECASE).strip()
    return cleaned or None


def _resolve_video_file(sample: Any) -> Path | None:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    candidate_paths: list[str] = []

    for key in ("video_path", "clip_location"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            candidate_paths.append(value.strip())

    if isinstance(sample.filepath, str) and sample.filepath.lower().endswith(".mp4"):
        candidate_paths.append(sample.filepath)

    preview_root: Path | None = None
    preview_path = metadata.get("preview_path")
    if isinstance(preview_path, str) and preview_path.strip():
        preview_candidate = Path(preview_path.strip()).expanduser()
        if preview_candidate.parent.name == "previews":
            preview_root = preview_candidate.parent.parent
        else:
            preview_root = preview_candidate.parent

    tried: set[str] = set()

    for candidate in candidate_paths:
        path = Path(candidate).expanduser()
        paths_to_try = [path]
        if not path.is_absolute() and preview_root is not None:
            paths_to_try.append(preview_root / path)

        for resolved_candidate in paths_to_try:
            key = str(resolved_candidate)
            if key in tried:
                continue
            tried.add(key)
            if resolved_candidate.exists() and resolved_candidate.is_file():
                return resolved_candidate.resolve()

    return None


def _resolve_preview_file(sample: Any) -> Path | None:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    preview_path = metadata.get("preview_path")
    if isinstance(preview_path, str) and preview_path.strip():
        path = Path(preview_path).expanduser()
        if path.exists() and path.is_file():
            return path.resolve()
    return None


def _metadata_number(metadata: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, (int, float)):
            numeric = float(value)
            if np.isfinite(numeric):
                return numeric
    return None


def _metadata_int(metadata: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float) and np.isfinite(value):
            return int(value)
    return None


def _metadata_text(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _metadata_bbox(metadata: dict[str, Any], *keys: str) -> list[float] | None:
    for key in keys:
        value = metadata.get(key)
        if not isinstance(value, (list, tuple)) or len(value) < 4:
            continue

        coords = [float(value[0]), float(value[1]), float(value[2]), float(value[3])]
        if not np.all(np.isfinite(np.asarray(coords, dtype=np.float32))):
            continue

        xmin, ymin, xmax, ymax = coords
        if xmax <= xmin or ymax <= ymin:
            continue
        return coords

    return None


def _sample_has_video(sample: Any) -> bool:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    if _metadata_text(metadata, "video_path", "clip_location"):
        return True
    return isinstance(sample.filepath, str) and sample.filepath.lower().endswith(".mp4")


def _sample_caption_text(metadata: dict[str, Any]) -> str | None:
    return _metadata_text(
        metadata,
        "caption_answer",
        "first_caption",
        "caption_raw",
        "caption",
    )


def _histogram(values: list[float], *, bins: int, lower: float, upper: float) -> list[dict[str, float | int]]:
    if not values:
        return []

    if upper <= lower:
        upper = lower + 1.0

    counts, edges = np.histogram(np.asarray(values, dtype=np.float32), bins=bins, range=(lower, upper))
    result: list[dict[str, float | int]] = []
    for idx, count in enumerate(counts.tolist()):
        result.append(
            {
                "start": float(edges[idx]),
                "end": float(edges[idx + 1]),
                "count": int(count),
            }
        )
    return result


def _score_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "avg": None}

    arr = np.asarray(values, dtype=np.float32)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "avg": float(np.mean(arr)),
    }


def _normalize_curation_tag_filters(request: CurationFilterRequest) -> None:
    include_any = normalize_tags(request.include_tags_any or [])
    include_all = normalize_tags(request.include_tags_all or [])
    exclude_any = normalize_tags(request.exclude_tags_any or [])

    request.include_tags_any = include_any or None
    request.include_tags_all = include_all or None
    request.exclude_tags_any = exclude_any or None


def _matches_curation_filter(sample: Any, request: CurationFilterRequest) -> bool:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}

    aesthetic = _metadata_number(metadata, "aesthetic_score")
    if request.min_aesthetic_score is not None:
        if aesthetic is None or aesthetic < request.min_aesthetic_score:
            return False

    motion = _metadata_number(metadata, "motion_score")
    if request.min_motion_score is not None:
        if motion is None or motion < request.min_motion_score:
            return False

    similarity = _metadata_number(metadata, "cosine_sim_score", "dedup_cosine_similarity")
    if request.max_cosine_similarity is not None:
        if similarity is None or similarity > request.max_cosine_similarity:
            return False

    if request.dedup_status:
        dedup_status = _metadata_text(metadata, "dedup_status") or "unknown"
        if dedup_status != request.dedup_status:
            return False

    if request.caption_query:
        caption_text = _sample_caption_text(metadata)
        if caption_text is None:
            return False
        if request.caption_query.lower() not in caption_text.lower():
            return False

    if request.include_tags_any or request.include_tags_all or request.exclude_tags_any:
        sample_tag_set = set(sample.get_tags())

        if request.include_tags_any and not sample_tag_set.intersection(request.include_tags_any):
            return False

        if request.include_tags_all and not set(request.include_tags_all).issubset(sample_tag_set):
            return False

        if request.exclude_tags_any and sample_tag_set.intersection(request.exclude_tags_any):
            return False

    return True


def _repo_root_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def _cosmos_curate_slurm_script_path() -> Path:
    return _repo_root_dir() / "scripts" / "run_cosmos_curate_slurm.sh"


def _normalize_extra_args(raw_args: str | None) -> str:
    if raw_args is None:
        return ""
    cleaned = " ".join(raw_args.strip().split())
    return cleaned


def _build_cosmos_curate_pipeline_command_preview(request: CosmosCurateSubmitRequest) -> str:
    split_cmd_parts: list[str] = [
        "python -m cosmos_curate.pipelines.video.run_pipeline split",
        f"--input-video-path {shlex.quote(request.raw_videos_dir)}",
        f"--output-clip-path {shlex.quote(request.split_output_dir)}",
        f"--captioning-algorithm {shlex.quote(request.captioning_algorithm)}",
        f"--embedding-algorithm {shlex.quote(request.embedding_algorithm)}",
        f"--splitting-algorithm {shlex.quote(request.splitting_algorithm)}",
        f"--transnetv2-threshold {request.transnetv2_threshold}",
        f"--transnetv2-min-length-s {request.transnetv2_min_length_s}",
        f"--transnetv2-max-length-s {request.transnetv2_max_length_s}",
        f"--motion-filter {shlex.quote(request.motion_filter)}",
        f"--qwen-filter {shlex.quote(request.qwen_filter)}",
        f"--captioning-max-output-tokens {request.captioning_max_output_tokens}",
    ]

    if request.generate_previews:
        split_cmd_parts.append("--generate-previews")
    if request.split_limit > 0:
        split_cmd_parts.append(f"--limit {request.split_limit}")

    split_extra_args = _normalize_extra_args(request.split_extra_args)
    if split_extra_args:
        split_cmd_parts.append(split_extra_args)

    dedup_cmd_parts: list[str] = [
        "python -m cosmos_curate.pipelines.video.run_pipeline dedup",
        f"--input-embeddings-path {shlex.quote(request.split_output_dir)}",
        f"--output-path {shlex.quote(request.dedup_output_dir)}",
        f"--n-clusters {request.dedup_clusters}",
        f"--eps-to-extract {request.dedup_eps}",
    ]

    dedup_extra_args = _normalize_extra_args(request.dedup_extra_args)
    if dedup_extra_args:
        dedup_cmd_parts.append(dedup_extra_args)

    return f"{' '.join(split_cmd_parts)} && {' '.join(dedup_cmd_parts)}"


def _build_cosmos_curate_env(request: CosmosCurateSubmitRequest) -> dict[str, str]:
    return {
        "RAW_VIDEOS_DIR": request.raw_videos_dir,
        "SPLIT_OUTPUT_DIR": request.split_output_dir,
        "DEDUP_OUTPUT_DIR": request.dedup_output_dir,
        "CAPTIONING_ALGORITHM": request.captioning_algorithm,
        "EMBEDDING_ALGORITHM": request.embedding_algorithm,
        "SPLITTING_ALGORITHM": request.splitting_algorithm,
        "SPLIT_LIMIT": str(request.split_limit),
        "DEDUP_EPS": str(request.dedup_eps),
        "DEDUP_CLUSTERS": str(request.dedup_clusters),
        "TRANSNETV2_THRESHOLD": str(request.transnetv2_threshold),
        "TRANSNETV2_MIN_LENGTH_S": str(request.transnetv2_min_length_s),
        "TRANSNETV2_MAX_LENGTH_S": str(request.transnetv2_max_length_s),
        "MOTION_FILTER": request.motion_filter,
        "QWEN_FILTER": request.qwen_filter,
        "CAPTIONING_MAX_OUTPUT_TOKENS": str(request.captioning_max_output_tokens),
        "GENERATE_PREVIEWS": "1" if request.generate_previews else "0",
        "SPLIT_EXTRA_ARGS": _normalize_extra_args(request.split_extra_args),
        "DEDUP_EXTRA_ARGS": _normalize_extra_args(request.dedup_extra_args),
    }


def create_app(dataset: Dataset | None = None, session_id: str | None = None) -> FastAPI:
    """Create the FastAPI application.

    Args:
        dataset: Optional dataset to serve. If None, uses global dataset.

    Returns:
        FastAPI application instance.
    """
    global _current_dataset, _current_session_id
    if dataset is not None:
        _current_dataset = dataset
    elif _current_dataset is None:
        env_dataset = _dataset_from_env()
        if env_dataset is not None:
            _current_dataset = env_dataset
    if session_id is not None:
        _current_session_id = session_id

    app = FastAPI(
        title="HyperView",
        description="Dataset visualization with hyperbolic embeddings",
        version="0.1.0",
    )

    def get_dataset() -> Dataset:
        """Dependency that returns the current dataset or raises 404."""
        if _current_dataset is None:
            raise HTTPException(status_code=404, detail="No dataset loaded")
        return _current_dataset

    # CORS middleware for development
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/__hyperview__/health")
    async def hyperview_health():
        return {
            "name": "hyperview",
            "version": app.version,
            "session_id": _current_session_id,
            "dataset": _current_dataset.name if _current_dataset is not None else None,
            "pid": os.getpid(),
        }

    @app.get("/api/dataset", response_model=DatasetResponse)
    async def get_dataset_info(ds: Dataset = Depends(get_dataset)):
        """Get dataset metadata."""
        spaces = ds.list_spaces()
        space_dicts = [s.to_api_dict() for s in spaces]

        layouts = ds.list_layouts()
        layout_dicts = [layout.to_api_dict() for layout in layouts]

        return DatasetResponse(
            name=ds.name,
            num_samples=len(ds),
            labels=ds.labels,
            spaces=space_dicts,
            layouts=layout_dicts,
        )

    @app.get("/api/samples")
    async def get_samples(
        ds: Dataset = Depends(get_dataset),
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=1000),
        label: str | None = None,
    ):
        """Get paginated samples with thumbnails."""
        samples, total = ds.get_samples_paginated(
            offset=offset, limit=limit, label=label
        )

        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "samples": [s.to_api_dict(include_thumbnail=True) for s in samples],
        }

    @app.get("/api/samples/{sample_id}", response_model=SampleResponse)
    async def get_sample(sample_id: str, ds: Dataset = Depends(get_dataset)):
        """Get a single sample by ID."""
        try:
            sample = ds[sample_id]
            return SampleResponse(**sample.to_api_dict())
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

    @app.post("/api/samples/batch")
    async def get_samples_batch(request: SelectionRequest, ds: Dataset = Depends(get_dataset)):
        """Get multiple samples by their IDs."""
        samples = ds.get_samples_by_ids(request.sample_ids)
        return {"samples": [s.to_api_dict(include_thumbnail=True) for s in samples]}

    @app.get("/api/embeddings", response_model=EmbeddingsResponse)
    async def get_embeddings(ds: Dataset = Depends(get_dataset), layout_key: str | None = None):
        """Get embedding coordinates for visualization."""
        layouts = ds.list_layouts()
        if not layouts:
            raise HTTPException(
                status_code=400, detail="No layouts computed. Call compute_visualization() first."
            )

        # Find the requested layout
        layout_info = None
        if layout_key is None:
            layout_info = layouts[0]
            layout_key = layout_info.layout_key
        else:
            layout_info = next((layout for layout in layouts if layout.layout_key == layout_key), None)
            if layout_info is None:
                raise HTTPException(status_code=404, detail=f"Layout not found: {layout_key}")

        ids, labels, coords = ds.get_visualization_data(layout_key)

        if not ids:
            raise HTTPException(status_code=400, detail=f"No data in layout '{layout_key}'.")

        return EmbeddingsResponse(
            layout_key=layout_key,
            geometry=layout_info.geometry,
            ids=ids,
            labels=labels,
            coords=coords.tolist(),
        )

    @app.get("/api/spaces")
    async def get_spaces(ds: Dataset = Depends(get_dataset)):
        """Get all embedding spaces."""
        spaces = ds.list_spaces()
        return {"spaces": [s.to_api_dict() for s in spaces]}

    @app.get("/api/layouts")
    async def get_layouts(ds: Dataset = Depends(get_dataset)):
        """Get all available layouts."""
        layouts = ds.list_layouts()
        return {"layouts": [layout.to_api_dict() for layout in layouts]}

    @app.post("/api/selection")
    async def sync_selection(request: SelectionRequest):
        """Sync selection state (for future use)."""
        return {"status": "ok", "selected": request.sample_ids}

    @app.post("/api/selection/lasso")
    async def lasso_selection(request: LassoSelectionRequest, ds: Dataset = Depends(get_dataset)):
        """Compute a lasso selection over the current embeddings.

        Returns a total selected count and a paginated page of selected samples.

        Notes:
        - Selection is performed in *data space* (the same coordinates returned
          by /api/embeddings).
        - For now we use an in-memory scan with a tight AABB prefilter.
        """
        if request.offset < 0:
            raise HTTPException(status_code=400, detail="offset must be >= 0")
        if request.limit < 1 or request.limit > 2000:
            raise HTTPException(status_code=400, detail="limit must be between 1 and 2000")

        if len(request.polygon) < 6 or len(request.polygon) % 2 != 0:
            raise HTTPException(
                status_code=400,
                detail="polygon must be an even-length list with at least 3 vertices",
            )

        poly = np.asarray(request.polygon, dtype=np.float32).reshape((-1, 2))
        if not np.all(np.isfinite(poly)):
            raise HTTPException(status_code=400, detail="polygon must contain only finite numbers")

        # Tight AABB prefilter.
        x_min = float(np.min(poly[:, 0]))
        x_max = float(np.max(poly[:, 0]))
        y_min = float(np.min(poly[:, 1]))
        y_max = float(np.max(poly[:, 1]))

        candidate_ids, candidate_coords = ds.get_lasso_candidates_aabb(
            layout_key=request.layout_key,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )

        if candidate_coords.size == 0:
            return {"total": 0, "offset": request.offset, "limit": request.limit, "sample_ids": [], "samples": []}

        inside_mask = points_in_polygon(candidate_coords, poly)
        if not np.any(inside_mask):
            return {"total": 0, "offset": request.offset, "limit": request.limit, "sample_ids": [], "samples": []}

        selected_ids = [candidate_ids[i] for i in np.flatnonzero(inside_mask)]
        total = len(selected_ids)

        start = int(request.offset)
        end = int(request.offset + request.limit)
        sample_ids = selected_ids[start:end]

        samples = ds.get_samples_by_ids(sample_ids)
        sample_dicts = [s.to_api_dict(include_thumbnail=request.include_thumbnails) for s in samples]

        return {
            "total": total,
            "offset": request.offset,
            "limit": request.limit,
            "sample_ids": sample_ids,
            "samples": sample_dicts,
        }

    @app.get("/api/search/similar/{sample_id}", response_model=SimilaritySearchResponse)
    async def search_similar(
        sample_id: str,
        ds: Dataset = Depends(get_dataset),
        k: int = Query(10, ge=1, le=100),
        space_key: str | None = None,
    ):
        """Return k nearest neighbors for a given sample."""
        try:
            similar = ds.find_similar(
                sample_id, k=k, space_key=space_key
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

        results = []
        for sample, distance in similar:
            try:
                thumbnail = sample.get_thumbnail_base64()
            except Exception:
                thumbnail = None

            results.append(
                SimilarSampleResponse(
                    id=sample.id,
                    filepath=sample.filepath,
                    filename=sample.filename,
                    label=sample.label,
                    thumbnail=thumbnail,
                    distance=distance,
                    metadata=sample.metadata,
                )
            )

        return SimilaritySearchResponse(
            query_id=sample_id,
            k=k,
            results=results,
        )

    @app.get("/api/thumbnail/{sample_id}")
    async def get_thumbnail(sample_id: str, ds: Dataset = Depends(get_dataset)):
        """Get thumbnail image for a sample."""
        try:
            sample = ds[sample_id]
            thumbnail_b64 = sample.get_thumbnail_base64()
            return JSONResponse({"thumbnail": thumbnail_b64})
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

    @app.get("/api/video/{sample_id}")
    async def get_video(sample_id: str, ds: Dataset = Depends(get_dataset)):
        """Stream an MP4 clip for a sample."""
        try:
            sample = ds[sample_id]
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

        video_path = _resolve_video_file(sample)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No video file found for sample: {sample_id}")

        return FileResponse(str(video_path), media_type="video/mp4", filename=video_path.name)

    @app.get("/api/preview/{sample_id}")
    async def get_preview(sample_id: str, ds: Dataset = Depends(get_dataset)):
        """Serve a preview image for a sample."""
        try:
            sample = ds[sample_id]
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

        preview_path = _resolve_preview_file(sample)
        if preview_path is not None:
            media_type = {
                ".webp": "image/webp",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
            }.get(preview_path.suffix.lower(), "application/octet-stream")
            return FileResponse(str(preview_path), media_type=media_type, filename=preview_path.name)

        try:
            thumbnail_b64 = sample.get_thumbnail_base64()
            return Response(content=base64.b64decode(thumbnail_b64), media_type="image/jpeg")
        except Exception:
            raise HTTPException(status_code=404, detail=f"No preview available for sample: {sample_id}")

    @app.get("/api/tracks/{track_id}")
    async def get_track_sequence(track_id: str, ds: Dataset = Depends(get_dataset)):
        """Get all samples for a specific car track, ordered by step."""
        track_samples = []
        for sample in ds.samples:
            metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
            if _metadata_text(metadata, "car_track_id") == track_id:
                track_samples.append(sample)

        if not track_samples:
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")

        # Sort by step
        track_samples.sort(key=lambda s: _metadata_int(s.metadata if isinstance(s.metadata, dict) else {}, "car_track_step") or 0)

        return {
            "track_id": track_id,
            "length": len(track_samples),
            "samples": [s.to_api_dict(include_thumbnail=True) for s in track_samples]
        }

    @app.get("/api/annotations/{sample_id}")
    async def get_annotations(sample_id: str, ds: Dataset = Depends(get_dataset)):
        """Return caption/reasoning and curation scores for a sample."""
        try:
            sample = ds[sample_id]
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")

        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}

        raw_caption = metadata.get("caption_raw") or metadata.get("first_caption")
        raw_caption_str = raw_caption if isinstance(raw_caption, str) else None

        reasoning = metadata.get("caption_reasoning") if isinstance(metadata.get("caption_reasoning"), str) else None
        answer = metadata.get("caption_answer") if isinstance(metadata.get("caption_answer"), str) else None

        if raw_caption_str:
            parsed_reasoning, parsed_answer = _extract_caption_sections(raw_caption_str)
            reasoning = reasoning or parsed_reasoning

            # Legacy persisted datasets may already have caption_answer with raw tags.
            if answer is None or _contains_caption_section_tags(answer):
                answer = parsed_answer or _strip_caption_section_tags(answer)

        if reasoning and _contains_caption_section_tags(reasoning):
            reasoning = _strip_caption_section_tags(reasoning)

        if answer and _contains_caption_section_tags(answer):
            answer = _strip_caption_section_tags(answer)

        car_track_id = _metadata_text(metadata, "car_track_id")
        car_track_step = _metadata_int(metadata, "car_track_step")
        car_track_length = _metadata_int(metadata, "car_track_length")
        car_track_progress = _metadata_number(metadata, "car_track_progress")
        car_track_speed_px = _metadata_number(metadata, "car_track_speed_px")
        car_track_motion_px = _metadata_number(metadata, "car_track_motion_px")
        car_track_group = _metadata_text(metadata, "car_track_group")
        car_track_signal = _metadata_text(metadata, "car_track_signal")
        car_track_bbox = _metadata_bbox(metadata, "car_track_bbox", "bbox")

        return {
            "id": sample.id,
            "caption": answer,
            "reasoning": reasoning,
            "raw_caption": raw_caption_str,
            "aesthetic_score": metadata.get("aesthetic_score"),
            "motion_score": metadata.get("motion_score"),
            "dedup_status": metadata.get("dedup_status"),
            "dedup_keep": metadata.get("dedup_keep"),
            "cosine_sim_score": metadata.get("cosine_sim_score") or metadata.get("dedup_cosine_similarity"),
            "source_video": metadata.get("source_video"),
            "video_path": metadata.get("video_path") or metadata.get("clip_location"),
            "span": metadata.get("span") or metadata.get("duration_span"),
            "car_track_id": car_track_id,
            "car_track_step": car_track_step,
            "car_track_length": car_track_length,
            "car_track_progress": car_track_progress,
            "car_track_speed_px": car_track_speed_px,
            "car_track_motion_px": car_track_motion_px,
            "car_track_group": car_track_group,
            "car_track_signal": car_track_signal,
            "car_track_bbox": car_track_bbox,
        }

    @app.get("/api/curation/stats")
    async def get_curation_stats(ds: Dataset = Depends(get_dataset)):
        """Return dataset-level curation statistics for dashboarding."""
        samples = ds.samples

        total = len(samples)
        with_video = 0
        with_caption = 0
        dedup_counts: dict[str, int] = {"kept": 0, "removed": 0, "unknown": 0}
        aesthetic_values: list[float] = []
        motion_values: list[float] = []
        tagged_samples = 0
        tag_counts: dict[str, int] = {}
        tracked_car_samples = 0
        tracked_car_ids: set[str] = set()

        for sample in samples:
            metadata = sample.metadata if isinstance(sample.metadata, dict) else {}

            if _sample_has_video(sample):
                with_video += 1

            if _sample_caption_text(metadata):
                with_caption += 1

            dedup_status = _metadata_text(metadata, "dedup_status") or "unknown"
            dedup_counts[dedup_status] = dedup_counts.get(dedup_status, 0) + 1

            aesthetic = _metadata_number(metadata, "aesthetic_score")
            if aesthetic is not None:
                aesthetic_values.append(aesthetic)

            motion = _metadata_number(metadata, "motion_score")
            if motion is not None:
                motion_values.append(motion)

            sample_tags = sample.get_tags()
            if sample_tags:
                tagged_samples += 1
            for tag in sample_tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

            car_track_id = _metadata_text(metadata, "car_track_id")
            if car_track_id:
                tracked_car_samples += 1
                tracked_car_ids.add(car_track_id)

        sorted_tag_counts = dict(sorted(tag_counts.items(), key=lambda item: (-item[1], item[0])))

        return {
            "total_samples": total,
            "with_video": with_video,
            "with_caption": with_caption,
            "tagged_samples": tagged_samples,
            "tag_counts": sorted_tag_counts,
            "dedup_counts": dedup_counts,
            "tracked_car_samples": tracked_car_samples,
            "car_tracks": len(tracked_car_ids),
            "score_summary": {
                "aesthetic": _score_summary(aesthetic_values),
                "motion": _score_summary(motion_values),
            },
            "aesthetic_histogram": _histogram(aesthetic_values, bins=12, lower=0.0, upper=10.0),
            "motion_histogram": _histogram(motion_values, bins=12, lower=0.0, upper=10.0),
        }

    @app.post("/api/tags/samples")
    async def post_sample_tags(request: SampleTagMutationRequest, ds: Dataset = Depends(get_dataset)):
        """Apply bulk tag mutations to sample IDs."""
        sample_ids: list[str] = []
        seen: set[str] = set()
        for sample_id in request.sample_ids:
            value = sample_id.strip()
            if not value or value in seen:
                continue
            sample_ids.append(value)
            seen.add(value)

        if not sample_ids:
            raise HTTPException(status_code=400, detail="sample_ids must contain at least one ID")

        add_tags = normalize_tags(request.add_tags)
        remove_tags = normalize_tags(request.remove_tags)

        if not add_tags and not remove_tags:
            raise HTTPException(status_code=400, detail="Provide add_tags and/or remove_tags")

        tags_by_sample, missing_ids, changed_count = ds.update_sample_tags(
            sample_ids,
            add_tags=add_tags,
            remove_tags=remove_tags,
        )

        tagged_samples = 0
        for sample in ds.samples:
            if sample.get_tags():
                tagged_samples += 1

        return {
            "requested_count": len(sample_ids),
            "changed_count": changed_count,
            "updated_count": len(tags_by_sample),
            "missing_sample_ids": missing_ids,
            "sample_tags": tags_by_sample,
            "tag_counts": ds.count_sample_tags(),
            "tagged_samples": tagged_samples,
        }

    @app.get("/api/cosmos-curate/options")
    async def get_cosmos_curate_options():
        """Return Cosmos-Curate parameter metadata used by the UI panel."""
        return {
            "script_available": _cosmos_curate_slurm_script_path().exists(),
            "defaults": {
                "raw_videos_dir": "/config/cookoff/raw_videos/",
                "split_output_dir": "/config/cookoff/split_output/",
                "dedup_output_dir": "/config/cookoff/dedup_output/",
                "captioning_algorithm": "cosmos_r2",
                "embedding_algorithm": "cosmos-embed1-448p",
                "splitting_algorithm": "transnetv2",
                "split_limit": 0,
                "dedup_eps": 0.01,
                "dedup_clusters": 64,
                "transnetv2_threshold": 0.4,
                "transnetv2_min_length_s": 2.0,
                "transnetv2_max_length_s": 60.0,
                "motion_filter": "disable",
                "qwen_filter": "disable",
                "captioning_max_output_tokens": 512,
                "generate_previews": True,
                "split_extra_args": "",
                "dedup_extra_args": "",
            },
            "choices": {
                "captioning_algorithm": COSMOS_CURATE_CAPTION_CHOICES,
                "embedding_algorithm": COSMOS_CURATE_EMBEDDING_CHOICES,
                "splitting_algorithm": COSMOS_CURATE_SPLITTING_CHOICES,
                "motion_filter": COSMOS_CURATE_FILTER_CHOICES,
                "qwen_filter": COSMOS_CURATE_FILTER_CHOICES,
            },
            "recommended_for_nuscenes": {
                "captioning_algorithm": "cosmos_r2",
                "embedding_algorithm": "cosmos-embed1-448p",
                "splitting_algorithm": "transnetv2",
                "dedup_eps": 0.01,
                "dedup_clusters": 64,
            },
        }

    @app.post("/api/cosmos-curate/submit", response_model=CosmosCurateSubmitResponse)
    async def post_cosmos_curate_submit(request: CosmosCurateSubmitRequest):
        """Submit Cosmos-Curate split+dedup through the local SLURM helper script."""
        script_path = _cosmos_curate_slurm_script_path()
        if not script_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Cosmos-Curate SLURM helper script not found: {script_path}",
            )

        command_preview = _build_cosmos_curate_pipeline_command_preview(request)
        if request.dry_run:
            return CosmosCurateSubmitResponse(
                submitted=False,
                dry_run=True,
                job_id=None,
                command_preview=command_preview,
                output="Dry run only. No SLURM job submitted.",
            )

        env = os.environ.copy()
        env.update(_build_cosmos_curate_env(request))

        try:
            completed = subprocess.run(
                ["bash", str(script_path)],
                cwd=str(_repo_root_dir()),
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out_output = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
            raise HTTPException(
                status_code=504,
                detail={
                    "message": "Cosmos-Curate SLURM submission timed out",
                    "command_preview": command_preview,
                    "output": timed_out_output[-12000:],
                },
            )

        output = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
        output_tail = output[-12000:]
        job_match = re.search(r"Submitted SLURM job:\s*(\d+)", output)
        job_id = job_match.group(1) if job_match else None

        if completed.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Cosmos-Curate SLURM submission failed",
                    "exit_code": completed.returncode,
                    "command_preview": command_preview,
                    "output": output_tail,
                },
            )

        return CosmosCurateSubmitResponse(
            submitted=True,
            dry_run=False,
            job_id=job_id,
            command_preview=command_preview,
            output=output_tail,
        )

    @app.post("/api/curation/filter")
    async def post_curation_filter(request: CurationFilterRequest, ds: Dataset = Depends(get_dataset)):
        """Filter samples by curation metadata and return paginated results."""
        if request.offset < 0:
            raise HTTPException(status_code=400, detail="offset must be >= 0")
        if request.limit < 1 or request.limit > 2000:
            raise HTTPException(status_code=400, detail="limit must be between 1 and 2000")

        if request.dedup_status and request.dedup_status not in {"kept", "removed", "unknown"}:
            raise HTTPException(
                status_code=400,
                detail="dedup_status must be one of: kept, removed, unknown",
            )

        _normalize_curation_tag_filters(request)

        filtered_ids: list[str] = []
        for sample in ds.samples:
            if _matches_curation_filter(sample, request):
                filtered_ids.append(sample.id)

        total = len(filtered_ids)
        start = int(request.offset)
        end = int(request.offset + request.limit)
        page_ids = filtered_ids[start:end]
        page_samples = ds.get_samples_by_ids(page_ids)

        return {
            "total": total,
            "offset": request.offset,
            "limit": request.limit,
            "sample_ids": page_ids,
            "samples": [s.to_api_dict(include_thumbnail=request.include_thumbnails) for s in page_samples],
        }

    # Serve static frontend files
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
    else:
        # Fallback: serve a simple HTML page
        @app.get("/")
        async def root():
            return {"message": "HyperView API", "docs": "/docs"}

    return app


def set_dataset(dataset: Dataset) -> None:
    """Set the global dataset for the server."""
    global _current_dataset
    _current_dataset = dataset
