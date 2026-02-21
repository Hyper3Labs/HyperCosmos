"""FastAPI application for HyperView."""

import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import numpy as np

from hyperview.core.dataset import Dataset
from hyperview.core.selection import points_in_polygon

# Global dataset reference (set by launch())
_current_dataset: Dataset | None = None
_current_session_id: str | None = None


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
    offset: int = 0
    limit: int = 100
    include_thumbnails: bool = True


class SampleResponse(BaseModel):
    """Response model for a sample."""

    id: str
    filepath: str
    filename: str
    label: str | None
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

    reasoning: str | None = None
    answer: str | None = None

    think_start = caption_text.find("<think>")
    think_end = caption_text.find("</think>")
    if think_start != -1 and think_end != -1 and think_end > think_start:
        reasoning = caption_text[think_start + len("<think>") : think_end].strip() or None

    answer_start = caption_text.find("<answer>")
    answer_end = caption_text.find("</answer>")
    if answer_start != -1 and answer_end != -1 and answer_end > answer_start:
        answer = caption_text[answer_start + len("<answer>") : answer_end].strip() or None

    if answer is None:
        answer = caption_text.strip() or None

    return reasoning, answer


def _resolve_video_file(sample: Any) -> Path | None:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    candidate_paths: list[str] = []

    for key in ("video_path", "clip_location"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            candidate_paths.append(value.strip())

    if isinstance(sample.filepath, str) and sample.filepath.lower().endswith(".mp4"):
        candidate_paths.append(sample.filepath)

    for candidate in candidate_paths:
        path = Path(candidate).expanduser()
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


def _metadata_text(metadata: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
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

    return True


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
        layout_dicts = [l.to_api_dict() for l in layouts]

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
            layout_info = next((l for l in layouts if l.layout_key == layout_key), None)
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
        return {"layouts": [l.to_api_dict() for l in layouts]}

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

        if answer is None and raw_caption_str:
            parsed_reasoning, parsed_answer = _extract_caption_sections(raw_caption_str)
            reasoning = reasoning or parsed_reasoning
            answer = parsed_answer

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

        return {
            "total_samples": total,
            "with_video": with_video,
            "with_caption": with_caption,
            "dedup_counts": dedup_counts,
            "score_summary": {
                "aesthetic": _score_summary(aesthetic_values),
                "motion": _score_summary(motion_values),
            },
            "aesthetic_histogram": _histogram(aesthetic_values, bins=12, lower=0.0, upper=10.0),
            "motion_histogram": _histogram(motion_values, bins=12, lower=0.0, upper=10.0),
        }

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
