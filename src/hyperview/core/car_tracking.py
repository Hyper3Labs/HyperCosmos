"""Car tracking enrichment for nuScenes-style object crop datasets."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any

from hyperview.core.dataset import Dataset
from hyperview.core.sample import Sample

TRACK_METADATA_KEYS = (
    "car_track_id",
    "car_track_step",
    "car_track_length",
    "car_track_progress",
    "car_track_speed_px",
    "car_track_motion_px",
    "car_track_group",
    "car_track_signal",
    "car_track_bbox",
)


@dataclass(frozen=True)
class CarTrackingConfig:
    """Configuration for heuristic car tracking on crop samples."""

    label_prefix: str = "vehicle.car"
    max_center_distance_px: float = 180.0
    min_iou: float = 0.05
    max_frame_gap: int = 2
    min_track_length: int = 2


@dataclass(frozen=True)
class _Detection:
    sample: Sample
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]


@dataclass
class _TrackState:
    track_id: str
    last_bbox: tuple[float, float, float, float]
    last_center: tuple[float, float]
    last_frame_index: int


def _extract_bbox(metadata: dict[str, Any]) -> tuple[float, float, float, float] | None:
    value = metadata.get("bbox")
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None

    xmin = float(value[0])
    ymin = float(value[1])
    xmax = float(value[2])
    ymax = float(value[3])

    if xmax <= xmin or ymax <= ymin:
        return None

    return (xmin, ymin, xmax, ymax)


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, ymin, xmax, ymax = bbox
    return ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)


def _bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return inter_area / union_area


def _center_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    return hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def _is_car_sample(sample: Sample, config: CarTrackingConfig) -> bool:
    if isinstance(sample.label, str) and sample.label.startswith(config.label_prefix):
        return True

    category = sample.metadata.get("category") if isinstance(sample.metadata, dict) else None
    return isinstance(category, str) and category.startswith(config.label_prefix)


def _group_key(metadata: dict[str, Any]) -> tuple[str, str]:
    scene_token = metadata.get("scene_token")
    camera = metadata.get("camera")

    scene = str(scene_token).strip() if scene_token is not None else "unknown-scene"
    camera_name = str(camera).strip() if camera is not None else "unknown-camera"

    if not scene:
        scene = "unknown-scene"
    if not camera_name:
        camera_name = "unknown-camera"

    return scene, camera_name


def _frame_key(sample: Sample, metadata: dict[str, Any]) -> str:
    for key in ("sample_token", "frame_token", "timestamp", "frame_index"):
        value = metadata.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return sample.id


def _tracking_tags(length: int) -> list[str]:
    if length >= 12:
        bucket = "tracking/long"
    elif length >= 6:
        bucket = "tracking/medium"
    else:
        bucket = "tracking/short"
    return ["tracking/car", bucket]


def annotate_car_tracks(dataset: Dataset, *, config: CarTrackingConfig | None = None) -> dict[str, float | int]:
    """Annotate car samples in-place with heuristic track IDs and motion metadata."""

    cfg = config or CarTrackingConfig()
    samples = dataset.samples

    grouped_frames: dict[tuple[str, str], dict[str, list[_Detection]]] = {}

    total_car_samples = 0
    car_samples_with_bbox = 0

    for sample in samples:
        if not _is_car_sample(sample, cfg):
            continue
        total_car_samples += 1

        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        bbox = _extract_bbox(metadata)
        if bbox is None:
            continue
        car_samples_with_bbox += 1

        group = _group_key(metadata)
        frame = _frame_key(sample, metadata)

        frames = grouped_frames.setdefault(group, {})
        detections = frames.setdefault(frame, [])
        detections.append(_Detection(sample=sample, bbox=bbox, center=_bbox_center(bbox)))

    track_samples: dict[str, list[str]] = {}
    track_speeds: dict[str, list[float]] = {}
    track_bboxes: dict[str, list[tuple[float, float, float, float]]] = {}
    track_groups: dict[str, tuple[str, str]] = {}

    for group_index, (group, frame_map) in enumerate(sorted(grouped_frames.items()), start=1):
        scene_token, camera = group
        active_tracks: dict[str, _TrackState] = {}
        group_track_counter = 0

        for frame_index, detections in enumerate(frame_map.values()):
            stale_track_ids = [
                track_id
                for track_id, state in active_tracks.items()
                if frame_index - state.last_frame_index > cfg.max_frame_gap
            ]
            for track_id in stale_track_ids:
                del active_tracks[track_id]

            candidates: list[tuple[float, int, str, float]] = []
            for detection_index, detection in enumerate(detections):
                for track_id, state in active_tracks.items():
                    frame_gap = frame_index - state.last_frame_index
                    if frame_gap <= 0 or frame_gap > cfg.max_frame_gap:
                        continue

                    iou = _bbox_iou(detection.bbox, state.last_bbox)
                    distance = _center_distance(detection.center, state.last_center)
                    if iou < cfg.min_iou and distance > cfg.max_center_distance_px:
                        continue

                    score = (
                        (2.0 * iou)
                        + max(0.0, 1.0 - (distance / cfg.max_center_distance_px))
                        - (0.08 * (frame_gap - 1))
                    )
                    if score > 0.0:
                        candidates.append((score, detection_index, track_id, distance))

            assigned_detections: set[int] = set()
            assigned_tracks: set[str] = set()

            for _score, detection_index, track_id, distance in sorted(candidates, reverse=True):
                if detection_index in assigned_detections or track_id in assigned_tracks:
                    continue

                detection = detections[detection_index]
                assigned_detections.add(detection_index)
                assigned_tracks.add(track_id)

                track_samples[track_id].append(detection.sample.id)
                track_speeds[track_id].append(distance)
                track_bboxes[track_id].append(detection.bbox)
                active_tracks[track_id] = _TrackState(
                    track_id=track_id,
                    last_bbox=detection.bbox,
                    last_center=detection.center,
                    last_frame_index=frame_index,
                )

            for detection_index, detection in enumerate(detections):
                if detection_index in assigned_detections:
                    continue

                group_track_counter += 1
                scene_short = scene_token[:8]
                camera_short = camera.lower().replace("cam_", "")
                track_id = f"car-{group_index:02d}-{scene_short}-{camera_short}-{group_track_counter:04d}"

                track_samples[track_id] = [detection.sample.id]
                track_speeds[track_id] = [0.0]
                track_bboxes[track_id] = [detection.bbox]
                track_groups[track_id] = group
                active_tracks[track_id] = _TrackState(
                    track_id=track_id,
                    last_bbox=detection.bbox,
                    last_center=detection.center,
                    last_frame_index=frame_index,
                )

            for track_id in assigned_tracks:
                if track_id not in track_groups:
                    track_groups[track_id] = group

    tracked_samples: dict[str, dict[str, Any]] = {}
    track_lengths: list[int] = []

    for track_id, sample_ids in track_samples.items():
        track_length = len(sample_ids)
        if track_length < cfg.min_track_length:
            continue

        track_lengths.append(track_length)
        cumulative_motion = 0.0
        group = track_groups[track_id]
        group_value = f"{group[0]}:{group[1]}"

        for step_index, sample_id in enumerate(sample_ids, start=1):
            speed_px = float(track_speeds[track_id][step_index - 1])
            cumulative_motion += speed_px
            progress = 0.0
            if track_length > 1:
                progress = float(step_index - 1) / float(track_length - 1)

            tracked_samples[sample_id] = {
                "car_track_id": track_id,
                "car_track_step": step_index,
                "car_track_length": track_length,
                "car_track_progress": round(progress, 4),
                "car_track_speed_px": round(speed_px, 3),
                "car_track_motion_px": round(cumulative_motion, 3),
                "car_track_group": group_value,
                "car_track_bbox": [round(value, 3) for value in track_bboxes[track_id][step_index - 1]],
                "car_track_signal": (
                    f"car track {track_id} step {step_index}/{track_length} "
                    f"progress {progress:.2f} speed_px {speed_px:.1f}"
                ),
            }

    updated_samples: list[Sample] = []

    for sample in samples:
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        tracked = tracked_samples.get(sample.id)
        changed = False

        if tracked is None:
            for key in TRACK_METADATA_KEYS:
                if key in metadata:
                    metadata.pop(key, None)
                    changed = True
        else:
            for key, value in tracked.items():
                if metadata.get(key) != value:
                    metadata[key] = value
                    changed = True

        if _is_car_sample(sample, cfg):
            current_tags = sample.get_tags()
            next_tags = [tag for tag in current_tags if not tag.startswith("tracking/")]
            if tracked is not None:
                next_tags.extend(_tracking_tags(int(tracked["car_track_length"])))

            if next_tags != current_tags:
                sample.set_tags(next_tags)
                changed = True

        if changed:
            updated_samples.append(sample)

    if updated_samples:
        dataset._storage.update_samples_batch(updated_samples)

    track_count = len(track_lengths)
    average_track_length = 0.0
    max_track_length = 0
    if track_lengths:
        average_track_length = float(sum(track_lengths)) / float(track_count)
        max_track_length = max(track_lengths)

    return {
        "total_samples": len(samples),
        "car_samples": total_car_samples,
        "car_samples_with_bbox": car_samples_with_bbox,
        "tracked_samples": len(tracked_samples),
        "tracks": track_count,
        "updated_samples": len(updated_samples),
        "avg_track_length": round(average_track_length, 3),
        "max_track_length": max_track_length,
        "groups": len(grouped_frames),
    }
