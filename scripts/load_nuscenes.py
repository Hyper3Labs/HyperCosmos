"""Load nuScenes mini dataset into HyperView for embedding visualization.

This script:
1. Loads nuScenes mini (10 scenes, ~404 samples)
2. Extracts front-camera images and their object annotations (hierarchical labels)
3. Crops annotated objects from camera images
4. Loads them into HyperView as samples with hierarchical category labels
5. Computes CLIP embeddings + both Euclidean and Poincaré projections
6. Launches HyperView to visualize

Usage:
    uv run python scripts/load_nuscenes.py [--dataroot ~/nuscenes] [--max-crops 2000]
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Add src to path for local dev
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import hyperview as hv
from hyperview.core.sample import Sample


def get_2d_box(nusc, ann, sample_data):
    """Project a 3D annotation to 2D bounding box on the camera image.

    Returns (xmin, ymin, xmax, ymax) or None if not visible.
    """
    from nuscenes.utils.data_classes import Box
    from nuscenes.utils.geometry_utils import view_points
    from pyquaternion import Quaternion

    # Get the annotation box in global frame
    box = Box(
        ann["translation"],
        ann["size"],
        Quaternion(ann["rotation"]),
    )

    # Move box to ego vehicle frame
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    box.translate(-np.array(ego_pose["translation"]))
    box.rotate(Quaternion(ego_pose["rotation"]).inverse)

    # Move box to sensor frame
    cal_sensor = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    box.translate(-np.array(cal_sensor["translation"]))
    box.rotate(Quaternion(cal_sensor["rotation"]).inverse)

    # Check if box is in front of camera
    if box.center[2] <= 0:
        return None

    # Project corners to 2D
    camera_intrinsic = np.array(cal_sensor["camera_intrinsic"])
    corners_3d = box.corners()  # (3, 8)
    corners_2d = view_points(corners_3d, camera_intrinsic, normalize=True)[:2]  # (2, 8)

    # Get bounding rectangle
    xmin = max(0, int(np.min(corners_2d[0])))
    ymin = max(0, int(np.min(corners_2d[1])))
    xmax = min(1600, int(np.max(corners_2d[0])))
    ymax = min(900, int(np.max(corners_2d[1])))

    # Filter out tiny or off-screen boxes
    w = xmax - xmin
    h = ymax - ymin
    if w < 20 or h < 20 or xmin >= 1600 or ymin >= 900:
        return None

    return (xmin, ymin, xmax, ymax)


def load_nuscenes_crops(dataroot: str, max_crops: int = 2000, camera: str = "CAM_FRONT"):
    """Extract object crops from nuScenes mini with hierarchical labels.

    Returns list of (image_path, category_name, metadata) tuples.
    """
    from nuscenes.nuscenes import NuScenes

    print(f"Loading nuScenes mini from {dataroot}...")
    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=True)

    # Create output directory for crops
    crops_dir = Path(dataroot) / "crops"
    crops_dir.mkdir(exist_ok=True)

    crops = []
    total_anns = 0

    for sample in nusc.sample:
        # Get camera data
        cam_token = sample["data"].get(camera)
        if cam_token is None:
            continue
        cam_data = nusc.get("sample_data", cam_token)
        img_path = os.path.join(dataroot, cam_data["filename"])

        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path)

        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            category = ann["category_name"]  # e.g. "vehicle.car", "human.pedestrian.adult"

            # Project to 2D
            bbox = get_2d_box(nusc, ann, cam_data)
            if bbox is None:
                continue

            xmin, ymin, xmax, ymax = bbox
            crop = img.crop((xmin, ymin, xmax, ymax))

            # Skip very small crops
            if crop.size[0] < 24 or crop.size[1] < 24:
                continue

            # Save crop
            crop_id = hashlib.md5(f"{ann_token}_{camera}".encode()).hexdigest()[:12]
            crop_path = crops_dir / f"{crop_id}.jpg"
            if not crop_path.exists():
                crop.convert("RGB").save(crop_path, "JPEG", quality=90)

            # Parse hierarchy
            parts = category.split(".")
            top_level = parts[0] if len(parts) >= 1 else category
            mid_level = ".".join(parts[:2]) if len(parts) >= 2 else category

            visibility_token = ann.get("visibility_token", "")
            vis = nusc.get("visibility", visibility_token)["description"] if visibility_token else ""

            metadata = {
                "category": category,
                "top_level": top_level,
                "mid_level": mid_level,
                "visibility": vis,
                "num_lidar_pts": ann.get("num_lidar_pts", 0),
                "scene_token": sample["scene_token"],
                "sample_token": sample["token"],
                "camera": camera,
                "bbox": list(bbox),
            }

            crops.append((str(crop_path), category, metadata, crop_id))
            total_anns += 1

            if len(crops) >= max_crops:
                break

        if len(crops) >= max_crops:
            break

    print(f"Extracted {len(crops)} object crops from {total_anns} annotations")

    # Print category distribution
    from collections import Counter
    cat_counts = Counter(c[1] for c in crops)
    print("\nCategory distribution:")
    for cat, count in cat_counts.most_common():
        print(f"  {cat}: {count}")

    return crops, nusc


def load_nuscenes_scenes(dataroot: str, camera: str = "CAM_FRONT"):
    """Load full camera images (scene-level) with scene metadata.

    Good for a broader overview. Each sample is one camera keyframe.
    """
    from nuscenes.nuscenes import NuScenes

    print(f"Loading nuScenes mini scenes from {dataroot}...")
    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=True)

    images = []
    for sample in nusc.sample:
        cam_token = sample["data"].get(camera)
        if cam_token is None:
            continue
        cam_data = nusc.get("sample_data", cam_token)
        img_path = os.path.join(dataroot, cam_data["filename"])

        if not os.path.exists(img_path):
            continue

        # Get scene info
        scene = nusc.get("scene", sample["scene_token"])
        log = nusc.get("log", scene["log_token"])

        # Count annotations by top-level category
        ann_summary = {}
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            top = ann["category_name"].split(".")[0]
            ann_summary[top] = ann_summary.get(top, 0) + 1

        sample_id = hashlib.md5(f"{sample['token']}_{camera}".encode()).hexdigest()[:12]

        metadata = {
            "scene_name": scene["name"],
            "scene_description": scene["description"],
            "location": log["location"],
            "num_annotations": len(sample["anns"]),
            "annotation_summary": ann_summary,
            "timestamp": sample["timestamp"],
        }

        # Label by location + description for scene-level clustering
        label = log["location"]

        images.append((img_path, label, metadata, sample_id))

    print(f"Loaded {len(images)} scene images")
    return images, nusc


def main():
    parser = argparse.ArgumentParser(description="Load nuScenes into HyperView")
    parser.add_argument("--dataroot", default=os.path.expanduser("~/nuscenes"),
                        help="Path to nuScenes data")
    parser.add_argument("--max-crops", type=int, default=2000,
                        help="Max number of object crops to extract")
    parser.add_argument("--mode", choices=["crops", "scenes", "both"], default="crops",
                        help="What to load: 'crops' (object-level), 'scenes' (image-level), or 'both'")
    parser.add_argument("--model", default="openai/clip-vit-base-patch32",
                        help="Embedding model to use")
    parser.add_argument("--port", type=int, default=6263)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--dataset-name",
        default="nuscenes_mini",
        help="HyperView dataset name. Use a unique name for isolated runs.",
    )
    parser.add_argument(
        "--persist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Persist dataset in LanceDB (--persist, default) or keep in-memory only (--no-persist). "
            "Use --no-persist for a guaranteed fresh small run."
        ),
    )
    parser.add_argument(
        "--reuse-server",
        action="store_true",
        help="Attach to an existing HyperView server on --port if compatible.",
    )
    args = parser.parse_args()

    # Check dataroot exists
    if not os.path.isdir(os.path.join(args.dataroot, "v1.0-mini")):
        print(f"ERROR: nuScenes mini not found at {args.dataroot}")
        print("Download: wget https://www.nuscenes.org/data/v1.0-mini.tgz")
        print(f"Extract:  tar -xf v1.0-mini.tgz -C {args.dataroot}")
        sys.exit(1)

    dataset = hv.Dataset(args.dataset_name, persist=args.persist)

    if args.persist and len(dataset) > 0:
        print(
            f"NOTE: dataset '{args.dataset_name}' already has {len(dataset)} samples. "
            "Use --no-persist or a different --dataset-name for a fresh small run."
        )

    if args.mode in ("crops", "both"):
        crops, nusc = load_nuscenes_crops(args.dataroot, max_crops=args.max_crops)

        print(f"\nAdding {len(crops)} crops to HyperView...")
        samples = []
        for filepath, category, metadata, crop_id in crops:
            sample = Sample(
                id=f"crop_{crop_id}",
                filepath=filepath,
                label=category,  # Full hierarchical label like "vehicle.car"
                metadata=metadata,
            )
            samples.append(sample)

        dataset._storage.add_samples_batch(samples)
        print(f"Added {len(samples)} crop samples")

    if args.mode in ("scenes", "both"):
        images, nusc = load_nuscenes_scenes(args.dataroot)

        print(f"\nAdding {len(images)} scene images to HyperView...")
        samples = []
        for filepath, label, metadata, sample_id in images:
            sample = Sample(
                id=f"scene_{sample_id}",
                filepath=filepath,
                label=label,
                metadata=metadata,
            )
            samples.append(sample)

        dataset._storage.add_samples_batch(samples)
        print(f"Added {len(samples)} scene samples")

    # Compute embeddings
    print(f"\nComputing embeddings with {args.model}...")
    space_key = dataset.compute_embeddings(model=args.model, show_progress=True)
    print(f"Embeddings computed (space_key={space_key})")

    # Compute both visualizations
    print("\nComputing Euclidean projection...")
    dataset.compute_visualization(space_key=space_key, geometry="euclidean")

    print("Computing Poincaré projection...")
    dataset.compute_visualization(space_key=space_key, geometry="poincare")

    print("\nDone! Launching HyperView...")
    hv.launch(
        dataset,
        port=args.port,
        open_browser=not args.no_browser,
        reuse_server=args.reuse_server,
    )


if __name__ == "__main__":
    main()
