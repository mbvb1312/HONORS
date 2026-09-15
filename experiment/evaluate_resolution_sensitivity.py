"""Controlled post-detection resolution sensitivity without new annotation."""

from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import os
from pathlib import Path

import cv2
import numpy as np

from evaluate_all import load_ground_truth, run_one


ROOT = Path(__file__).resolve().parent
FRAME_ROOT = Path(
    os.environ.get(
        "STRIDE_DETRAC_ROOT",
        ROOT.parent / "data" / "UA-DETRAC" / "DETRAC-Images",
    )
)
GT_ROOT = ROOT / "ground_truth"
CACHE_ROOT = ROOT / "detection_cache"
OUTPUT_ROOT = ROOT / "results" / "resolution_sensitivity"
TEMP_ROOT = ROOT / "resolution_temp"


def native_cache_path(scene: str) -> Path:
    matches = sorted(CACHE_ROOT.glob(f"{scene}_960x540_*_yolov8n.json.gz"))
    if not matches:
        raise FileNotFoundError(f"No native cache for {scene}")
    return matches[0]


def load_cache(scene: str) -> dict:
    with gzip.open(native_cache_path(scene), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def density(scene: str) -> float:
    cache = load_cache(scene)
    detections = cache.get("detections", [])
    return (
        float(np.mean([len(frame) for frame in detections]))
        if detections
        else 0.0
    )


def select_density_quantiles(count: int) -> list[str]:
    scenes = sorted(path.stem for path in GT_ROOT.glob("*.json"))
    ranked = sorted(scenes, key=lambda scene: (density(scene), scene))
    indices = np.rint(np.linspace(0, len(ranked) - 1, count)).astype(int)
    return [ranked[index] for index in sorted(set(indices.tolist()))]


def scaled_cache_path(
    scene_key: str,
    width: int,
    height: int,
    total_frames: int,
    frame_skip: int,
) -> Path:
    return CACHE_ROOT / (
        f"{scene_key}_{width}x{height}_{total_frames}f_"
        f"skip{frame_skip}_yolov8n.json.gz"
    )


def create_scaled_cache(scene: str, scene_key: str, scale: float) -> dict:
    native = load_cache(scene)
    width = max(2, 2 * int(round(native["width"] * scale / 2)))
    height = max(2, 2 * int(round(native["height"] * scale / 2)))
    scale_x = width / native["width"]
    scale_y = height / native["height"]
    output = scaled_cache_path(
        scene_key,
        width,
        height,
        native["total_frames"],
        native["frame_skip"],
    )
    scaled = copy.deepcopy(native)
    scaled["width"] = width
    scaled["height"] = height
    scaled["detector"] = (
        f"{native.get('detector', 'yolov8n')}; "
        f"coordinates_scaled_from_native_by_{scale:.2f}"
    )
    scaled["cache_builder"] = {
        "source": "native detections scaled for geometry-only sensitivity",
        "requested_scale": scale,
        "coordinate_scale_x": scale_x,
        "coordinate_scale_y": scale_y,
    }
    for frame in scaled.get("detections", []):
        for box in frame:
            box[0] *= scale_x
            box[1] *= scale_y
            box[2] *= scale_x
            box[3] *= scale_y
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8") as handle:
        json.dump(scaled, handle, separators=(",", ":"))
    return scaled


def create_repeated_video(
    scene: str,
    scene_key: str,
    width: int,
    height: int,
    total_frames: int,
) -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    output = TEMP_ROOT / f"{scene_key}.mp4"
    if output.is_file():
        capture = cv2.VideoCapture(str(output))
        valid = (
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == total_frames
            and int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
            and int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
        )
        capture.release()
        if valid:
            return output

    frame_paths = sorted((FRAME_ROOT / scene).glob("*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No image frames for {scene}")
    frame = cv2.imread(str(frame_paths[0]))
    if frame is None:
        raise RuntimeError(f"Cannot read {frame_paths[0]}")
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        25.0,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {output}")
    for _ in range(total_frames):
        writer.write(frame)
    writer.release()
    return output


def scale_ground_truth(
    gt: dict, scale_x: float, scale_y: float
) -> dict:
    scaled = copy.deepcopy(gt)
    coordinate_scale = np.asarray([scale_x, scale_y])
    scaled["lanes"] = {
        lane_id: points * coordinate_scale
        for lane_id, points in gt["lanes"].items()
    }
    scaled["directions"] = {
        direction_id: (
            start * coordinate_scale,
            end * coordinate_scale,
        )
        for direction_id, (start, end) in gt["directions"].items()
    }
    scaled["image_width"] = int(round(gt["image_width"] * scale_x))
    scaled["image_height"] = int(round(gt["image_height"] * scale_y))
    return scaled


def run_scene_scale(scene: str, scale: float, force: bool) -> dict:
    scale_code = int(round(scale * 100))
    scene_key = f"{scene}_s{scale_code:03d}"
    output_dir = OUTPUT_ROOT / scene / scene_key / "STRIDE_CFPT"
    evaluation_path = output_dir / "evaluation.json"
    if evaluation_path.is_file() and not force:
        with evaluation_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    cache = create_scaled_cache(scene, scene_key, scale)
    video = create_repeated_video(
        scene,
        scene_key,
        cache["width"],
        cache["height"],
        cache["total_frames"],
    )
    gt = scale_ground_truth(
        load_ground_truth(str(GT_ROOT / f"{scene}.json")),
        cache["width"] / 960.0,
        cache["height"] / 540.0,
    )
    frame = cv2.imread(str(sorted((FRAME_ROOT / scene).glob("*.jpg"))[0]))
    frame = cv2.resize(
        frame,
        (cache["width"], cache["height"]),
        interpolation=cv2.INTER_AREA,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = run_one(
        "STRIDE_CFPT",
        str(video),
        str(output_dir),
        gt,
        frame,
    )
    if evaluation is None:
        raise RuntimeError(f"Resolution run failed for {scene} at {scale}")
    evaluation["source_scene"] = scene
    evaluation["geometry_scale"] = scale
    evaluation["experiment_scope"] = (
        "post-detection geometry sensitivity; detections and annotations "
        "scaled from native resolution"
    )
    with evaluation_path.open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, default=str)
    return evaluation


def summarize(scenes: list[str], scales: list[float]) -> dict:
    metrics = [
        "mean_region_iou",
        "region_f1",
        "direction_coverage",
        "directed_direction_coverage",
        "mean_direction_error_directed_deg",
        "lane_count_error",
    ]
    summary = {
        "scope": (
            "Geometry-only sensitivity. This is not a detector-resolution or "
            "cross-camera generalization experiment."
        ),
        "selection": "scene quantiles by native mean detection density",
        "scenes": scenes,
        "scales": {},
    }
    for scale in scales:
        rows = []
        for scene in scenes:
            path = (
                OUTPUT_ROOT
                / scene
                / f"{scene}_s{int(round(scale * 100)):03d}"
                / "STRIDE_CFPT"
                / "evaluation.json"
            )
            with path.open("r", encoding="utf-8") as handle:
                rows.append(json.load(handle))
        summary["scales"][f"{scale:.2f}"] = {
            metric: float(
                np.mean(
                    [
                        row[metric]
                        for row in rows
                        if row.get(metric) is not None
                        and np.isfinite(float(row[metric]))
                    ]
                )
            )
            for metric in metrics
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", help="One or more comma-separated scenes")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--scales", default="0.75,0.50")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    scenes = (
        [value.strip() for value in args.scene.split(",") if value.strip()]
        if args.scene
        else select_density_quantiles(args.count)
    )
    scales = [float(value) for value in args.scales.split(",")]
    for scene in scenes:
        for scale in scales:
            print(f"[resolution] {scene} scale={scale:.2f}", flush=True)
            run_scene_scale(scene, scale, args.force)

    if not args.scene:
        report = summarize(scenes, scales)
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_ROOT / "summary.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report, indent=2))

    if not args.keep_temp:
        for pattern in ("*.avi", "*.mp4"):
            for video in TEMP_ROOT.glob(pattern):
                try:
                    video.unlink(missing_ok=True)
                except PermissionError:
                    # A parallel worker may still hold a recently closed file.
                    pass


if __name__ == "__main__":
    main()
