"""End-to-end camera-resolution pilot with fresh YOLO detections.

This experiment resizes the real DETRAC frames before detection, rebuilds the
detection cache, scales the existing annotations, and then evaluates the
frozen swept-evidence and purity configuration. It therefore includes detector
degradation, unlike the geometry-only coordinate-scaling study.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from build_detection_cache import (
    MODEL_PATH,
    VEHICLE_CLASSES,
    frame_paths,
    frame_skip,
    result_boxes,
    write_cache,
)
from evaluate_all import load_ground_truth, run_one


ROOT = Path(__file__).resolve().parent
GT_ROOT = ROOT / "ground_truth"
CACHE_ROOT = ROOT / "detection_cache"
ARCHITECTURE = "STRIDE_R_PURITY"
OUTPUT_ROOT = ROOT / "results" / "detector_resolution_pilot_purity"
TEMP_ROOT = ROOT / "detector_resolution_temp"

DEFAULT_SCENES = ["MVI_39051", "MVI_40793", "MVI_40192"]
DEFAULT_SCALES = [0.50, 0.75, 1.00]


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return (
        max(2, 2 * int(round(width * scale / 2))),
        max(2, 2 * int(round(height * scale / 2))),
    )


def scene_key(scene: str, scale: float) -> str:
    return f"{scene}_detres{int(round(scale * 100)):03d}"


def cache_path(
    key: str,
    width: int,
    height: int,
    total_frames: int,
    skip: int,
) -> Path:
    return CACHE_ROOT / (
        f"{key}_{width}x{height}_{total_frames}f_"
        f"skip{skip}_yolov8n.json.gz"
    )


def valid_cache(path: Path, expected_calls: int) -> bool:
    if not path.is_file():
        return False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        return (
            payload.get("version") == 1
            and payload.get("cache_builder", {}).get("source")
            == "fresh_detection_on_resized_frames"
            and len(payload.get("detections", [])) == expected_calls
        )
    except (OSError, ValueError, TypeError):
        return False


def build_resized_cache(
    model: YOLO,
    scene: str,
    scale: float,
    device: str,
    batch: int,
    force: bool,
) -> tuple[dict, Path]:
    paths = frame_paths(scene)
    if not paths:
        raise FileNotFoundError(f"No frames found for {scene}")
    sample = cv2.imread(paths[0])
    if sample is None:
        raise RuntimeError(f"Cannot read {paths[0]}")
    native_height, native_width = sample.shape[:2]
    width, height = scaled_size(native_width, native_height, scale)
    skip = frame_skip(len(paths))
    selected = paths[::skip]
    output = cache_path(
        scene_key(scene, scale),
        width,
        height,
        len(paths),
        skip,
    )
    if not force and valid_cache(output, len(selected)):
        with gzip.open(output, "rt", encoding="utf-8") as handle:
            return json.load(handle), output

    started = time.perf_counter()
    detections: list[list[list[float]]] = []
    for start in range(0, len(selected), batch):
        images = []
        for path in selected[start : start + batch]:
            frame = cv2.imread(path)
            if frame is None:
                raise RuntimeError(f"Cannot read {path}")
            images.append(
                cv2.resize(
                    frame,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )
            )
        predictions = model.predict(
            source=images,
            conf=0.25,
            imgsz=640,
            verbose=False,
            classes=VEHICLE_CLASSES,
            device=device,
            batch=batch,
            stream=True,
        )
        detections.extend(result_boxes(result) for result in predictions)
        print(
            f"[detector-resolution] {scene} {scale:.2f}: "
            f"{min(start + batch, len(selected))}/{len(selected)}",
            flush=True,
        )

    elapsed = time.perf_counter() - started
    payload = {
        "version": 1,
        "width": width,
        "height": height,
        "total_frames": len(paths),
        "frame_skip": skip,
        "detector": (
            "yolov8n_conf0.25_imgsz640_vehicle_classes_2_3_5_7"
        ),
        "cache_builder": {
            "source": "fresh_detection_on_resized_frames",
            "requested_scale": scale,
            "native_size": [native_width, native_height],
            "resized_size": [width, height],
            "device": device,
            "batch": batch,
            "detector_seconds": elapsed,
            "processed_frames": len(selected),
        },
        "detections": detections,
    }
    write_cache(output, payload)
    return payload, output


def placeholder_video(
    scene: str,
    scale: float,
    width: int,
    height: int,
    total_frames: int,
) -> Path:
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    output = TEMP_ROOT / f"{scene_key(scene, scale)}.mp4"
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

    first_path = frame_paths(scene)[0]
    frame = cv2.imread(first_path)
    if frame is None:
        raise RuntimeError(f"Cannot read {first_path}")
    frame = cv2.resize(
        frame, (width, height), interpolation=cv2.INTER_AREA
    )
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
    ground_truth: dict,
    scale_x: float,
    scale_y: float,
) -> dict:
    scaled = copy.deepcopy(ground_truth)
    coordinate_scale = np.asarray([scale_x, scale_y])
    scaled["lanes"] = {
        lane_id: points * coordinate_scale
        for lane_id, points in ground_truth["lanes"].items()
    }
    scaled["directions"] = {
        direction_id: (
            start * coordinate_scale,
            end * coordinate_scale,
        )
        for direction_id, (start, end) in ground_truth[
            "directions"
        ].items()
    }
    scaled["image_width"] = int(
        round(ground_truth["image_width"] * scale_x)
    )
    scaled["image_height"] = int(
        round(ground_truth["image_height"] * scale_y)
    )
    return scaled


def native_evaluation(scene: str) -> dict:
    path = ROOT / "results" / scene / ARCHITECTURE / "evaluation.json"
    with path.open("r", encoding="utf-8") as handle:
        evaluation = json.load(handle)
    cache_matches = sorted(
        CACHE_ROOT.glob(f"{scene}_960x540_*_yolov8n.json.gz")
    )
    if not cache_matches:
        raise FileNotFoundError(f"No native cache for {scene}")
    with gzip.open(cache_matches[0], "rt", encoding="utf-8") as handle:
        cache = json.load(handle)
    counts = [len(frame) for frame in cache.get("detections", [])]
    evaluation["fresh_detection_scale"] = 1.0
    evaluation["mean_detections_per_processed_frame"] = (
        float(np.mean(counts)) if counts else 0.0
    )
    evaluation["detector_seconds"] = None
    return evaluation


def run_scale(
    model: YOLO,
    scene: str,
    scale: float,
    device: str,
    batch: int,
    force: bool,
) -> dict:
    if math.isclose(scale, 1.0):
        return native_evaluation(scene)

    output_dir = (
        OUTPUT_ROOT
        / scene
        / scene_key(scene, scale)
        / ARCHITECTURE
    )
    evaluation_path = output_dir / "evaluation.json"
    if evaluation_path.is_file() and not force:
        with evaluation_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    cache, _ = build_resized_cache(
        model, scene, scale, device, batch, force
    )
    width = int(cache["width"])
    height = int(cache["height"])
    video = placeholder_video(
        scene,
        scale,
        width,
        height,
        int(cache["total_frames"]),
    )
    ground_truth = scale_ground_truth(
        load_ground_truth(str(GT_ROOT / f"{scene}.json")),
        width / 960.0,
        height / 540.0,
    )
    frame = cv2.imread(frame_paths(scene)[0])
    frame = cv2.resize(
        frame, (width, height), interpolation=cv2.INTER_AREA
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = run_one(
        ARCHITECTURE,
        str(video),
        str(output_dir),
        ground_truth,
        frame,
    )
    if evaluation is None:
        raise RuntimeError(f"Evaluation failed for {scene} at {scale}")
    counts = [len(item) for item in cache.get("detections", [])]
    evaluation.update(
        {
            "source_scene": scene,
            "fresh_detection_scale": scale,
            "experiment_scope": (
                "Fresh YOLO detection on actual resized source frames; "
                "ground-truth coordinates scaled automatically."
            ),
            "mean_detections_per_processed_frame": (
                float(np.mean(counts)) if counts else 0.0
            ),
            "detector_seconds": cache["cache_builder"][
                "detector_seconds"
            ],
        }
    )
    with evaluation_path.open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, default=str)
    return evaluation


def summarize(
    scenes: list[str],
    scales: list[float],
    rows: dict[float, list[dict]],
) -> dict:
    metrics = [
        "mean_region_iou",
        "region_f1",
        "directed_direction_coverage",
        "mean_direction_error_directed_deg",
        "lane_count_error",
        "mean_detections_per_processed_frame",
    ]
    report = {
        "scope": (
            "Three-scene density-stratified end-to-end pilot for the frozen "
            "swept-evidence and purity configuration. Real source frames are "
            "resized before fresh "
            "YOLO detection."
        ),
        "selection": {
            "scenes": scenes,
            "rationale": "low, medium, and high native detection density",
        },
        "scales": {},
        "per_scene": {},
    }
    for scale in scales:
        scale_rows = rows[scale]
        report["scales"][f"{scale:.2f}"] = {}
        for metric in metrics:
            values = [
                float(row[metric])
                for row in scale_rows
                if row.get(metric) is not None
                and np.isfinite(float(row[metric]))
            ]
            report["scales"][f"{scale:.2f}"][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "min": float(np.min(values)) if values else None,
                "max": float(np.max(values)) if values else None,
            }
        for scene, row in zip(scenes, scale_rows):
            report["per_scene"].setdefault(scene, {})[
                f"{scale:.2f}"
            ] = {
                metric: row.get(metric) for metric in metrics
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenes", default=",".join(DEFAULT_SCENES)
    )
    parser.add_argument(
        "--scales", default=",".join(map(str, DEFAULT_SCALES))
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    scenes = [
        value.strip() for value in args.scenes.split(",") if value.strip()
    ]
    scales = sorted(
        float(value)
        for value in args.scales.split(",")
        if value.strip()
    )
    model = YOLO(str(MODEL_PATH))
    rows: dict[float, list[dict]] = {scale: [] for scale in scales}
    for scale in scales:
        for scene in scenes:
            print(
                f"[detector-resolution] scene={scene} scale={scale:.2f}",
                flush=True,
            )
            rows[scale].append(
                run_scale(
                    model,
                    scene,
                    scale,
                    args.device,
                    args.batch,
                    args.force,
                )
            )

    report = summarize(scenes, scales, rows)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_ROOT / "summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))

    if not args.keep_temp:
        for video in TEMP_ROOT.glob("*.mp4"):
            try:
                video.unlink(missing_ok=True)
            except PermissionError:
                pass


if __name__ == "__main__":
    main()
