"""Build reusable YOLO detection caches directly from DETRAC image sequences."""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import tempfile
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DETRAC_ROOT = Path(
    os.environ.get(
        "STRIDE_DETRAC_ROOT",
        ROOT.parent / "data" / "UA-DETRAC" / "DETRAC-Images",
    )
)
GROUND_TRUTH = ROOT / "ground_truth"
CACHE_DIR = ROOT / "detection_cache"
MODEL_PATH = ROOT / "yolov8n.pt"
VEHICLE_CLASSES = [2, 3, 5, 7]


def frame_skip(frame_count: int) -> int:
    if frame_count > 5000:
        return 3
    if frame_count > 2000:
        return 2
    return 1


def frame_paths(scene: str) -> list[str]:
    scene_dir = DETRAC_ROOT / scene
    paths = sorted(glob.glob(str(scene_dir / "img*.jpg")))
    if not paths:
        paths = sorted(glob.glob(str(scene_dir / "*.jpg")))
    return paths


def cache_path(
    scene: str, width: int, height: int, frames: int, skip: int
) -> Path:
    return CACHE_DIR / (
        f"{scene}_{width}x{height}_{frames}f_skip{skip}_yolov8n.json.gz"
    )


def valid_cache(
    path: Path, width: int, height: int, frames: int, skip: int
) -> bool:
    if not path.is_file():
        return False
    expected = math.ceil(frames / skip)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        return (
            payload.get("version") == 1
            and payload.get("width") == width
            and payload.get("height") == height
            and payload.get("total_frames") == frames
            and payload.get("frame_skip") == skip
            and len(payload.get("detections", [])) == expected
        )
    except (OSError, ValueError, TypeError):
        return False


def result_boxes(result) -> list[list[float]]:
    boxes = []
    if result.boxes is None:
        return boxes
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        confidence = float(box.conf[0].cpu().numpy())
        boxes.append(
            [
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                confidence,
            ]
        )
    return boxes


def write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    try:
        with gzip.open(temporary_name, "wt", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def build_scene(
    model: YOLO,
    scene: str,
    device: str,
    batch: int,
    force: bool,
) -> dict:
    paths = frame_paths(scene)
    if not paths:
        raise FileNotFoundError(f"No frames found for {scene}")
    sample = cv2.imread(paths[0])
    if sample is None:
        raise RuntimeError(f"Cannot read {paths[0]}")
    height, width = sample.shape[:2]
    skip = frame_skip(len(paths))
    output = cache_path(scene, width, height, len(paths), skip)
    if not force and valid_cache(output, width, height, len(paths), skip):
        print(f"[cache] {scene}: reuse {output.name}", flush=True)
        return {"scene": scene, "status": "reused", "seconds": 0.0}

    selected = paths[::skip]
    print(
        f"[cache] {scene}: {len(selected)}/{len(paths)} frames, "
        f"device={device}, batch={batch}",
        flush=True,
    )
    started = time.perf_counter()
    detections = []
    # Explicit chunks avoid Ultralytics retaining an entire long image list in
    # GPU-backed loader state on Windows while preserving identical inference
    # settings for every frame.
    for start in range(0, len(selected), batch):
        predictions = model.predict(
            source=selected[start : start + batch],
            conf=0.25,
            imgsz=640,
            verbose=False,
            classes=VEHICLE_CLASSES,
            device=device,
            batch=batch,
            stream=True,
        )
        detections.extend(result_boxes(result) for result in predictions)
    if len(detections) != len(selected):
        raise RuntimeError(
            f"{scene}: expected {len(selected)} results, got {len(detections)}"
        )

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
            "source": "original_image_sequence",
            "device": device,
            "batch": batch,
        },
        "detections": detections,
    }
    write_cache(output, payload)
    elapsed = time.perf_counter() - started
    fps = len(selected) / max(elapsed, 1e-10)
    print(
        f"[cache] {scene}: saved in {elapsed:.1f}s ({fps:.1f} fps)",
        flush=True,
    )
    return {"scene": scene, "status": "built", "seconds": elapsed, "fps": fps}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.scene:
        scenes = [args.scene]
    else:
        scenes = sorted(path.stem for path in GROUND_TRUTH.glob("*.json"))

    model = YOLO(str(MODEL_PATH))
    summary = []
    started = time.perf_counter()
    for index, scene in enumerate(scenes, 1):
        print(f"[cache] scene {index}/{len(scenes)}", flush=True)
        summary.append(
            build_scene(model, scene, args.device, args.batch, args.force)
        )

    elapsed = time.perf_counter() - started
    built = sum(item["status"] == "built" for item in summary)
    print(
        f"[cache] complete: built={built}, reused={len(summary) - built}, "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
