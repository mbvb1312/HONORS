"""Zero-shot Polar R-CNN comparison on the 47 fixed-camera STRIDE scenes.

Polar R-CNN is an in-car lane-marking detector. STRIDE estimates observed
road-use regions from fixed-camera video. Their native benchmark metrics are
not interchangeable, so this script evaluates only a shared geometric
diagnostic: distance-tolerant boundary localization against the same CCTV
polygon annotations.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_ROOT = SCRIPT_DIR.parent.parent
GYM_ROOT = PAPER_ROOT / "experiment"
FRAME_ROOT = Path(
    os.environ.get(
        "STRIDE_DETRAC_ROOT",
        PAPER_ROOT / "data" / "UA-DETRAC" / "DETRAC-Images",
    )
)
GT_ROOT = GYM_ROOT / "ground_truth"
POLAR_ROOT = SCRIPT_DIR.parent / "third_party" / "PolarRCNN"
WEIGHT_PATH = SCRIPT_DIR.parent / "weights" / "polarrcnn_culane_r18.pth"
OUTPUT_ROOT = PAPER_ROOT / "results" / "baseline_comparisons" / "polarrcnn_cctv_boundary_purity"
ARCH_ROOT = GYM_ROOT / "architectures"

SAMPLE_FRACTIONS = [0.10, 0.30, 0.50, 0.70, 0.90]
BOUNDARY_TOLERANCES = [10, 20]
VISUAL_SCENES = {"MVI_39501", "MVI_40213", "MVI_40863"}


def install_nms_stub() -> None:
    """Polar R-CNN's NMS-free checkpoint does not call the compiled NMS op."""
    package = types.ModuleType("FastNMS")
    package.__path__ = []
    module = types.ModuleType("FastNMS.fastnms")

    def unavailable_nms(*_args, **_kwargs):
        raise RuntimeError("NMS is disabled for the NMS-free checkpoint")

    module.nms = unavailable_nms
    sys.modules["FastNMS"] = package
    sys.modules["FastNMS.fastnms"] = module


def load_polarrcnn(device: torch.device):
    if not WEIGHT_PATH.is_file():
        raise FileNotFoundError(WEIGHT_PATH)
    sys.path.insert(0, str(POLAR_ROOT))
    install_nms_stub()

    config_module = importlib.import_module(
        "Config.polarrcnn_culane_r18"
    )
    config = types.SimpleNamespace()
    for name, value in vars(config_module).items():
        if not name.startswith("_"):
            setattr(config, name, value)
    config.pretrained = False

    from Models.build import build_model

    model = build_model(config)
    weights = torch.load(
        WEIGHT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    return model, config


def preprocess(frame: np.ndarray, config, device: torch.device) -> torch.Tensor:
    height = frame.shape[0]
    crop_y = int(round(height * config.cut_height / config.ori_img_h))
    cropped = frame[crop_y:]
    resized = cv2.resize(
        cropped,
        (config.img_w, config.img_h),
        interpolation=cv2.INTER_LINEAR,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb -= np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(device)


def predict_curves(
    model,
    config,
    frame: np.ndarray,
    device: torch.device,
) -> tuple[list[np.ndarray], float]:
    tensor = preprocess(frame, config, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        output = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    height, width = frame.shape[:2]
    curves = []
    for lane in output["lane_list"][0]:
        points = np.asarray(lane["points"], dtype=np.float64)
        if len(points) < 2:
            continue
        points[:, 0] *= width
        points[:, 1] *= height
        valid = (
            (points[:, 0] >= 0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0)
            & (points[:, 1] < height)
        )
        points = points[valid]
        if len(points) >= 2:
            curves.append(points)
    return curves, elapsed


def load_gt_boundaries(scene: str) -> tuple[np.ndarray, dict]:
    with (GT_ROOT / f"{scene}.json").open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    height = int(data["imageHeight"])
    width = int(data["imageWidth"])
    boundary = np.zeros((height, width), dtype=np.uint8)
    lane_count = 0
    for shape in data.get("shapes", []):
        if not shape.get("label", "").strip().lower().startswith("lane"):
            continue
        points = np.asarray(shape["points"], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(boundary, [points], True, 1, 2, cv2.LINE_AA)
        lane_count += 1
    return boundary.astype(bool), {
        "width": width,
        "height": height,
        "lane_count": lane_count,
    }


def draw_curves(
    shape: tuple[int, int],
    curves: list[np.ndarray],
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for curve in curves:
        points = np.rint(curve).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [points], False, 1, 2, cv2.LINE_AA)
    return mask.astype(bool)


def region_boundary(region_mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    boundary = cv2.morphologyEx(
        region_mask.astype(np.uint8),
        cv2.MORPH_GRADIENT,
        kernel,
    )
    return boundary.astype(bool)


def distance_to(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform(
        (~mask).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )


def boundary_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    tolerance: int,
) -> dict:
    predicted_count = int(prediction.sum())
    gt_count = int(ground_truth.sum())
    if predicted_count == 0 or gt_count == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = float(
        np.mean(distance_to(ground_truth)[prediction] <= tolerance)
    )
    recall = float(
        np.mean(distance_to(prediction)[ground_truth] <= tolerance)
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def run_stride(scene: str) -> tuple[np.ndarray, float]:
    sys.path.insert(0, str(ARCH_ROOT))
    from STRIDE_R import STRIDERPurityDetector

    pattern = FRAME_ROOT / scene / "img%05d.jpg"
    detector = STRIDERPurityDetector(str(pattern))
    started = time.perf_counter()
    detector.process()
    elapsed = time.perf_counter() - started
    final_labeled = getattr(
        detector,
        "_final_labeled",
        np.zeros((detector.H, detector.W), dtype=np.int32),
    )
    mask = final_labeled > 0
    return region_boundary(mask), elapsed


def sample_frames(scene: str) -> list[tuple[int, np.ndarray]]:
    paths = sorted((FRAME_ROOT / scene).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(scene)
    indices = sorted(
        {
            min(
                len(paths) - 1,
                max(0, int(round(fraction * (len(paths) - 1)))),
            )
            for fraction in SAMPLE_FRACTIONS
        }
    )
    frames = []
    for index in indices:
        frame = cv2.imread(str(paths[index]))
        if frame is None:
            raise RuntimeError(f"Cannot read {paths[index]}")
        frames.append((index, frame))
    return frames


def save_visual(
    scene: str,
    frame: np.ndarray,
    ground_truth: np.ndarray,
    polar_boundary: np.ndarray,
    stride_boundary: np.ndarray,
) -> None:
    panels = []
    definitions = [
        ("Ground-truth region boundaries", ground_truth, (0, 255, 255)),
        ("Polar R-CNN lane curves", polar_boundary, (0, 255, 0)),
        ("STRIDE region boundaries", stride_boundary, (255, 120, 0)),
    ]
    for title, mask, color in definitions:
        panel = frame.copy()
        panel[mask] = color
        cv2.putText(
            panel,
            title,
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            title,
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel)
    cv2.imwrite(
        str(OUTPUT_ROOT / f"{scene}_comparison.png"),
        np.hstack(panels),
    )


def bootstrap_mean_ci(values: list[float], iterations: int = 10000) -> list[float]:
    rng = np.random.default_rng(20260729)
    values_array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(
        values_array,
        size=(iterations, len(values_array)),
        replace=True,
    ).mean(axis=1)
    return [
        float(np.percentile(samples, 2.5)),
        float(np.percentile(samples, 97.5)),
    ]


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_polarrcnn(device)

    scenes = sorted(path.stem for path in GT_ROOT.glob("*.json"))
    partial_path = OUTPUT_ROOT / "partial_records.json"
    if partial_path.is_file():
        with partial_path.open("r", encoding="utf-8") as handle:
            records = json.load(handle)
    else:
        records = []
    completed_scenes = {record["scene"] for record in records}
    for scene_index, scene in enumerate(scenes, start=1):
        if scene in completed_scenes:
            print(
                f"[{scene_index}/{len(scenes)}] {scene} (cached)",
                flush=True,
            )
            continue
        print(f"[{scene_index}/{len(scenes)}] {scene}", flush=True)
        ground_truth, gt_info = load_gt_boundaries(scene)
        stride_boundary, stride_seconds = run_stride(scene)

        sampled = sample_frames(scene)
        polar_boundaries = []
        inference_seconds = []
        lane_counts = []
        middle_frame = sampled[len(sampled) // 2][1]
        for _, frame in sampled:
            curves, elapsed = predict_curves(model, config, frame, device)
            inference_seconds.append(elapsed)
            lane_counts.append(len(curves))
            polar_boundaries.append(
                draw_curves(ground_truth.shape, curves)
            )
        polar_boundary = np.logical_or.reduce(polar_boundaries)

        record = {
            "scene": scene,
            "gt_lane_count": gt_info["lane_count"],
            "sampled_frame_count": len(sampled),
            "polar_mean_curve_count": float(np.mean(lane_counts)),
            "polar_mean_inference_seconds": float(
                np.mean(inference_seconds)
            ),
            "stride_post_detection_seconds": stride_seconds,
        }
        for tolerance in BOUNDARY_TOLERANCES:
            for prefix, mask in [
                ("polar", polar_boundary),
                ("stride", stride_boundary),
            ]:
                metrics = boundary_metrics(mask, ground_truth, tolerance)
                for metric, value in metrics.items():
                    record[
                        f"{prefix}_{metric}_at_{tolerance}px"
                    ] = value
        records.append(record)
        with partial_path.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)

        if scene in VISUAL_SCENES:
            save_visual(
                scene,
                middle_frame,
                ground_truth,
                polar_boundary,
                stride_boundary,
            )

    metric_keys = [
        f"{prefix}_{metric}_at_{tolerance}px"
        for tolerance in BOUNDARY_TOLERANCES
        for prefix in ["polar", "stride"]
        for metric in ["precision", "recall", "f1"]
    ]
    summary = {
        "scope": (
            "Zero-shot cross-view diagnostic on 47 fixed-camera scenes. "
            "Polar R-CNN uses its published CULane ResNet-18 checkpoint; "
            "no CCTV fine-tuning is performed."
        ),
        "important_limitation": (
            "Polar R-CNN predicts painted lane curves from individual in-car "
            "images; STRIDE predicts observed road-use region boundaries from "
            "fixed-camera video. This shared boundary diagnostic is not a "
            "replacement for either method's native benchmark metric."
        ),
        "device": str(device),
        "scene_count": len(records),
        "sample_fractions": SAMPLE_FRACTIONS,
        "metrics": {
            key: {
                "mean": float(np.mean([record[key] for record in records])),
                "ci95": bootstrap_mean_ci(
                    [record[key] for record in records]
                ),
            }
            for key in metric_keys
        },
        "runtime": {
            "polar_mean_inference_seconds_per_frame": float(
                np.mean(
                    [
                        record["polar_mean_inference_seconds"]
                        for record in records
                    ]
                )
            ),
            "stride_mean_post_detection_seconds_per_video": float(
                np.mean(
                    [
                        record["stride_post_detection_seconds"]
                        for record in records
                    ]
                )
            ),
        },
    }

    with (OUTPUT_ROOT / "per_scene.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (OUTPUT_ROOT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
