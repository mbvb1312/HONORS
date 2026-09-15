"""Controlled STRIDE sensitivity to available video evidence length."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
from pathlib import Path

import cv2
import numpy as np

from evaluate_all import load_ground_truth, run_one
from evaluate_resolution_sensitivity import (
    FRAME_ROOT,
    GT_ROOT,
    CACHE_ROOT,
    load_cache,
    select_density_quantiles,
)


ROOT = Path(__file__).resolve().parent
ARCHITECTURE = "STRIDE_R_PURITY"
OUTPUT_ROOT = ROOT / "results" / "video_length_sensitivity_purity"
TEMP_ROOT = ROOT / "video_length_temp"


def prefix_cache_path(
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


def create_prefix_cache(
    scene: str,
    scene_key: str,
    fraction: float,
) -> dict:
    native = load_cache(scene)
    detections = native.get("detections", [])
    total_frames = max(2, int(math.ceil(len(detections) * fraction)))
    prefix = copy.deepcopy(native)
    prefix["total_frames"] = total_frames
    prefix["detections"] = prefix["detections"][:total_frames]
    prefix["detector"] = (
        f"{native.get('detector', 'yolov8n')}; "
        f"prefix_fraction_{fraction:.2f}"
    )
    prefix["cache_builder"] = {
        "source": "native cached detections",
        "evidence_prefix_fraction": fraction,
        "source_total_frames": native["total_frames"],
    }
    output = prefix_cache_path(
        scene_key,
        prefix["width"],
        prefix["height"],
        total_frames,
        prefix["frame_skip"],
    )
    with gzip.open(output, "wt", encoding="utf-8") as handle:
        json.dump(prefix, handle, separators=(",", ":"))
    return prefix


def create_placeholder_video(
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

    frame_path = sorted((FRAME_ROOT / scene).glob("*.jpg"))[0]
    frame = cv2.imread(str(frame_path))
    if frame is None:
        raise RuntimeError(f"Cannot read {frame_path}")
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


def run_scene_fraction(
    scene: str,
    fraction: float,
    force: bool,
) -> dict:
    fraction_code = int(round(fraction * 100))
    scene_key = f"{scene}_l{fraction_code:03d}"
    output_dir = OUTPUT_ROOT / scene / scene_key / ARCHITECTURE
    evaluation_path = output_dir / "evaluation.json"
    if evaluation_path.is_file() and not force:
        with evaluation_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    prefix = create_prefix_cache(scene, scene_key, fraction)
    video = create_placeholder_video(
        scene,
        scene_key,
        prefix["width"],
        prefix["height"],
        prefix["total_frames"],
    )
    gt = load_ground_truth(str(GT_ROOT / f"{scene}.json"))
    frame = cv2.imread(str(sorted((FRAME_ROOT / scene).glob("*.jpg"))[0]))
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation = run_one(
        ARCHITECTURE,
        str(video),
        str(output_dir),
        gt,
        frame,
    )
    if evaluation is None:
        raise RuntimeError(
            f"Video-length run failed for {scene} at {fraction:.2f}"
        )
    evaluation["source_scene"] = scene
    evaluation["evidence_prefix_fraction"] = fraction
    evaluation["experiment_scope"] = (
        "Controlled prefix of native cached detections; no frames are "
        "randomly sampled and no detector is rerun."
    )
    with evaluation_path.open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, default=str)
    return evaluation


def native_evaluation(scene: str) -> dict:
    path = ROOT / "results" / scene / ARCHITECTURE / "evaluation.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def summarize(scenes: list[str], fractions: list[float]) -> dict:
    metrics = [
        "mean_region_iou",
        "region_f1",
        "direction_coverage",
        "directed_direction_coverage",
        "mean_direction_error_directed_deg",
        "lane_count_error",
    ]
    rows_by_fraction = {}
    for fraction in fractions:
        if math.isclose(fraction, 1.0):
            rows_by_fraction[fraction] = [
                native_evaluation(scene) for scene in scenes
            ]
        else:
            rows_by_fraction[fraction] = []
            for scene in scenes:
                path = (
                    OUTPUT_ROOT
                    / scene
                    / f"{scene}_l{int(round(fraction * 100)):03d}"
                    / ARCHITECTURE
                    / "evaluation.json"
                )
                with path.open("r", encoding="utf-8") as handle:
                    rows_by_fraction[fraction].append(json.load(handle))

    summary = {
        "scope": (
            "Evidence-prefix sensitivity on density-stratified scenes. "
            "The detector is not rerun."
        ),
        "selection": "scene quantiles by native mean detection density",
        "scenes": scenes,
        "fractions": {},
    }
    for fraction, rows in rows_by_fraction.items():
        fraction_summary = {}
        for metric in metrics:
            values = [
                float(row[metric])
                for row in rows
                if row.get(metric) is not None
                and np.isfinite(float(row[metric]))
            ]
            fraction_summary[metric] = {
                "mean": float(np.mean(values)) if values else None,
                "ci95": bootstrap_mean_ci(values) if values else None,
            }
        summary["fractions"][f"{fraction:.2f}"] = fraction_summary
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", help="One or more comma-separated scenes")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--fractions", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args()

    scenes = (
        [value.strip() for value in args.scene.split(",") if value.strip()]
        if args.scene
        else select_density_quantiles(args.count)
    )
    fractions = [float(value) for value in args.fractions.split(",")]
    for scene in scenes:
        for fraction in fractions:
            if math.isclose(fraction, 1.0):
                continue
            print(
                f"[video-length] {scene} fraction={fraction:.2f}",
                flush=True,
            )
            run_scene_fraction(scene, fraction, args.force)

    if not args.scene:
        report = summarize(scenes, fractions)
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_ROOT / "summary.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report, indent=2))

    if not args.keep_temp:
        for video in TEMP_ROOT.glob("*.mp4"):
            try:
                video.unlink(missing_ok=True)
            except PermissionError:
                # A parallel worker may still hold a recently closed capture.
                pass


if __name__ == "__main__":
    main()
