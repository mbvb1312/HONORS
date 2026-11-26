"""Local one-factor sensitivity using frozen detections and the published code.

No detector is run and no historical result or architecture file is modified.
The default must reproduce each frozen scene before its perturbations are used.
"""

from pathlib import Path
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import math
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
GYM = ROOT.parents[1] / "experiment"
OUT = ROOT / "PARAMETER_SENSITIVITY"
CONFIG_DIR = OUT / "ultralytics"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(CONFIG_DIR)
sys.path[:0] = [str(GYM), str(GYM / "architectures")]

import cv2
import numpy as np
from STRIDE import FrameMatcher
from STRIDE_R import DirectionalEvidenceField, STRIDERDetector
from analyze_stride_r_study import corrected_record
from evaluate_all import load_ground_truth, match_lanes, merge_overlapping_lanes

CONFIGS = [
    ("default", .65, .60, 12, 25.),
    ("width_055", .55, .60, 12, 25.),
    ("width_075", .75, .60, 12, 25.),
    ("purity_050", .65, .50, 12, 25.),
    ("purity_070", .65, .70, 12, 25.),
    ("bins_08", .65, .60, 8, 25.),
    ("bins_16", .65, .60, 16, 25.),
    ("merge_15", .65, .60, 12, 15.),
    ("merge_35", .65, .60, 12, 35.),
]
METRICS = ["recall_aware_iou", "region_f1", "lane_count_error",
           "directed_direction_coverage", "direction_error_directed_deg"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoder(field, cache, purity, merge):
    detector = STRIDERDetector.__new__(STRIDERDetector)
    detector.W, detector.H = cache["width"], cache["height"]
    detector.fps, detector.total_frames = 25., cache["total_frames"]
    detector.duration = detector.total_frames / detector.fps
    detector.flow_field = field
    detector.direction_bins = field.direction_bins
    detector.flow_sigma = max(1.2, .0075 * np.hypot(field.width, field.height))
    detector.direction_peak_fraction = .08
    detector.direction_merge_degrees = merge
    detector.min_direction_purity = purity
    detector.use_persistence_filter = False
    detector.min_temporal_persistence = .25
    detector.window_snapshots = []
    detector.reliability_threshold = .50
    detector._partial_window_finalized = True
    detector.displacement_count = field.segment_count
    detector.variant_name = "STRIDE_R_PURITY_LOCAL_SENSITIVITY"
    detector.cap = cv2.VideoCapture()
    return detector


def evaluate(field, cache, gt, purity, merge):
    detector = decoder(field, cache, purity, merge)
    result = detector._extract_lanes()
    lanes, masks = merge_overlapping_lanes(
        result["lanes"], detector._lane_masks, detector.H, detector.W)
    matches = match_lanes(lanes, gt["lanes"], gt["directions"], detector.H,
                         detector.W, predicted_masks=masks,
                         gt_directed_angles=gt["directed_angles"])
    n_gt, n_pred = len(gt["lanes"]), len(lanes)
    angles = [abs((m["predicted_angle_deg"] - gt["directed_angles"][m["gt_lane_id"]]
                   + 180.) % 360. - 180.) for m in matches
              if m["gt_lane_id"] in gt["directed_angles"]]
    n_directed = len(gt["directed_angles"])
    detector.cap.release()
    return {
        "recall_aware_iou": sum(m["region_iou"] for m in matches) / n_gt if n_gt else 0.,
        "region_f1": 2. * len(matches) / (n_gt + n_pred) if n_gt + n_pred else 0.,
        "lane_count_error": abs(n_pred - n_gt),
        "directed_direction_coverage": len(angles) / n_directed if n_directed else 0.,
        "direction_error_directed_deg": float(np.mean(angles)) if angles else None,
        "predicted_lane_count": n_pred,
        "gt_lane_count": n_gt,
        "lane_matches": matches,
    }


def run_scene(scene):
    target = OUT / "scenes" / f"{scene}.json"
    if target.is_file():
        return json.loads(target.read_text())
    started = time.perf_counter()
    cache_paths = sorted((GYM / "detection_cache").glob(f"{scene}_960x540_*_yolov8n.json.gz"))
    if len(cache_paths) != 1:
        raise RuntimeError(f"Expected one native cache for {scene}: {cache_paths}")
    path = cache_paths[0]
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        cache = json.load(handle)
    expected_calls = math.ceil(cache["total_frames"] / cache["frame_skip"])
    if len(cache["detections"]) != expected_calls:
        raise RuntimeError(f"Incomplete cache for {scene}")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = load_ground_truth(str(GYM / "ground_truth" / f"{scene}.json"))
    matcher = FrameMatcher()
    matches = []
    for boxes in cache["detections"]:
        matches.extend(matcher.match(boxes))
    rows = {}
    fields = {}
    for name, width, purity, bins, merge in CONFIGS:
        key = (width, bins)
        if key not in fields:
            field = DirectionalEvidenceField(cache["width"], cache["height"],
                                             .5, bins, swept_width_fraction=width)
            for previous, current in matches:
                field.add_match(previous, current, frame_interval=cache["frame_skip"])
            fields[key] = field
        with contextlib.redirect_stdout(io.StringIO()):
            rows[name] = evaluate(fields[key], cache, gt, purity, merge)
        if name == "default":
            frozen_path = GYM / "results" / scene / "STRIDE_R_PURITY" / "evaluation.json"
            frozen = corrected_record(scene, "STRIDE_R_PURITY",
                                      json.loads(frozen_path.read_text()))
            for metric in METRICS:
                left, right = rows[name][metric], frozen[metric]
                if left is None or right is None:
                    if left is not None or right is not None:
                        raise RuntimeError(f"Baseline missing-value mismatch: {scene} {metric}")
                elif not math.isclose(left, right, abs_tol=1e-8):
                    raise RuntimeError(f"Baseline mismatch: {scene} {metric}: {left} != {right}")
    report = {"scene": scene, "baseline_reproduced": True,
              "cache_file": str(path), "cache_sha256": digest(path),
              "cache_metadata": {k: cache[k] for k in ("width", "height", "total_frames", "frame_skip")},
              "matched_displacements": len(matches), "configurations": rows,
              "analysis_seconds": time.perf_counter() - started}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def summarize(reports):
    output = {"scope": "Exploratory one-factor post-detection sensitivity on the same fixed 47-scene corpus; not a held-out parameter-selection study",
              "default_retained": True, "scenes": [r["scene"] for r in reports],
              "configurations": {}, "source_sha256": {
                  str(p.relative_to(GYM)): digest(p) for p in
                  [GYM / "architectures" / "STRIDE_R.py", GYM / "architectures" / "STRIDE.py", GYM / "evaluate_all.py"]}}
    for name, width, purity, bins, merge in CONFIGS:
        row = {"width": width, "purity": purity, "bins": bins, "merge_degrees": merge}
        for metric in METRICS:
            values = np.array([r["configurations"][name][metric] for r in reports
                               if r["configurations"][name][metric] is not None], dtype=float)
            rng = np.random.default_rng(20261015)
            means = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
            row[metric] = {"n": len(values), "mean": float(values.mean()),
                           "bootstrap_95_ci": np.quantile(means, [.025, .975]).tolist()}
        output["configurations"][name] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print(json.dumps({k: {m: round(v[m]["mean"], 4) for m in METRICS}
                      for k, v in output["configurations"].items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=47)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    scenes = sorted(p.stem for p in (GYM / "ground_truth").glob("*.json"))[:args.count]
    if args.count == 47 and len(scenes) != 47:
        raise RuntimeError(f"Expected 47 ground-truth scenes, found {len(scenes)}")
    reports = []
    for index, scene in enumerate(scenes, 1):
        report = run_scene(scene)
        reports.append(report)
        print(f"[{index}/{len(scenes)}] {scene}: 9 settings; baseline reproduced; {report['analysis_seconds']:.1f}s", flush=True)
    summarize(reports)


if __name__ == "__main__":
    main()
