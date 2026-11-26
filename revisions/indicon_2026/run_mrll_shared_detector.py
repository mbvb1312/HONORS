"""Run unmodified published MRLL lane estimation on frozen shared detections."""

from pathlib import Path
import argparse
import base64
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GYM = ROOT / "experiment"
UPSTREAM = ROOT / "baselines/third_party/MRLL"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["YOLO_CONFIG_DIR"] = str(HERE / "runtime_settings")
(HERE / "runtime_settings").mkdir(exist_ok=True)
sys.path[:0] = [str(UPSTREAM), str(GYM), str(GYM / "architectures")]

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
np.float = float  # Compatibility with the original NumPy 1.x code; no algorithm change.
from Cycle_Learning_multiple_ROI import Cycle_learning_multiple_ROI
from STRIDE import FrameMatcher
from STRIDE_R import DirectionalEvidenceField


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def load(scene):
    paths = list((GYM / "detection_cache").glob(f"{scene}_960x540_*_yolov8n.json.gz"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one native cache: {paths}")
    with gzip.open(paths[0], "rt", encoding="utf-8") as stream:
        cache = json.load(stream)
    ann = json.loads((GYM / "ground_truth" / f"{scene}.json").read_text())
    frame = cv2.imdecode(np.frombuffer(base64.b64decode(ann["imageData"]), np.uint8), 1)
    if frame is None or frame.shape[:2] != (cache["height"], cache["width"]):
        raise ValueError("Annotation image/cache dimensions disagree")
    truth = np.zeros(frame.shape[:2], np.uint8)
    for shape in ann["shapes"]:
        if shape["shape_type"] == "polygon" and shape["label"].lower().startswith("lane"):
            cv2.fillPoly(truth, [np.asarray(shape["points"], np.int32)], 1)
    return paths[0], cache, frame, truth.astype(bool)


def boundary(mask):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                            np.ones((3, 3), np.uint8)).astype(bool)


def scores(mask, truth):
    union = np.logical_or(mask, truth).sum()
    out = {"support_iou": float(np.logical_and(mask, truth).sum() / union) if union else 0.}
    a, b = boundary(mask), boundary(truth)
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    for tol in (10, 20):
        p = float((db[a] <= tol).mean()) if a.any() else 0.
        r = float((da[b] <= tol).mean()) if a.any() and b.any() else 0.
        out[f"boundary_f1_{tol}px"] = 2*p*r/(p+r) if p+r else 0.
    return out


def primary(cache):
    spec = importlib.util.spec_from_file_location("frozen_sensitivity", ROOT /
        "revisions/indicon_2026/run_parameter_sensitivity.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    field = DirectionalEvidenceField(cache["width"], cache["height"], .5, 12,
                                     swept_width_fraction=.65)
    matcher = FrameMatcher()
    for boxes in cache["detections"]:
        for previous, current in matcher.match(boxes):
            field.add_match(previous, current, frame_interval=cache["frame_skip"])
    det = helper.decoder(field, cache, .60, 25.)
    det._extract_lanes()
    mask = np.zeros((cache["height"], cache["width"]), bool)
    for value in det._lane_masks.values():
        mask |= value
    det.cap.release()
    return mask


def run(scene):
    folder = HERE / "MRLL" / scene
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "comparison.json"
    if target.exists():
        return json.loads(target.read_text())
    started = time.perf_counter()
    record = {"scene": scene, "status": "started", "adaptation": "shared vehicle detector, full-clip single cycle"}
    with (folder / "execution.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            path, cache, frame, truth = load(scene)
            vehicles = []
            for index, boxes in enumerate(cache["detections"]):
                for x1, y1, x2, y2, confidence in boxes:
                    w, h = int(x2-x1), int(y2-y1)
                    if 10 < w < 550 and 10 < h < 550:
                        vehicles.append((int((x1+x2)/2), int((y1+y2)/2), w, h,
                                         index*cache["frame_skip"], confidence))
            record.update(cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          input_vehicle_observations=len(vehicles), selected_frames=len(cache["detections"]))
            tick = time.perf_counter()
            result = Cycle_learning_multiple_ROI(vehicles, frame.copy(), str(folder), 1, 120)
            record["mrll_lane_stage_seconds_including_exports"] = time.perf_counter()-tick
            (folder / "raw_mrll_output.json").write_text(json.dumps(plain(result)), encoding="utf-8")
            mask = np.zeros(frame.shape[:2], np.uint8)
            roi_mask = np.zeros_like(mask)
            for roi in result[0].values():
                left, right, base, top, bottom = roi["baseline_and_roi"]
                cv2.rectangle(roi_mask, (int(left), int(top)), (int(right), int(bottom)), 1, -1)
                for lane in roi["lane boundaries"].values():
                    rows = [(int(y), v["left_boundary_x"], v["right_boundary_x"])
                            for y, v in lane.items()
                            if v["left_boundary_x"] is not None and v["right_boundary_x"] is not None
                            and np.isfinite(v["left_boundary_x"]) and np.isfinite(v["right_boundary_x"])]
                    rows.sort()
                    if len(rows) >= 2:
                        points = [(int(l), y) for y,l,r in rows]+[(int(r),y) for y,l,r in rows[::-1]]
                        cv2.fillPoly(mask, [np.asarray(points, np.int32)], 1)
            record.update(status="complete", mrll=scores(mask.astype(bool), truth),
                          mrll_roi_reference_coverage=float(truth[roi_mask.astype(bool)].sum()/truth.sum()),
                          mrll_lane_count=len(result[2]), mrll_roi_count=len(result[0]))
            tick = time.perf_counter()
            stride = primary(cache)
            record.update(stride=scores(stride, truth), primary_replay_seconds=time.perf_counter()-tick)
            for name, value in (("mrll", mask), ("stride", stride), ("reference", truth)):
                cv2.imwrite(str(folder / f"{name}_support.png"), value.astype(np.uint8)*255)
                image = frame.copy()
                image[value.astype(bool)] = (image[value.astype(bool)]*.7+np.array([0,160,0])*.3).astype(np.uint8)
                contours, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, (255,180,0), 2)
                cv2.imwrite(str(folder / f"{name}_overlay.jpg"), image)
        except Exception:
            record.update(status="exception", error=traceback.format_exc())
            traceback.print_exc()
        finally:
            plt.close("all")
    record["wall_seconds"] = time.perf_counter()-started
    target.write_text(json.dumps(plain(record), indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.scene), indent=2), flush=True)
