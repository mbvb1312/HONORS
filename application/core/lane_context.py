"""Load STRIDE lane-region and direction output for downstream processing."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass
class LaneContext:
    lane_id: int
    bbox: tuple
    mask: np.ndarray
    direction_angle: float
    direction_vector: tuple
    label: str
    confidence: float


def load_lane_context(results_path, frame_shape):
    path = Path(results_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    height, width = frame_shape[:2]
    source_info = data.get("video_info", {})
    source_w = max(1, int(source_info.get("width", width)))
    source_h = max(1, int(source_info.get("height", height)))
    sx, sy = width / source_w, height / source_h

    labels = None
    label_path = path.with_name("lane_labels.png")
    if label_path.exists():
        labels = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        if labels is not None and labels.shape != (height, width):
            labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)

    lane_rows = data.get("operational_lanes") or data.get("lanes") or []
    contexts = []
    for index, lane in enumerate(lane_rows):
        lane_id = int(lane.get("lane_id", index))
        x, y, w, h = lane.get("bbox", [0, 0, width, height])
        x, y = int(round(x * sx)), int(round(y * sy))
        w, h = int(round(w * sx)), int(round(h * sy))
        x, y = max(0, x), max(0, y)
        w, h = min(width - x, max(1, w)), min(height - y, max(1, h))

        if labels is not None:
            mask = labels == int(lane.get("region_label", lane_id + 1))
        else:
            mask = np.zeros((height, width), dtype=bool)
            mask[y:y + h, x:x + w] = True

        vector = lane.get("direction_vector", [1.0, 0.0])
        contexts.append(LaneContext(
            lane_id=lane_id,
            bbox=(x, y, w, h),
            mask=mask,
            direction_angle=float(lane.get("direction_angle", 0.0)),
            direction_vector=(float(vector[0]), float(vector[1])),
            label=str(lane.get("cardinal_direction", "UNKNOWN")),
            confidence=float(lane.get("confidence", lane.get("coherence", 0.0))),
        ))
    if not contexts:
        raise ValueError("The STRIDE result contains no usable lane regions")
    return contexts, data
