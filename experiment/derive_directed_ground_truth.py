"""Derive directed lane-flow references from official UA-DETRAC tracks."""

from __future__ import annotations

from collections import defaultdict
import argparse
import glob
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from evaluate_all import GT_DIR, load_ground_truth


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT.parent / "archive (1)"
OUTPUT_DIR = ROOT / "derived_directions"


def circular_distance(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def annotation_xml(scene: str) -> Path:
    candidates = list(DATASET_ROOT.glob(f"**/{scene}.xml"))
    if not candidates:
        raise FileNotFoundError(f"No official XML annotation for {scene}")
    if len(candidates) > 1:
        candidates.sort(key=lambda path: len(path.parts))
    return candidates[0]


def load_tracks(path: Path) -> dict[int, list[tuple[int, float, float]]]:
    tracks = defaultdict(list)
    root = ET.parse(path).getroot()
    for frame in root.findall("frame"):
        frame_number = int(frame.attrib["num"])
        target_list = frame.find("target_list")
        if target_list is None:
            continue
        for target in target_list.findall("target"):
            box = target.find("box")
            if box is None:
                continue
            left = float(box.attrib["left"])
            top = float(box.attrib["top"])
            width = float(box.attrib["width"])
            height = float(box.attrib["height"])
            ground_x = left + 0.5 * width
            ground_y = top + height
            tracks[int(target.attrib["id"])].append(
                (frame_number, ground_x, ground_y)
            )
    return tracks


def lane_for_point(
    point: tuple[float, float], polygons: dict[int, np.ndarray]
) -> int | None:
    containing = [
        lane_id
        for lane_id, polygon in polygons.items()
        if cv2.pointPolygonTest(
            polygon.astype(np.float32), point, False
        ) >= 0
    ]
    return containing[0] if len(containing) == 1 else None


def contiguous_groups(items):
    group = []
    previous_frame = None
    previous_lane = None
    for frame, x, y, lane_id in items:
        continuous = (
            previous_frame is not None
            and frame - previous_frame <= 2
            and lane_id == previous_lane
        )
        if group and not continuous:
            yield group
            group = []
        if lane_id is not None:
            group.append((frame, x, y, lane_id))
        previous_frame = frame
        previous_lane = lane_id
    if group:
        yield group


def robust_group_vector(group):
    if len(group) < 5 or group[-1][0] - group[0][0] < 4:
        return None
    edge_count = max(2, int(math.ceil(0.20 * len(group))))
    start = np.median(
        np.asarray([(item[1], item[2]) for item in group[:edge_count]]),
        axis=0,
    )
    end = np.median(
        np.asarray([(item[1], item[2]) for item in group[-edge_count:]]),
        axis=0,
    )
    dx, dy = (end - start).tolist()
    displacement = float(np.hypot(dx, dy))
    if displacement < 2.0:
        return None
    return dx, dy, displacement, group[-1][0] - group[0][0]


def derive_scene(scene: str) -> dict:
    gt = load_ground_truth(os.path.join(GT_DIR, f"{scene}.json"))
    polygons = gt["lanes"]
    tracks = load_tracks(annotation_xml(scene))
    lane_vectors = defaultdict(list)
    ambiguous_points = 0

    for track_id, points in tracks.items():
        assigned = []
        for frame, x, y in sorted(points):
            lane_id = lane_for_point((x, y), polygons)
            if lane_id is None:
                ambiguous_points += 1
            assigned.append((frame, x, y, lane_id))
        for group in contiguous_groups(assigned):
            vector = robust_group_vector(group)
            if vector is None:
                continue
            dx, dy, displacement, frame_span = vector
            lane_vectors[group[0][3]].append(
                {
                    "track_id": track_id,
                    "dx": dx,
                    "dy": dy,
                    "displacement": displacement,
                    "frame_span": frame_span,
                }
            )

    derived = {}
    for lane_id in sorted(polygons):
        vectors = lane_vectors.get(lane_id, [])
        if not vectors:
            derived[str(lane_id)] = {
                "angle_deg": None,
                "track_segments": 0,
                "resultant_length": None,
            }
            continue
        angles = np.asarray(
            [math.atan2(item["dy"], item["dx"]) for item in vectors]
        )
        weights = np.asarray(
            [min(item["displacement"], 150.0) for item in vectors]
        )
        x = float(np.sum(weights * np.cos(angles)))
        y = float(np.sum(weights * np.sin(angles)))
        weight_sum = float(weights.sum())
        angle = math.degrees(math.atan2(y, x)) % 360.0
        resultant = float(np.hypot(x, y) / max(weight_sum, 1e-10))

        label_line = gt["directions"].get(lane_id)
        line_comparison = None
        if label_line is not None:
            a, b = label_line
            label_angle = math.degrees(
                math.atan2(b[1] - a[1], b[0] - a[0])
            ) % 360.0
            line_comparison = {
                "labelme_a_to_b_angle_deg": round(label_angle, 3),
                "direct_error_deg": round(
                    circular_distance(angle, label_angle), 3
                ),
                "flipped_error_deg": round(
                    circular_distance(angle, (label_angle + 180.0) % 360.0),
                    3,
                ),
            }

        derived[str(lane_id)] = {
            "angle_deg": round(angle, 3),
            "track_segments": len(vectors),
            "resultant_length": round(resultant, 4),
            "line_comparison": line_comparison,
        }

    return {
        "scene": scene,
        "source": "official UA-DETRAC tracked bounding boxes",
        "method": (
            "robust first-to-last bottom-centre displacement for contiguous "
            "track segments uniquely contained by each annotated lane polygon"
        ),
        "xml_path": str(annotation_xml(scene)),
        "track_count": len(tracks),
        "ambiguous_or_outside_track_points": ambiguous_points,
        "lanes": derived,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene")
    args = parser.parse_args()
    scenes = (
        [args.scene]
        if args.scene
        else sorted(
            Path(path).stem
            for path in glob.glob(os.path.join(GT_DIR, "*.json"))
        )
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in scenes:
        payload = derive_scene(scene)
        output = OUTPUT_DIR / f"{scene}.json"
        with output.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        valid = [
            lane
            for lane in payload["lanes"].values()
            if lane["angle_deg"] is not None
        ]
        summary.append(
            {
                "scene": scene,
                "derived_lanes": len(valid),
                "annotated_lanes": len(payload["lanes"]),
                "median_resultant_length": (
                    float(
                        np.median(
                            [lane["resultant_length"] for lane in valid]
                        )
                    )
                    if valid else None
                ),
            }
        )
        print(
            f"{scene}: directed references for "
            f"{len(valid)}/{len(payload['lanes'])} lanes"
        )
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
