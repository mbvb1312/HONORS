"""Muthu tracking/counting with selectable speed and classification strategies."""
import math
from collections import OrderedDict

import numpy as np


class HybridTracker:
    def __init__(self, lane, max_disappeared=5, max_distance=60,
                 pixels_per_meter=15.0, speed_backend="jaisuriya",
                 classification_backend="jaisuriya", counting_backend="directional",
                 tracking_backend="muthu"):
        self.lane = lane
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.pixels_per_meter = pixels_per_meter
        self.speed_backend = speed_backend
        self.classification_backend = classification_backend
        self.counting_backend = counting_backend
        self.tracking_backend = tracking_backend
        self.next_id = 0
        self.objects = OrderedDict()
        self.total_count = 0

    def _register(self, detection, frame_index):
        oid = self.next_id
        self.next_id += 1
        self.objects[oid] = {
            "centroid": detection["centroid"], "previous": detection["centroid"],
            "bbox": detection["bbox"], "grid_span": detection["grid_span"],
            "missed": 0, "age": 1, "counted": False, "speed": 0.0,
            "speed_history": [], "last_speed_centroid": detection["centroid"],
            "last_speed_frame": frame_index,
            "votes": {"Car": 0.0, "Van": 0.0, "Bus": 0.0}, "label": "Unknown",
        }

    def _deregister(self, oid):
        self.objects.pop(oid, None)

    def _classify(self, track, rows, cols):
        if self.classification_backend != "jaisuriya":
            return "Vehicle"
        col_span, row_span = track["grid_span"]
        nc, nr = col_span / max(1, cols), row_span / max(1, rows)
        if nc > 0.75 or (nc > 0.55 and nr > 0.55):
            return "Bus"
        if nr > 0.45:
            return "Van"
        return "Car"

    def _update_speed(self, track, old, new, frame_index, fps, grid_h):
        distance = math.dist(old, new)
        if self.speed_backend == "muthu":
            instant = distance / max(self.pixels_per_meter, 1e-6) * fps * 3.6
            track["speed"] = 0.3 * instant + 0.7 * track["speed"]
            return
        anchor = track["last_speed_centroid"]
        accumulated = math.dist(anchor, new)
        if accumulated < max(3.0, 3 * grid_h):
            return
        elapsed = (frame_index - track["last_speed_frame"]) / max(fps, 1e-6)
        if elapsed > 0:
            speed = accumulated / max(self.pixels_per_meter, 1e-6) / elapsed * 3.6
            track["speed_history"].append(speed)
            track["speed_history"] = track["speed_history"][-15:]
            track["speed"] = float(np.mean(track["speed_history"]))
        track["last_speed_centroid"] = new
        track["last_speed_frame"] = frame_index

    def _signed_position(self, point):
        cx = self.lane.bbox[0] + self.lane.bbox[2] / 2
        cy = self.lane.bbox[1] + self.lane.bbox[3] / 2
        dx, dy = self.lane.direction_vector
        return (point[0] - cx) * dx + (point[1] - cy) * dy

    def _check_count(self, track):
        if track["counted"]:
            return
        if self.counting_backend == "muthu":
            line_y = self.lane.bbox[1] + self.lane.bbox[3] / 2
            crossed = (track["previous"][1] - line_y) * (track["centroid"][1] - line_y) <= 0
        else:
            crossed = self._signed_position(track["previous"]) < 0 <= self._signed_position(track["centroid"])
        if crossed and track["age"] >= 2:
            track["counted"] = True
            self.total_count += 1

    def update(self, components, grid_w, grid_h, roi_x, roi_y, rows, cols,
               frame_index, fps):
        detections = []
        for component in components:
            gx, gy = component["centroid"]
            r0, c0, r1, c1 = component["bbox"]
            detections.append({
                "centroid": (roi_x + gx * grid_w, roi_y + gy * grid_h),
                "bbox": (roi_x + c0 * grid_w, roi_y + r0 * grid_h,
                         max(1, (c1 - c0 + 1) * grid_w), max(1, (r1 - r0 + 1) * grid_h)),
                "grid_span": (c1 - c0 + 1, r1 - r0 + 1),
            })

        if not self.objects:
            for detection in detections:
                self._register(detection, frame_index)
            return self.objects

        object_ids = list(self.objects)
        old_points = np.asarray([self.objects[k]["centroid"] for k in object_ids], dtype=float)
        new_points = np.asarray([d["centroid"] for d in detections], dtype=float)
        matched_objects, matched_detections = set(), set()
        if len(new_points):
            distances = np.linalg.norm(old_points[:, None, :] - new_points[None, :, :], axis=2)
            if self.tracking_backend == "jaisuriya":
                pairs = []
                for col in range(len(detections)):
                    row = int(distances[:, col].argmin())
                    pairs.append((row, col))
            else:
                pairs = [(int(row), int(distances[row].argmin()))
                         for row in distances.min(axis=1).argsort()]
            for row, col in pairs:
                if row in matched_objects or col in matched_detections or distances[row, col] > self.max_distance:
                    continue
                oid, detection = object_ids[row], detections[col]
                track = self.objects[oid]
                old, new = track["centroid"], detection["centroid"]
                track.update(previous=old, centroid=new, bbox=detection["bbox"],
                             grid_span=detection["grid_span"], missed=0, age=track["age"] + 1)
                self._update_speed(track, old, new, frame_index, fps, grid_h)
                raw_label = self._classify(track, rows, cols)
                if raw_label in track["votes"]:
                    track["votes"][raw_label] += 1.0 + 0.15 * track["age"]
                    track["label"] = max(track["votes"], key=track["votes"].get)
                self._check_count(track)
                matched_objects.add(row)
                matched_detections.add(col)

        for row, oid in enumerate(object_ids):
            if row not in matched_objects:
                self.objects[oid]["missed"] += 1
                if self.objects[oid]["missed"] > self.max_disappeared:
                    self._deregister(oid)
        for col, detection in enumerate(detections):
            if col not in matched_detections:
                self._register(detection, frame_index)
        return self.objects
