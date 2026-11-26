"""
Centroid Tracker, Speed Estimator, and Counting Tripwire.
"""
import math
from collections import OrderedDict
import numpy as np


class CentroidTracker:
    """
    Multi-object tracking using centroid distance assignment with EMA speed estimation.
    """
    def __init__(self, max_disappeared=5, max_distance=60, pixels_per_meter=15.0,
                 speed_alpha=0.3, assumed_fps=25.0):
        self.next_id = 0
        self.objects = OrderedDict()        # id -> (px, py)
        self.disappeared = {}               # id -> int
        self.speeds = {}                    # id -> float km/h
        self.prev_centroids = {}            # id -> (px, py)
        self.counted = set()                # set of IDs that crossed counting line
        self.total_count = 0

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.pixels_per_meter = pixels_per_meter
        self.speed_alpha = speed_alpha
        self.assumed_fps = assumed_fps

    def register(self, centroid):
        oid = self.next_id
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.speeds[oid] = 0.0
        self.prev_centroids[oid] = centroid
        self.next_id += 1
        return oid

    def deregister(self, oid):
        if oid in self.objects:
            del self.objects[oid]
        if oid in self.disappeared:
            del self.disappeared[oid]
        if oid in self.speeds:
            del self.speeds[oid]
        if oid in self.prev_centroids:
            del self.prev_centroids[oid]

    def reset(self):
        self.objects.clear()
        self.disappeared.clear()
        self.speeds.clear()
        self.prev_centroids.clear()
        self.counted.clear()
        self.total_count = 0

    def update(self, components, grid_w, grid_h, roi_x, roi_y, current_fps=None):
        """
        Update tracking state given detected grid components.
        """
        fps = current_fps if (current_fps and current_fps > 1) else self.assumed_fps

        # Convert grid components to pixel centroid coordinates
        input_centroids = []
        for comp in components:
            cx_grid, cy_grid = comp['centroid']
            px = roi_x + cx_grid * grid_w
            py = roi_y + cy_grid * grid_h
            input_centroids.append((px, py))

        # Handle empty detections
        if len(input_centroids) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        input_arr = np.array(input_centroids, dtype=np.float32)

        # Register if no existing tracks
        if len(self.objects) == 0:
            for c in input_arr:
                self.register(tuple(c))
            return self.objects

        # Distance matrix
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()), dtype=np.float32)

        diff = object_centroids[:, np.newaxis, :] - input_arr[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if dist_matrix[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            new_centroid = tuple(input_arr[col])
            old_centroid = self.objects[oid]

            # Speed estimation (pixels to km/h)
            dx = new_centroid[0] - old_centroid[0]
            dy = new_centroid[1] - old_centroid[1]
            pixel_dist = math.hypot(dx, dy)
            inst_speed = (pixel_dist / self.pixels_per_meter) * fps * 3.6

            prev_speed = self.speeds.get(oid, 0.0)
            smoothed_speed = self.speed_alpha * inst_speed + (1 - self.speed_alpha) * prev_speed

            self.prev_centroids[oid] = old_centroid
            self.objects[oid] = new_centroid
            self.speeds[oid] = smoothed_speed
            self.disappeared[oid] = 0

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(len(object_ids))) - used_rows
        for row in unused_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        unused_cols = set(range(len(input_centroids))) - used_cols
        for col in unused_cols:
            self.register(tuple(input_arr[col]))

        return self.objects

    def check_counting_line(self, roi_y, roi_h, frac=0.5):
        """Check if any tracked vehicle crossed the counting line."""
        line_y = roi_y + roi_h * frac
        for oid, (cx, cy) in self.objects.items():
            if oid in self.counted:
                continue
            prev = self.prev_centroids.get(oid)
            if prev is not None:
                _, prev_y = prev
                if (prev_y < line_y <= cy) or (prev_y > line_y >= cy):
                    self.counted.add(oid)
                    self.total_count += 1
        return self.total_count


class SpeedEstimator:
    """Helper class for speed calculation and unit conversion."""
    @staticmethod
    def calculate_kmh(pixel_distance, fps, pixels_per_meter=15.0):
        if pixels_per_meter <= 0 or fps <= 0:
            return 0.0
        meters = pixel_distance / pixels_per_meter
        return meters * fps * 3.6
