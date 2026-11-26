"""
TrafficPipeline: End-to-end Classical CV Traffic Analysis Pipeline.
"""
import cv2
import numpy as np
from .scene_classifier import classify_scene, adaptive_equalize
from .background_subtractor import AdaptiveBackgroundSubtractor
from .grid_detector import GridDetector
from .tracker import CentroidTracker


class TrafficPipeline:
    """
    Processes video frames with adaptive scene handling, MOG2 background
    subtraction, grid vehicle detection, and multi-lane tracking.
    """
    def __init__(self, rois, rows=7, cols=14, pixel_threshold=100,
                 max_disappeared=5, max_distance=60, pixels_per_meter=15.0):
        self.rois = [tuple(r) for r in rois]
        self.rows = rows
        self.cols = cols

        self.bg_subtractors = [
            AdaptiveBackgroundSubtractor() for _ in self.rois
        ]
        self.detectors = [
            GridDetector(rows=rows, cols=cols, pixel_threshold=pixel_threshold)
            for _ in self.rois
        ]
        self.trackers = [
            CentroidTracker(
                max_disappeared=max_disappeared,
                max_distance=max_distance,
                pixels_per_meter=pixels_per_meter
            )
            for _ in self.rois
        ]

    def process_frame(self, frame, current_fps=25.0):
        """
        Process a single BGR frame.

        Returns:
            dict containing scene info, per-ROI matrices, components, and tracking results.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lighting, is_foggy, brightness, fog_idx = classify_scene(gray)

        results = []
        for i, (rx, ry, rw, rh) in enumerate(self.rois):
            roi_bgr = frame[ry:ry+rh, rx:rx+rw]
            roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            eq_gray = adaptive_equalize(roi_gray, lighting)

            # Background Subtraction
            fg_mask = self.bg_subtractors[i].apply(eq_gray)

            # Grid Detection & NMS
            comps, matrix = self.detectors[i].detect(fg_mask)

            # Tracker update
            gw = rw // self.cols
            gh = rh // self.rows
            tracks = self.trackers[i].update(comps, gw, gh, rx, ry, current_fps)
            self.trackers[i].check_counting_line(ry, rh)

            results.append({
                'roi': (rx, ry, rw, rh),
                'gw': gw, 'gh': gh,
                'matrix': matrix,
                'components': comps,
                'tracks': tracks,
                'speeds': dict(self.trackers[i].speeds),
                'count': self.trackers[i].total_count,
            })

        return {
            'lighting': lighting,
            'is_foggy': is_foggy,
            'brightness': brightness,
            'fog_idx': fog_idx,
            'lanes': results
        }
