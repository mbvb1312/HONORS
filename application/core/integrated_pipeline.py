"""STRIDE-conditioned Muthu traffic processing pipeline."""
import time

import cv2
import numpy as np

from .background_subtractor import AdaptiveBackgroundSubtractor
from .hybrid_tracker import HybridTracker
from .lane_context import load_lane_context
from .localizers import create_localizer
from .scene_classifier import adaptive_equalize, classify_scene


COLORS = [(44, 151, 84), (38, 122, 184), (36, 159, 184), (55, 93, 171)]


class IntegratedTrafficPipeline:
    def __init__(self, stride_results, frame_shape, config):
        self.lanes, self.stride_metadata = load_lane_context(stride_results, frame_shape)
        self.rows = int(config.get("rows", 7))
        self.cols = int(config.get("cols", 14))
        self.bg = [AdaptiveBackgroundSubtractor() for _ in self.lanes]
        self.localizers = [create_localizer(
            config.get("localisation", "muthu"), rows=self.rows, cols=self.cols,
            pixel_threshold=int(config.get("pixel_threshold", 100)), min_cluster_size=2,
        ) for _ in self.lanes]
        self.trackers = [HybridTracker(
            lane,
            max_disappeared=int(config.get("max_disappeared", 5)),
            max_distance=float(config.get("max_distance", 60)),
            pixels_per_meter=float(config.get("pixels_per_meter", 15.0)),
            speed_backend=config.get("speed", "jaisuriya"),
            classification_backend=config.get("classification", "jaisuriya"),
            counting_backend=config.get("counting", "directional"),
            tracking_backend=config.get("tracking", "muthu"),
        ) for lane in self.lanes]
        self.frame_index = 0
        self.started = time.perf_counter()

    def process(self, frame, fps):
        self.frame_index += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lighting, _, _, _ = classify_scene(gray)
        overlay = frame.copy()

        for index, lane in enumerate(self.lanes):
            x, y, w, h = lane.bbox
            roi_gray = gray[y:y + h, x:x + w]
            if roi_gray.size == 0:
                continue
            equalized = adaptive_equalize(roi_gray, lighting)
            foreground = self.bg[index].apply(equalized)
            lane_mask = lane.mask[y:y + h, x:x + w]
            foreground[~lane_mask] = 0
            components, matrix = self.localizers[index].detect(foreground)
            grid_w, grid_h = max(1, w // self.cols), max(1, h // self.rows)
            tracks = self.trackers[index].update(
                components, grid_w, grid_h, x, y, self.rows, self.cols,
                self.frame_index, fps,
            )

            color = COLORS[index % len(COLORS)]
            tint = np.zeros_like(frame)
            tint[lane.mask] = color
            overlay = cv2.addWeighted(overlay, 1.0, tint, 0.13, 0)
            # The STRIDE mask conditions processing but is not outlined: exact masks can
            # have irregular edges that resemble trajectories in an operator view.
            cx, cy = int(x + w / 2), int(y + h / 2)
            dx, dy = lane.direction_vector
            cv2.arrowedLine(overlay, (cx, cy), (int(cx + dx * 55), int(cy + dy * 55)), color, 3, tipLength=0.25)
            for oid, track in tracks.items():
                if track["age"] < 4 or track["missed"]:
                    continue
                bx, by, bw, bh = map(int, track["bbox"])
                cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), color, 2)
                text = f"{track['label']}  ID {oid}  {track['speed']:.1f} km/h"
                (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
                label_y = max(47, by)
                cv2.rectangle(overlay, (bx, label_y),
                              (min(overlay.shape[1] - 1, bx + text_w + 10), label_y + 22),
                              (24, 29, 34), -1)
                cv2.putText(overlay, text, (bx + 5, label_y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.43, (248, 248, 248), 1, cv2.LINE_AA)

        elapsed = max(time.perf_counter() - self.started, 1e-6)
        throughput = self.frame_index / elapsed
        counts = "   ".join(
            f"L{i + 1} {lane.label}: {tracker.total_count}"
            for i, (lane, tracker) in enumerate(zip(self.lanes, self.trackers))
        )
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 45), (24, 29, 34), -1)
        cv2.putText(overlay, f"TRAFFIC ANALYTICS   {throughput:.1f} FPS   {counts}", (18, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 239, 242), 2, cv2.LINE_AA)
        return overlay

    def summary(self):
        return {
            "frames": self.frame_index,
            "lanes": [{
                "lane_id": lane.lane_id,
                "direction": lane.label,
                "direction_angle": lane.direction_angle,
                "count": tracker.total_count,
            } for lane, tracker in zip(self.lanes, self.trackers)],
        }
