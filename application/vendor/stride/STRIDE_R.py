"""
STRIDE-R: Direction-Layered Motion Inference with Evidence-Aware Reliability.

This experimental successor keeps direction inference as the primary task and
treats lane regions and lane count as derived outputs.

Research components:

1. Local multi-directional evidence
   Short bottom-centre vehicle displacements are accumulated in circular
   direction channels. Intersecting flows can occupy the same image location
   without being averaged into one vector.

2. Evidence-conditioned temporal consensus
   Reliability windows contain a fixed number of valid displacement segments,
   rather than a fixed amount of video time. A quiet period is treated as
   missing evidence, not as evidence that no lane exists.

This file is separate from STRIDE.py so the baseline and historical results
are not overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import gzip
import json
import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label

try:
    from .STRIDE import STRIDEDetector
except ImportError:
    from STRIDE import STRIDEDetector


def circular_distance_deg(a: float, b: float) -> float:
    """Smallest absolute distance between two directed angles."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass
class EvidenceSnapshot:
    """Compressed evidence retained for temporal-consensus measurement."""

    segment_count: int
    support_mask: np.ndarray
    direction_histogram: np.ndarray
    direction_support_packed: np.ndarray
    support_shape: Tuple[int, int]

    def direction_support(self, bins: Sequence[int]) -> np.ndarray:
        """Unpack and combine only the requested direction channels."""
        pixel_count = self.support_shape[0] * self.support_shape[1]
        selected = self.direction_support_packed[list(bins)]
        unpacked = np.unpackbits(selected, axis=1, count=pixel_count)
        combined = np.any(unpacked.astype(bool), axis=0)
        return combined.reshape(self.support_shape)


class DirectionalEvidenceField:
    """Memory-bounded grid of direction-specific trajectory evidence."""

    def __init__(
        self,
        width: int,
        height: int,
        scale: float = 0.5,
        direction_bins: int = 12,
        relative_speed_scale: float = 0.025,
        swept_width_fraction: float = 0.65,
    ):
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0, 1]")
        if direction_bins < 4:
            raise ValueError("direction_bins must be at least 4")

        self.full_width = int(width)
        self.full_height = int(height)
        self.scale = float(scale)
        self.width = max(1, int(round(width * scale)))
        self.height = max(1, int(round(height * scale)))
        self.direction_bins = int(direction_bins)
        self.relative_speed_scale = float(relative_speed_scale)
        self.swept_width_fraction = float(swept_width_fraction)
        self.bin_angles = np.linspace(
            0.0, 2.0 * np.pi, self.direction_bins, endpoint=False
        )
        self.evidence = np.zeros(
            (self.direction_bins, self.height, self.width), dtype=np.float32
        )
        self.segment_count = 0
        self.total_weight = 0.0

    def reset(self) -> None:
        self.evidence.fill(0)
        self.segment_count = 0
        self.total_weight = 0.0

    @staticmethod
    def _ground_point(box: Sequence[float]) -> Tuple[float, float]:
        return (0.5 * (box[0] + box[2]), box[3])

    def add_match(
        self,
        previous: Sequence[float],
        current: Sequence[float],
        frame_interval: int = 1,
    ) -> bool:
        """
        Add one matched displacement using the vehicle-road contact point.

        Direction is quantized softly into the two closest circular bins.
        Speed is normalized by vehicle height and frame interval to reduce
        resolution, frame-skip, and perspective sensitivity.
        """
        px, py = self._ground_point(previous)
        cx, cy = self._ground_point(current)
        dx, dy = cx - px, cy - py
        speed = float(np.hypot(dx, dy))
        if speed < 0.75:
            return False

        vehicle_height = max(
            1.0,
            0.5 * ((previous[3] - previous[1]) + (current[3] - current[1])),
        )
        relative_speed = speed / max(1, frame_interval) / vehicle_height
        speed_weight = math.tanh(relative_speed / self.relative_speed_scale)
        confidence = 0.5 * (float(previous[4]) + float(current[4]))
        weight = confidence * speed_weight
        if weight <= 1e-6:
            return False

        angle = math.atan2(dy, dx) % (2.0 * math.pi)
        bin_position = angle / (2.0 * math.pi) * self.direction_bins
        lower = int(math.floor(bin_position)) % self.direction_bins
        upper = (lower + 1) % self.direction_bins
        upper_weight = bin_position - math.floor(bin_position)
        lower_weight = 1.0 - upper_weight

        p0 = (
            int(np.clip(round(px * self.scale), 0, self.width - 1)),
            int(np.clip(round(py * self.scale), 0, self.height - 1)),
        )
        p1 = (
            int(np.clip(round(cx * self.scale), 0, self.width - 1)),
            int(np.clip(round(cy * self.scale), 0, self.height - 1)),
        )
        average_width = 0.5 * (
            (previous[2] - previous[0]) + (current[2] - current[0])
        )
        thickness = max(
            1,
            int(
                round(
                    average_width
                    * self.scale
                    * self.swept_width_fraction
                )
            ),
        )

        self._add_segment(lower, p0, p1, thickness, weight * lower_weight)
        if upper_weight > 1e-6:
            self._add_segment(upper, p0, p1, thickness, weight * upper_weight)

        self.segment_count += 1
        self.total_weight += weight
        return True

    def _add_segment(
        self,
        direction_bin: int,
        p0: Tuple[int, int],
        p1: Tuple[int, int],
        thickness: int,
        weight: float,
    ) -> None:
        """Add rather than overwrite a line by drawing into a small ROI."""
        radius = thickness + 2
        x0 = max(0, min(p0[0], p1[0]) - radius)
        y0 = max(0, min(p0[1], p1[1]) - radius)
        x1 = min(self.width, max(p0[0], p1[0]) + radius + 1)
        y1 = min(self.height, max(p0[1], p1[1]) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return

        footprint = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        local_p0 = (p0[0] - x0, p0[1] - y0)
        local_p1 = (p1[0] - x0, p1[1] - y0)
        cv2.line(
            footprint,
            local_p0,
            local_p1,
            color=float(weight),
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
        self.evidence[direction_bin, y0:y1, x0:x1] += footprint

    def smoothed(self, sigma: float) -> np.ndarray:
        return gaussian_filter(
            self.evidence, sigma=(0.0, float(sigma), float(sigma))
        )

    def snapshot(self, sigma: float) -> EvidenceSnapshot:
        """Compress one valid evidence batch for later consensus analysis."""
        flow = self.smoothed(sigma)
        total = flow.sum(axis=0)
        direction_support = np.zeros_like(flow, dtype=bool)
        if total.max() <= 0:
            support = np.zeros_like(total, dtype=np.uint8)
        else:
            positive = total[total > 0]
            adaptive = float(np.percentile(positive, 60)) if positive.size else 0.0
            threshold = max(0.08 * float(total.max()), 0.5 * adaptive)
            support = (total >= threshold).astype(np.uint8)
            dilation_size = max(3, int(round(4.0 * sigma)) | 1)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (dilation_size, dilation_size)
            )
            support = cv2.dilate(support, kernel)
            for direction_bin in range(self.direction_bins):
                channel = flow[direction_bin]
                positive_channel = channel[channel > 0]
                if positive_channel.size == 0:
                    continue
                channel_threshold = max(
                    0.10 * float(channel.max()),
                    0.60 * float(np.percentile(positive_channel, 65)),
                )
                channel_mask = (channel >= channel_threshold).astype(np.uint8)
                direction_support[direction_bin] = cv2.dilate(
                    channel_mask, kernel
                ).astype(bool)

        histogram = flow.sum(axis=(1, 2)).astype(np.float64)
        if histogram.sum() > 0:
            histogram /= histogram.sum()
        packed = np.packbits(
            direction_support.reshape(self.direction_bins, -1), axis=1
        )
        return EvidenceSnapshot(
            self.segment_count,
            support,
            histogram,
            packed,
            (self.height, self.width),
        )


class STRIDERDetector(STRIDEDetector):
    """
    STRIDE-R detector with a STRIDE-compatible process/output interface.

    Thresholds are provisional. Select them on a validation subset and freeze
    them before reporting test results.
    """

    def __init__(
        self,
        video_path: str,
        model_path: str | None = None,
        mode: str = "offline",
        evidence_scale: float = 0.5,
        direction_bins: int = 12,
        window_target_segments: int = 250,
        window_min_segments: int = 80,
        max_consensus_windows: int = 6,
        swept_width_fraction: float = 0.65,
        min_direction_purity: float = 0.60,
        min_temporal_persistence: float = 0.25,
        use_persistence_filter: bool = True,
        variant_name: str = "STRIDE_R_FULL",
        enable_detection_cache: bool = True,
    ):
        super().__init__(video_path, model_path=model_path, mode=mode)
        if mode != "offline":
            raise ValueError("STRIDE-R currently supports offline evaluation only")

        self.flow_field = DirectionalEvidenceField(
            self.W,
            self.H,
            evidence_scale,
            direction_bins,
            swept_width_fraction=swept_width_fraction,
        )
        self.window_field = DirectionalEvidenceField(
            self.W,
            self.H,
            evidence_scale,
            direction_bins,
            swept_width_fraction=swept_width_fraction,
        )
        self.variant_name = str(variant_name)
        self.direction_bins = direction_bins
        self.window_target_segments = int(window_target_segments)
        self.window_min_segments = int(window_min_segments)
        self.max_consensus_windows = int(max_consensus_windows)
        self.window_snapshots: List[EvidenceSnapshot] = []
        self.completed_window_count = 0
        self._window_rng = np.random.default_rng(0)
        self.flow_sigma = max(
            1.2, 0.0075 * np.hypot(self.flow_field.width, self.flow_field.height)
        )
        self.direction_peak_fraction = 0.08
        self.direction_merge_degrees = 25.0
        self.min_direction_purity = float(min_direction_purity)
        self.min_temporal_persistence = float(min_temporal_persistence)
        self.use_persistence_filter = bool(use_persistence_filter)
        self.reliability_threshold = 0.50
        self._partial_window_finalized = False
        self._lane_masks: Dict[int, np.ndarray] = {}
        self._detection_cache_enabled = bool(enable_detection_cache)
        self._detection_cache_cursor = 0
        self._detection_cache_dirty = False
        self._detection_cache_boxes: List[List[Tuple[float, ...]]] = []
        self._detection_cache_path = self._build_detection_cache_path()
        self._load_detection_cache()
        self._cache_was_complete = bool(self._detection_cache_boxes)
        self._yolo_runtime_seconds = 0.0

        # The base arrays encode one mean direction and are not used here.
        self.density_map = None
        self.dir_Z_real = None
        self.dir_Z_imag = None
        self.dir_N = None
        self.dir_x_map = None
        self.dir_y_map = None
        self.dir_count_map = None

        print(
            "[STRIDE-R] "
            f"grid={self.flow_field.width}x{self.flow_field.height}, "
            f"direction_bins={direction_bins}, "
            f"window_target={self.window_target_segments} segments"
        )

    def _build_detection_cache_path(self) -> str:
        cache_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "detection_cache")
        )
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        if "%" in video_name:
            video_name = os.path.basename(os.path.dirname(self.video_path))
        elif video_name.startswith("_temp_"):
            video_name = video_name[len("_temp_"):]
        filename = (
            f"{video_name}_{self.W}x{self.H}_{self.total_frames}f_"
            f"skip{self.frame_skip}_yolov8n.json.gz"
        )
        return os.path.join(cache_dir, filename)

    def _load_detection_cache(self) -> None:
        if not self._detection_cache_enabled:
            return
        expected_calls = (
            self.total_frames + self.frame_skip - 1
        ) // self.frame_skip
        if not os.path.isfile(self._detection_cache_path):
            return
        try:
            with gzip.open(
                self._detection_cache_path, "rt", encoding="utf-8"
            ) as handle:
                payload = json.load(handle)
            valid = (
                payload.get("version") == 1
                and payload.get("width") == self.W
                and payload.get("height") == self.H
                and payload.get("total_frames") == self.total_frames
                and payload.get("frame_skip") == self.frame_skip
                and len(payload.get("detections", [])) == expected_calls
            )
            if valid:
                self._detection_cache_boxes = payload["detections"]
                print(
                    "[STRIDE-R] Loaded detection cache: "
                    f"{self._detection_cache_path}"
                )
        except (OSError, ValueError, TypeError) as error:
            print(f"[STRIDE-R] Ignoring invalid detection cache: {error}")

    def _save_detection_cache(self) -> None:
        if not self._detection_cache_enabled or not self._detection_cache_dirty:
            return
        expected_calls = (
            self.total_frames + self.frame_skip - 1
        ) // self.frame_skip
        if len(self._detection_cache_boxes) != expected_calls:
            return
        os.makedirs(os.path.dirname(self._detection_cache_path), exist_ok=True)
        payload = {
            "version": 1,
            "width": self.W,
            "height": self.H,
            "total_frames": self.total_frames,
            "frame_skip": self.frame_skip,
            "detector": "yolov8n_conf0.25_imgsz640_vehicle_classes_2_3_5_7",
            "detections": self._detection_cache_boxes,
        }
        with gzip.open(
            self._detection_cache_path, "wt", encoding="utf-8"
        ) as handle:
            json.dump(payload, handle, separators=(",", ":"))
        print(f"[STRIDE-R] Saved detection cache: {self._detection_cache_path}")

    def _detect(self, frame):
        cache_index = self._detection_cache_cursor
        self._detection_cache_cursor += 1
        if cache_index < len(self._detection_cache_boxes):
            return [
                tuple(float(value) for value in box)
                for box in self._detection_cache_boxes[cache_index]
            ]
        started = time.perf_counter()
        boxes = STRIDEDetector._detect(self, frame)
        self._yolo_runtime_seconds += time.perf_counter() - started
        self._detection_cache_boxes.append(
            [[float(value) for value in box] for box in boxes]
        )
        self._detection_cache_dirty = True
        return boxes

    def process(self):
        started = time.perf_counter()
        if self._cache_was_complete:
            results = self._replay_detection_cache()
        else:
            results = super().process()
        elapsed = time.perf_counter() - started
        frame_counts = [
            len(boxes) for boxes in self._detection_cache_boxes
        ]
        results["runtime"] = {
            "end_to_end_seconds": round(elapsed, 4),
            "processed_fps": round(
                self.total_frames / max(elapsed, 1e-10), 3
            ),
            "yolo_seconds": round(self._yolo_runtime_seconds, 4),
            "detection_cache_hit": self._cache_was_complete,
        }
        results["traffic_evidence"] = {
            "mean_detections_per_processed_frame": round(
                float(np.mean(frame_counts)), 4
            ) if frame_counts else 0.0,
            "max_detections_per_processed_frame": (
                int(max(frame_counts)) if frame_counts else 0
            ),
            "processed_detection_frames": len(frame_counts),
            "valid_displacements": self.displacement_count,
        }
        self._save_detection_cache()
        return results

    def _replay_detection_cache(self) -> dict:
        """Reproduce processing from cached boxes without decoding every frame."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self.cap.read()
        if ok:
            self.first_frame = frame.copy()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, self.total_frames - 1))
        ok, frame = self.cap.read()
        if ok:
            self.last_frame = frame.copy()

        print(
            "[STRIDE-R] Replaying "
            f"{len(self._detection_cache_boxes)} cached detection frames"
        )
        for processed_index in range(len(self._detection_cache_boxes)):
            self._apply_temporal_decay()
            boxes = self._detect(None)
            self._paint_density(boxes)
            matches = self.matcher.match(boxes)
            self._paint_direction(matches)
            if (processed_index + 1) % 250 == 0:
                print(
                    "[STRIDE-R] Cached frame "
                    f"{processed_index + 1}/{len(self._detection_cache_boxes)}"
                )
        self.cap.release()
        print(
            f"[STRIDE-R] Finished replay. "
            f"{self.displacement_count} displacements."
        )
        return self._extract_lanes()

    def _apply_temporal_decay(self) -> None:
        """Offline STRIDE-R retains accumulated directional evidence."""

    def _paint_density(self, boxes: Sequence[Sequence[float]]) -> None:
        """Static detections are intentionally excluded from road evidence."""

    def _paint_direction(self, matches) -> None:
        for previous, current in matches:
            accepted = self.flow_field.add_match(
                previous, current, frame_interval=self.frame_skip
            )
            if not accepted:
                continue

            self.window_field.add_match(
                previous, current, frame_interval=self.frame_skip
            )
            if self.window_field.segment_count >= self.window_target_segments:
                self._finalize_evidence_window(force=False)

            self.displacement_count += 1

    def _finalize_evidence_window(self, force: bool) -> None:
        count = self.window_field.segment_count
        minimum = self.window_min_segments if force else self.window_target_segments
        if count < minimum:
            return
        snapshot = self.window_field.snapshot(self.flow_sigma)
        self.completed_window_count += 1
        if len(self.window_snapshots) < self.max_consensus_windows:
            self.window_snapshots.append(snapshot)
        else:
            replacement = int(
                self._window_rng.integers(0, self.completed_window_count)
            )
            if replacement < self.max_consensus_windows:
                self.window_snapshots[replacement] = snapshot
        self.window_field.reset()

    @staticmethod
    def _histogram_similarity(p: np.ndarray, q: np.ndarray) -> float:
        """Jensen-Shannon similarity in [0, 1]."""
        eps = 1e-12
        p = np.asarray(p, dtype=np.float64) + eps
        q = np.asarray(q, dtype=np.float64) + eps
        p /= p.sum()
        q /= q.sum()
        midpoint = 0.5 * (p + q)
        js = 0.5 * np.sum(p * np.log2(p / midpoint))
        js += 0.5 * np.sum(q * np.log2(q / midpoint))
        return float(np.clip(1.0 - math.sqrt(max(0.0, js)), 0.0, 1.0))

    def _temporal_consensus(self) -> dict:
        windows = self.window_snapshots
        if len(windows) < 2:
            return {
                "status": "insufficient_evidence",
                "score": 0.0,
                "valid_windows": len(windows),
                "pair_count": 0,
                "spatial_consensus": None,
                "direction_consensus": None,
            }

        spatial_scores = []
        direction_scores = []
        for i in range(len(windows)):
            for j in range(i + 1, len(windows)):
                a = windows[i].support_mask.astype(bool)
                b = windows[j].support_mask.astype(bool)
                union = np.logical_or(a, b).sum()
                intersection = np.logical_and(a, b).sum()
                spatial_scores.append(
                    float(intersection / union) if union else 0.0
                )
                direction_scores.append(
                    self._histogram_similarity(
                        windows[i].direction_histogram,
                        windows[j].direction_histogram,
                    )
                )

        spatial = float(np.mean(spatial_scores))
        directional = float(np.mean(direction_scores))
        score = 0.45 * spatial + 0.55 * directional
        status = "reliable" if score >= self.reliability_threshold else "unstable"
        return {
            "status": status,
            "score": round(score, 4),
            "valid_windows": len(windows),
            "pair_count": len(spatial_scores),
            "spatial_consensus": round(spatial, 4),
            "direction_consensus": round(directional, 4),
            "segments_per_window": [w.segment_count for w in windows],
        }

    def _find_direction_peaks(self, histogram: np.ndarray) -> List[int]:
        """Find well-separated peaks in a circular direction histogram."""
        if histogram.max() <= 0:
            return []
        smooth = (
            0.25 * np.roll(histogram, 1)
            + 0.50 * histogram
            + 0.25 * np.roll(histogram, -1)
        )
        candidates = [
            i
            for i in range(self.direction_bins)
            if smooth[i] >= smooth[(i - 1) % self.direction_bins]
            and smooth[i] >= smooth[(i + 1) % self.direction_bins]
            and smooth[i] >= self.direction_peak_fraction * smooth.max()
        ]
        candidates.sort(key=lambda i: smooth[i], reverse=True)

        selected: List[int] = []
        for candidate in candidates:
            if all(
                min(
                    abs(candidate - existing),
                    self.direction_bins - abs(candidate - existing),
                )
                >= 2
                for existing in selected
            ):
                selected.append(candidate)
            if len(selected) == 6:
                break
        return sorted(selected)

    def _direction_groups(self, flow: np.ndarray):
        histogram = flow.sum(axis=(1, 2))
        peaks = self._find_direction_peaks(histogram)
        if not peaks:
            return []

        assignments = {peak: [] for peak in peaks}
        for direction_bin in range(self.direction_bins):
            nearest = min(
                peaks,
                key=lambda peak: min(
                    abs(direction_bin - peak),
                    self.direction_bins - abs(direction_bin - peak),
                ),
            )
            assignments[nearest].append(direction_bin)

        groups = []
        for peak, bins in assignments.items():
            group_map = flow[bins].sum(axis=0)
            weights = histogram[bins]
            angles = self.flow_field.bin_angles[bins]
            x = float(np.sum(weights * np.cos(angles)))
            y = float(np.sum(weights * np.sin(angles)))
            angle = math.degrees(math.atan2(y, x)) % 360.0
            groups.append((angle, group_map, bins))
        return groups

    def _candidate_persistence(
        self, component: np.ndarray, direction_angle: float
    ) -> Tuple[float, float]:
        """
        Measure whether a flow region reappears in independent evidence batches.

        The nearest circular channel and its two neighbours are used so that
        quantization near a bin boundary does not create false instability.
        """
        if not self.window_snapshots or not component.any():
            return 0.0, 0.0

        bin_width = 360.0 / self.direction_bins
        centre = int(round(direction_angle / bin_width)) % self.direction_bins
        bins = [
            (centre - 1) % self.direction_bins,
            centre,
            (centre + 1) % self.direction_bins,
        ]
        overlap_fractions = []
        for snapshot in self.window_snapshots:
            support = snapshot.direction_support(bins)
            overlap = np.logical_and(component, support).sum()
            overlap_fractions.append(float(overlap / component.sum()))

        persistence = float(
            np.mean(np.asarray(overlap_fractions) >= 0.10)
        )
        mean_overlap = float(np.mean(overlap_fractions))
        return persistence, mean_overlap

    @staticmethod
    def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        return float(np.logical_and(a, b).sum() / union)

    def _consolidate_candidates(self, candidates: List[dict]) -> List[dict]:
        """
        Merge overlapping duplicate regions only when directions agree.

        Differently directed regions can overlap at crossings. Conservative
        merging avoids collapsing adjacent real lanes.
        """
        merged: List[dict] = []
        ordered = sorted(
            candidates, key=lambda item: item["evidence"], reverse=True
        )
        for candidate in ordered:
            destination = None
            for existing in merged:
                angle_close = (
                    circular_distance_deg(
                        candidate["direction_angle"], existing["direction_angle"]
                    )
                    <= self.direction_merge_degrees
                )
                intersection = np.logical_and(
                    candidate["mask"], existing["mask"]
                ).sum()
                containment = intersection / max(
                    1, min(candidate["mask"].sum(), existing["mask"].sum())
                )
                if angle_close and (
                    self._mask_iou(candidate["mask"], existing["mask"]) >= 0.25
                    or containment >= 0.55
                ):
                    destination = existing
                    break

            if destination is None:
                merged.append(candidate)
                continue

            total_evidence = destination["evidence"] + candidate["evidence"]
            a = math.radians(destination["direction_angle"])
            b = math.radians(candidate["direction_angle"])
            x = (
                destination["evidence"] * math.cos(a)
                + candidate["evidence"] * math.cos(b)
            )
            y = (
                destination["evidence"] * math.sin(a)
                + candidate["evidence"] * math.sin(b)
            )
            destination["direction_angle"] = math.degrees(math.atan2(y, x)) % 360.0
            destination["mask"] = np.logical_or(
                destination["mask"], candidate["mask"]
            )
            destination["evidence"] = total_evidence
            destination["direction_purity"] = max(
                destination["direction_purity"], candidate["direction_purity"]
            )
            destination["temporal_persistence"] = max(
                destination["temporal_persistence"],
                candidate["temporal_persistence"],
            )
            destination["persistence_overlap"] = max(
                destination["persistence_overlap"],
                candidate["persistence_overlap"],
            )
        return merged

    def _extract_lanes(self) -> dict:
        if (
            not self.cap.isOpened()
            and not self._partial_window_finalized
        ):
            self._finalize_evidence_window(force=True)
            self._partial_window_finalized = True

        if self.flow_field.segment_count == 0:
            self._density_smooth = np.zeros((self.H, self.W), dtype=np.float32)
            self._coherence_map = np.zeros((self.H, self.W), dtype=np.float32)
            self._avg_dx = np.zeros((self.H, self.W), dtype=np.float32)
            self._avg_dy = np.zeros((self.H, self.W), dtype=np.float32)
            self._joint_mask = np.zeros((self.H, self.W), dtype=np.uint8)
            self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
            self._lane_masks = {}
            return {
                "method": self.variant_name,
                "lanes": [],
                "lane_count": 0,
                "error": "No valid motion evidence",
                "global_confidence": 0.0,
                "insufficient_data": True,
                "abstain": True,
                "reliability": {
                    "status": "insufficient_evidence",
                    "score": 0.0,
                    "valid_windows": 0,
                    "pair_count": 0,
                    "spatial_consensus": None,
                    "direction_consensus": None,
                },
                "total_displacements": 0,
                "video_info": {
                    "width": self.W,
                    "height": self.H,
                    "fps": self.fps,
                    "total_frames": self.total_frames,
                    "duration_s": round(self.duration, 1),
                },
            }

        flow = self.flow_field.smoothed(self.flow_sigma)
        total = flow.sum(axis=0)
        groups = self._direction_groups(flow)
        candidates: List[dict] = []

        grid_diag = float(np.hypot(self.flow_field.width, self.flow_field.height))
        close_size = max(3, int(round(0.008 * grid_diag)) | 1)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_size, close_size)
        )
        grid_min_area = max(
            20,
            int(
                self.W
                * self.H
                * self.flow_field.scale
                * self.flow_field.scale
                * 0.0015
            ),
        )

        for group_angle, group_map, bins in groups:
            if group_map.max() <= 0:
                continue
            positive = group_map[group_map > 0]
            adaptive = float(np.percentile(positive, 65)) if positive.size else 0.0
            threshold = max(0.10 * float(group_map.max()), 0.60 * adaptive)
            mask = (group_map >= threshold).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            labeled, component_count = ndimage_label(mask)
            for component_id in range(1, component_count + 1):
                component = labeled == component_id
                if component.sum() < grid_min_area:
                    continue
                full_mask = cv2.resize(
                    component.astype(np.uint8),
                    (self.W, self.H),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                group_energy = float(group_map[component].sum())
                all_energy = float(total[component].sum())
                purity = group_energy / max(all_energy, 1e-10)
                if purity < self.min_direction_purity:
                    continue
                local_histogram = flow[bins][:, component].sum(axis=1)
                local_angles = self.flow_field.bin_angles[bins]
                local_x = float(
                    np.sum(local_histogram * np.cos(local_angles))
                )
                local_y = float(
                    np.sum(local_histogram * np.sin(local_angles))
                )
                if np.hypot(local_x, local_y) > 1e-10:
                    local_angle = math.degrees(
                        math.atan2(local_y, local_x)
                    ) % 360.0
                else:
                    local_angle = float(group_angle)
                persistence, persistence_overlap = self._candidate_persistence(
                    component, local_angle
                )
                if (
                    self.use_persistence_filter
                    and len(self.window_snapshots) >= 2
                    and persistence < self.min_temporal_persistence
                ):
                    continue
                candidates.append(
                    {
                        "mask": full_mask,
                        "direction_angle": local_angle,
                        "evidence": group_energy,
                        "direction_purity": float(np.clip(purity, 0.0, 1.0)),
                        "temporal_persistence": persistence,
                        "persistence_overlap": persistence_overlap,
                    }
                )

        candidates = self._consolidate_candidates(candidates)
        candidates.sort(
            key=lambda item: float(np.where(item["mask"])[1].mean())
            if item["mask"].any()
            else 0.0
        )

        self._lane_masks = {}
        self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
        lanes = []
        for lane_id, candidate in enumerate(candidates):
            mask = candidate["mask"]
            ys, xs = np.where(mask)
            if xs.size == 0:
                continue
            angle = candidate["direction_angle"] % 360.0
            radians = math.radians(angle)
            confidence = float(candidate["direction_purity"])
            persistence = float(candidate["temporal_persistence"])
            reliability_score = 0.5 * confidence + 0.5 * persistence
            self._lane_masks[lane_id] = mask
            self._final_labeled[mask] = lane_id + 1
            lanes.append(
                {
                    "lane_id": lane_id,
                    "centroid": [float(xs.mean()), float(ys.mean())],
                    "bbox": [
                        int(xs.min()),
                        int(ys.min()),
                        int(xs.max() - xs.min() + 1),
                        int(ys.max() - ys.min() + 1),
                    ],
                    "area": int(mask.sum()),
                    "direction_angle": round(angle, 1),
                    "direction_vector": [
                        float(math.cos(radians)),
                        float(math.sin(radians)),
                    ],
                    "cardinal_direction": self._to_cardinal(angle),
                    "coherence": round(confidence, 3),
                    "confidence": round(reliability_score, 3),
                    "direction_purity": round(confidence, 3),
                    "temporal_persistence": round(persistence, 3),
                    "persistence_overlap": round(
                        float(candidate["persistence_overlap"]), 3
                    ),
                    "region_label": lane_id + 1,
                }
            )

        reliability = self._temporal_consensus()
        abstain = reliability["status"] != "reliable"

        total_norm = total / max(float(total.max()), 1e-10)
        dominant = flow.max(axis=0)
        purity_grid = dominant / np.maximum(total, 1e-10)
        vector_x = np.sum(
            flow * np.cos(self.flow_field.bin_angles)[:, None, None], axis=0
        )
        vector_y = np.sum(
            flow * np.sin(self.flow_field.bin_angles)[:, None, None], axis=0
        )
        vector_norm = np.maximum(total, 1e-10)

        self._density_smooth = cv2.resize(
            total_norm.astype(np.float32), (self.W, self.H)
        )
        self._coherence_map = cv2.resize(
            purity_grid.astype(np.float32), (self.W, self.H)
        )
        self._avg_dx = cv2.resize(
            (vector_x / vector_norm).astype(np.float32), (self.W, self.H)
        )
        self._avg_dy = cv2.resize(
            (vector_y / vector_norm).astype(np.float32), (self.W, self.H)
        )
        self._joint_mask = (self._density_smooth >= 0.08).astype(np.uint8)

        return {
            "method": self.variant_name,
            "lane_count": len(lanes),
            "lanes": lanes,
            "operational_lanes": [] if abstain else lanes,
            "total_displacements": self.displacement_count,
            "global_confidence": reliability["score"],
            "insufficient_data": reliability["status"] == "insufficient_evidence",
            "abstain": abstain,
            "reliability": reliability,
            "direction_groups": [
                {
                    "angle_deg": round(float(angle), 1),
                    "bins": [int(value) for value in bins],
                }
                for angle, _, bins in groups
            ],
            "video_info": {
                "width": self.W,
                "height": self.H,
                "fps": self.fps,
                "total_frames": self.total_frames,
                "duration_s": round(self.duration, 1),
            },
        }

    def generate_outputs(self, output_dir: str, results: dict) -> None:
        os.makedirs(output_dir, exist_ok=True)
        frame = (
            self.last_frame.copy()
            if self.last_frame is not None
            else np.zeros((self.H, self.W, 3), dtype=np.uint8)
        )
        colors = [
            (0, 220, 0),
            (255, 110, 0),
            (0, 100, 255),
            (230, 0, 230),
            (0, 220, 220),
            (220, 220, 0),
        ]

        heatmap = cv2.applyColorMap(
            (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )
        cv2.imwrite(os.path.join(output_dir, "directional_evidence.png"), heatmap)

        overlay = np.zeros_like(frame)
        for lane in results.get("lanes", []):
            mask = self._lane_masks.get(lane["lane_id"])
            if mask is not None:
                overlay[mask] = colors[lane["lane_id"] % len(colors)]
        combined = cv2.addWeighted(frame, 0.55, overlay, 0.45, 0)

        arrow_length = max(30, int(self.diag * 0.08))
        for lane in results.get("lanes", []):
            cx, cy = map(int, lane["centroid"])
            dx, dy = lane["direction_vector"]
            end = (int(cx + dx * arrow_length), int(cy + dy * arrow_length))
            color = colors[lane["lane_id"] % len(colors)]
            cv2.arrowedLine(combined, (cx, cy), end, color, 4, tipLength=0.25)
            cv2.putText(
                combined,
                f"Flow {lane['lane_id']}: {lane['direction_angle']:.0f} deg",
                (max(0, cx - 70), max(20, cy - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        reliability = results.get("reliability", {})
        status_text = (
            f"STRIDE-R | {reliability.get('status', 'unknown')} | "
            f"consensus={reliability.get('score', 0):.2f}"
        )
        cv2.putText(
            combined,
            status_text,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imwrite(os.path.join(output_dir, "combined_output.png"), combined)

        export = dict(results)
        export["timestamp"] = datetime.now().isoformat()
        export["parameters"] = {
            "evidence_scale": self.flow_field.scale,
            "direction_bins": self.direction_bins,
            "swept_width_fraction": self.flow_field.swept_width_fraction,
            "flow_sigma": self.flow_sigma,
            "min_direction_purity": self.min_direction_purity,
            "min_temporal_persistence": self.min_temporal_persistence,
            "use_persistence_filter": self.use_persistence_filter,
            "window_target_segments": self.window_target_segments,
            "window_min_segments": self.window_min_segments,
            "reliability_threshold": self.reliability_threshold,
        }
        with open(os.path.join(output_dir, "results.json"), "w") as handle:
            json.dump(export, handle, indent=2, default=str)


class STRIDERPointDetector(STRIDERDetector):
    """Ablation A1: thin ground-contact traces without purity rejection."""

    def __init__(self, video_path, model_path=None, mode="offline", **kwargs):
        kwargs.setdefault("swept_width_fraction", 0.16)
        kwargs.setdefault("min_direction_purity", 0.0)
        kwargs.setdefault("use_persistence_filter", False)
        kwargs.setdefault("variant_name", "STRIDE_R_POINT")
        super().__init__(video_path, model_path=model_path, mode=mode, **kwargs)


class STRIDERSweptDetector(STRIDERDetector):
    """Ablation A2: vehicle-width swept corridors without purity rejection."""

    def __init__(self, video_path, model_path=None, mode="offline", **kwargs):
        kwargs.setdefault("swept_width_fraction", 0.65)
        kwargs.setdefault("min_direction_purity", 0.0)
        kwargs.setdefault("use_persistence_filter", False)
        kwargs.setdefault("variant_name", "STRIDE_R_SWEPT")
        super().__init__(video_path, model_path=model_path, mode=mode, **kwargs)


class STRIDERPointPurityDetector(STRIDERDetector):
    """Factorial ablation: thin point traces with local purity filtering."""

    def __init__(self, video_path, model_path=None, mode="offline", **kwargs):
        kwargs.setdefault("swept_width_fraction", 0.16)
        kwargs.setdefault("min_direction_purity", 0.60)
        kwargs.setdefault("use_persistence_filter", False)
        kwargs.setdefault("variant_name", "STRIDE_R_POINT_PURITY")
        super().__init__(video_path, model_path=model_path, mode=mode, **kwargs)


class STRIDERPurityDetector(STRIDERDetector):
    """Ablation A3: swept corridors and purity filtering, no persistence."""

    def __init__(self, video_path, model_path=None, mode="offline", **kwargs):
        kwargs.setdefault("swept_width_fraction", 0.65)
        kwargs.setdefault("min_direction_purity", 0.60)
        kwargs.setdefault("use_persistence_filter", False)
        kwargs.setdefault("variant_name", "STRIDE_R_PURITY")
        super().__init__(video_path, model_path=model_path, mode=mode, **kwargs)


class STRIDECFPTDetector(STRIDEDetector):
    """
    Original STRIDE inference augmented with an evidence-balanced CFPT gate.

    This variant deliberately preserves STRIDE's regions and directions. CFPT
    is evaluated as an operational reliability layer rather than being allowed
    to change the underlying accuracy during its first controlled study.
    """

    def __init__(
        self,
        video_path: str,
        model_path: str | None = None,
        mode: str = "offline",
        evidence_scale: float = 0.5,
        direction_bins: int = 12,
        window_target_segments: int = 250,
        window_min_segments: int = 80,
        max_consensus_windows: int = 6,
        reliability_threshold: float = 0.50,
        enable_detection_cache: bool = True,
    ):
        super().__init__(video_path, model_path=model_path, mode=mode)
        if mode != "offline":
            raise ValueError("STRIDE-CFPT currently supports offline mode only")
        if "%" in os.path.basename(video_path):
            self.fps = 25.0
            self.duration = self.total_frames / self.fps
            self.density_thresh = 0.06 if self.duration < 60 else 0.10

        self.flow_field = DirectionalEvidenceField(
            self.W,
            self.H,
            evidence_scale,
            direction_bins,
            swept_width_fraction=0.65,
        )
        self.window_field = DirectionalEvidenceField(
            self.W,
            self.H,
            evidence_scale,
            direction_bins,
            swept_width_fraction=0.65,
        )
        self.direction_bins = int(direction_bins)
        self.window_target_segments = int(window_target_segments)
        self.window_min_segments = int(window_min_segments)
        self.max_consensus_windows = int(max_consensus_windows)
        self.window_snapshots: List[EvidenceSnapshot] = []
        self.completed_window_count = 0
        self._window_rng = np.random.default_rng(0)
        self.flow_sigma = max(
            1.2, 0.0075 * np.hypot(self.flow_field.width, self.flow_field.height)
        )
        self.reliability_threshold = float(reliability_threshold)
        self._partial_window_finalized = False

        self._detection_cache_enabled = bool(enable_detection_cache)
        self._detection_cache_cursor = 0
        self._detection_cache_dirty = False
        self._detection_cache_boxes: List[List[Tuple[float, ...]]] = []
        self._detection_cache_path = STRIDERDetector._build_detection_cache_path(
            self
        )
        STRIDERDetector._load_detection_cache(self)
        self._cache_was_complete = bool(self._detection_cache_boxes)
        self._yolo_runtime_seconds = 0.0

    _build_detection_cache_path = STRIDERDetector._build_detection_cache_path
    _load_detection_cache = STRIDERDetector._load_detection_cache
    _save_detection_cache = STRIDERDetector._save_detection_cache
    _detect = STRIDERDetector._detect
    _finalize_evidence_window = STRIDERDetector._finalize_evidence_window
    _histogram_similarity = staticmethod(
        STRIDERDetector._histogram_similarity
    )
    _temporal_consensus = STRIDERDetector._temporal_consensus
    _candidate_persistence = STRIDERDetector._candidate_persistence
    _replay_detection_cache = STRIDERDetector._replay_detection_cache

    def _paint_direction(self, matches) -> None:
        STRIDEDetector._paint_direction(self, matches)
        for previous, current in matches:
            accepted = self.flow_field.add_match(
                previous, current, frame_interval=self.frame_skip
            )
            if not accepted:
                continue
            self.window_field.add_match(
                previous, current, frame_interval=self.frame_skip
            )
            if self.window_field.segment_count >= self.window_target_segments:
                self._finalize_evidence_window(force=False)

    def _extract_lanes(self) -> dict:
        if not self.cap.isOpened() and not self._partial_window_finalized:
            self._finalize_evidence_window(force=True)
            self._partial_window_finalized = True

        results = STRIDEDetector._extract_lanes(self)
        reliability = self._temporal_consensus()
        results.setdefault("lane_count", len(results.get("lanes", [])))
        results.setdefault("total_displacements", self.displacement_count)
        results.setdefault("global_confidence", 0.0)
        results.setdefault("insufficient_data", True)
        results.setdefault(
            "video_info",
            {
                "width": self.W,
                "height": self.H,
                "fps": self.fps,
                "total_frames": self.total_frames,
                "duration_s": round(self.duration, 1),
            },
        )
        for lane in results.get("lanes", []):
            region_label = lane.get("region_label")
            if region_label is None or not hasattr(self, "_final_labeled"):
                continue
            full_mask = self._final_labeled == region_label
            grid_mask = cv2.resize(
                full_mask.astype(np.uint8),
                (self.flow_field.width, self.flow_field.height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            persistence, overlap = self._candidate_persistence(
                grid_mask, float(lane.get("direction_angle", 0.0))
            )
            lane["temporal_persistence"] = round(persistence, 3)
            lane["persistence_overlap"] = round(overlap, 3)
            lane["cfpt_supported"] = (
                len(self.window_snapshots) >= 2 and persistence >= 0.25
            )

        results["method"] = "STRIDE-CFPT"
        results["reliability"] = reliability
        results["abstain"] = reliability["status"] != "reliable"
        return results

    def process(self):
        started = time.perf_counter()
        if self._cache_was_complete:
            results = self._replay_detection_cache()
        else:
            results = STRIDEDetector.process(self)
        elapsed = time.perf_counter() - started
        frame_counts = [len(boxes) for boxes in self._detection_cache_boxes]
        results["runtime"] = {
            "end_to_end_seconds": round(elapsed, 4),
            "processed_fps": round(
                self.total_frames / max(elapsed, 1e-10), 3
            ),
            "yolo_seconds": round(self._yolo_runtime_seconds, 4),
            "detection_cache_hit": self._cache_was_complete,
        }
        results["traffic_evidence"] = {
            "mean_detections_per_processed_frame": round(
                float(np.mean(frame_counts)), 4
            ) if frame_counts else 0.0,
            "max_detections_per_processed_frame": (
                int(max(frame_counts)) if frame_counts else 0
            ),
            "processed_detection_frames": len(frame_counts),
            "valid_displacements": self.displacement_count,
        }
        self._save_detection_cache()
        return results

    def generate_outputs(self, output_dir: str, results: dict) -> None:
        STRIDEDetector.generate_outputs(self, output_dir, results)
        result_path = os.path.join(output_dir, "results.json")
        try:
            with open(result_path, "r", encoding="utf-8") as handle:
                export = json.load(handle)
        except (OSError, ValueError):
            export = {}
        export.update(
            {
                "method": results.get("method", "STRIDE-CFPT"),
                "lanes": results.get("lanes", []),
                "reliability": results.get("reliability"),
                "abstain": results.get("abstain", False),
                "runtime": results.get("runtime"),
                "traffic_evidence": results.get("traffic_evidence"),
                "pre_stitch_lane_count": results.get(
                    "pre_stitch_lane_count"
                ),
                "continuity_merge_count": results.get(
                    "continuity_merge_count", 0
                ),
                "cfpt_parameters": {
                    "direction_bins": self.direction_bins,
                    "evidence_scale": self.flow_field.scale,
                    "window_target_segments": self.window_target_segments,
                    "window_min_segments": self.window_min_segments,
                    "max_consensus_windows": self.max_consensus_windows,
                    "reliability_threshold": self.reliability_threshold,
                },
            }
        )
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(export, handle, indent=2, default=str)


class STRIDEDCCSDetector(STRIDECFPTDetector):
    """
    STRIDE-CFPT with direction-conditioned continuity stitching.

    The exploratory stitcher targets serial fragmentation: disconnected
    regions from the same physical flow corridor. It does not merge parallel
    same-direction lanes because their centroid displacement is primarily
    lateral, rather than aligned with the inferred travel direction.
    """

    continuity_angle_degrees = 15.0
    continuity_alignment_ratio = 1.5
    continuity_min_support = 0.15

    def _direction_support_map(self, angle: float) -> np.ndarray:
        bin_width = 360.0 / self.direction_bins
        centre = int(round(angle / bin_width)) % self.direction_bins
        bins = [
            (centre - 1) % self.direction_bins,
            centre,
            (centre + 1) % self.direction_bins,
        ]
        channel = self.flow_field.smoothed(self.flow_sigma)[bins].sum(axis=0)
        positive = channel[channel > 0]
        if positive.size == 0:
            return np.zeros_like(channel, dtype=bool)
        threshold = max(
            0.08 * float(channel.max()),
            0.50 * float(np.percentile(positive, 60)),
        )
        return channel >= threshold

    def _continuity_score(
        self,
        first: dict,
        second: dict,
        angle: float,
        support: np.ndarray,
    ) -> float:
        scale = self.flow_field.scale
        p0 = np.asarray(first["centroid"], dtype=np.float64) * scale
        p1 = np.asarray(second["centroid"], dtype=np.float64) * scale
        start = 0.25 * p0 + 0.75 * p1
        end = 0.75 * p0 + 0.25 * p1
        corridor = np.zeros(support.shape, dtype=np.uint8)
        thickness = max(
            3,
            int(round(0.01 * np.hypot(*support.shape[::-1]))),
        )
        cv2.line(
            corridor,
            tuple(np.rint(start).astype(int)),
            tuple(np.rint(end).astype(int)),
            1,
            thickness=thickness,
            lineType=cv2.LINE_8,
        )
        pixels = corridor.astype(bool)
        return (
            float(np.logical_and(pixels, support).sum() / pixels.sum())
            if pixels.any()
            else 0.0
        )

    def _can_stitch(self, first: dict, second: dict) -> Tuple[bool, float]:
        first_angle = float(first.get("direction_angle", 0.0))
        second_angle = float(second.get("direction_angle", 0.0))
        if (
            circular_distance_deg(first_angle, second_angle)
            > self.continuity_angle_degrees
        ):
            return False, 0.0

        a = math.radians(first_angle)
        b = math.radians(second_angle)
        direction = np.asarray(
            [math.cos(a) + math.cos(b), math.sin(a) + math.sin(b)],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-10:
            return False, 0.0
        direction /= norm
        lateral_axis = np.asarray([-direction[1], direction[0]])
        displacement = (
            np.asarray(second["centroid"], dtype=np.float64)
            - np.asarray(first["centroid"], dtype=np.float64)
        )
        longitudinal = abs(float(np.dot(displacement, direction)))
        lateral = abs(float(np.dot(displacement, lateral_axis)))
        minimum_separation = 0.03 * np.hypot(self.W, self.H)
        if (
            longitudinal < minimum_separation
            or longitudinal
            < self.continuity_alignment_ratio * max(lateral, 1.0)
        ):
            return False, 0.0

        mean_angle = math.degrees(
            math.atan2(direction[1], direction[0])
        ) % 360.0
        support = self._direction_support_map(mean_angle)
        score = self._continuity_score(
            first, second, mean_angle, support
        )
        print(
            "[STRIDE-DCCS] continuity candidate "
            f"{first.get('lane_id')}+{second.get('lane_id')}: "
            f"longitudinal={longitudinal:.1f}, lateral={lateral:.1f}, "
            f"support={score:.3f}"
        )
        return score >= self.continuity_min_support, score

    @staticmethod
    def _merged_direction(first: dict, second: dict) -> float:
        first_weight = max(1.0, float(first.get("area", 1.0)))
        second_weight = max(1.0, float(second.get("area", 1.0)))
        first_angle = math.radians(
            float(first.get("direction_angle", 0.0))
        )
        second_angle = math.radians(
            float(second.get("direction_angle", 0.0))
        )
        x = (
            first_weight * math.cos(first_angle)
            + second_weight * math.cos(second_angle)
        )
        y = (
            first_weight * math.sin(first_angle)
            + second_weight * math.sin(second_angle)
        )
        return math.degrees(math.atan2(y, x)) % 360.0

    def _stitch_lanes(self, lanes: List[dict]) -> Tuple[List[dict], int]:
        if len(lanes) < 2 or not hasattr(self, "_final_labeled"):
            return lanes, 0

        entries = []
        for lane in lanes:
            region_label = lane.get("region_label")
            if region_label is None:
                continue
            mask = self._final_labeled == int(region_label)
            if mask.any():
                entries.append({"lane": dict(lane), "mask": mask})
        if len(entries) != len(lanes):
            return lanes, 0

        merge_count = 0
        changed = True
        while changed:
            changed = False
            for first_index in range(len(entries)):
                for second_index in range(first_index + 1, len(entries)):
                    first = entries[first_index]
                    second = entries[second_index]
                    can_stitch, support = self._can_stitch(
                        first["lane"], second["lane"]
                    )
                    if not can_stitch:
                        continue

                    union = np.logical_or(first["mask"], second["mask"])
                    ys, xs = np.where(union)
                    angle = self._merged_direction(
                        first["lane"], second["lane"]
                    )
                    area = int(union.sum())
                    first_area = max(
                        1.0, float(first["lane"].get("area", 1.0))
                    )
                    second_area = max(
                        1.0, float(second["lane"].get("area", 1.0))
                    )
                    coherence = (
                        first_area
                        * float(first["lane"].get("coherence", 0.0))
                        + second_area
                        * float(second["lane"].get("coherence", 0.0))
                    ) / (first_area + second_area)
                    merged_from = (
                        list(first["lane"].get("stitched_from", []))
                        or [first["lane"].get("lane_id")]
                    )
                    merged_from += (
                        list(second["lane"].get("stitched_from", []))
                        or [second["lane"].get("lane_id")]
                    )
                    merged_lane = dict(first["lane"])
                    merged_lane.update(
                        {
                            "centroid": [
                                float(xs.mean()),
                                float(ys.mean()),
                            ],
                            "bbox": [
                                int(xs.min()),
                                int(ys.min()),
                                int(xs.max() - xs.min()),
                                int(ys.max() - ys.min()),
                            ],
                            "area": area,
                            "direction_angle": round(angle, 1),
                            "direction_vector": [
                                float(math.cos(math.radians(angle))),
                                float(math.sin(math.radians(angle))),
                            ],
                            "cardinal_direction": self._to_cardinal(angle),
                            "coherence": round(coherence, 3),
                            "confidence": round(coherence, 3),
                            "stitched_from": merged_from,
                            "continuity_support": round(support, 3),
                        }
                    )
                    entries[first_index] = {
                        "lane": merged_lane,
                        "mask": union,
                    }
                    del entries[second_index]
                    merge_count += 1
                    changed = True
                    break
                if changed:
                    break

        self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
        stitched_lanes = []
        for lane_id, entry in enumerate(
            sorted(entries, key=lambda item: item["lane"]["centroid"][0])
        ):
            lane = entry["lane"]
            region_label = lane_id + 1
            self._final_labeled[entry["mask"]] = region_label
            lane["lane_id"] = lane_id
            lane["region_label"] = region_label
            persistence, overlap = self._candidate_persistence(
                cv2.resize(
                    entry["mask"].astype(np.uint8),
                    (self.flow_field.width, self.flow_field.height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool),
                float(lane.get("direction_angle", 0.0)),
            )
            lane["temporal_persistence"] = round(persistence, 3)
            lane["persistence_overlap"] = round(overlap, 3)
            lane["cfpt_supported"] = (
                len(self.window_snapshots) >= 2 and persistence >= 0.25
            )
            stitched_lanes.append(lane)
        return stitched_lanes, merge_count

    def _extract_lanes(self) -> dict:
        results = super()._extract_lanes()
        original_count = len(results.get("lanes", []))
        lanes, merge_count = self._stitch_lanes(
            results.get("lanes", [])
        )
        results["method"] = "STRIDE-DCCS"
        results["lanes"] = lanes
        results["lane_count"] = len(lanes)
        results["pre_stitch_lane_count"] = original_count
        results["continuity_merge_count"] = merge_count
        return results


# Compatibility alias for external runners.
STRIDEDetectorR = STRIDERDetector
