"""
Optional evidence-to-output consistency check for STRIDE-CFPT.

This module deliberately leaves STRIDE's lane regions and directions unchanged.
It only measures whether the reported regions explain the direction-conditioned
motion evidence retained across the existing evidence-balanced windows.
"""

from __future__ import annotations

import time
from typing import Dict, List

import cv2
import numpy as np

from STRIDE_R import STRIDECFPTDetector


class STRIDEEOCDetector(STRIDECFPTDetector):
    """STRIDE-CFPT with an optional, post-inference consistency check."""

    optional_check_name = "evidence_to_output_consistency"

    @staticmethod
    def _weighted_mean(values: List[float], weights: List[float]) -> float:
        total_weight = float(sum(weights))
        if total_weight <= 0:
            return 0.0
        return float(
            sum(value * weight for value, weight in zip(values, weights))
            / total_weight
        )

    def _grid_lane_masks(self, results: dict) -> List[Dict[str, object]]:
        if not hasattr(self, "_final_labeled"):
            return []

        grid_size = (self.flow_field.width, self.flow_field.height)
        lane_masks = []
        for lane in results.get("lanes", []):
            region_label = lane.get("region_label")
            if region_label is None:
                continue
            full_mask = self._final_labeled == int(region_label)
            grid_mask = cv2.resize(
                full_mask.astype(np.uint8),
                grid_size,
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            if not np.any(grid_mask):
                continue
            lane_masks.append(
                {
                    "mask": grid_mask,
                    "angle": float(lane.get("direction_angle", 0.0)) % 360.0,
                }
            )
        return lane_masks

    def _directional_output_mask(
        self,
        lane_masks: List[Dict[str, object]],
        direction_bin: int,
    ) -> np.ndarray:
        bin_width = 360.0 / self.direction_bins
        target_angle = direction_bin * bin_width
        selected = np.zeros(
            (self.flow_field.height, self.flow_field.width),
            dtype=bool,
        )
        for lane in lane_masks:
            angle = float(lane["angle"])
            distance = abs((angle - target_angle + 180.0) % 360.0 - 180.0)
            if distance <= 1.5 * bin_width:
                selected |= lane["mask"]
        return selected

    def _output_consistency(self, results: dict) -> dict:
        windows = self.window_snapshots
        lane_masks = self._grid_lane_masks(results)
        if len(windows) < 2 or not lane_masks:
            return {
                "status": "insufficient_evidence",
                "score": 0.0,
                "valid_windows": len(windows),
                "spatial_explanation": 0.0,
                "directional_explanation": 0.0,
                "baseline_temporal_consensus": float(
                    (results.get("reliability") or {}).get("score", 0.0)
                ),
                "region_confidence": float(
                    results.get("global_confidence", 0.0) or 0.0
                ),
                "check_runtime_seconds": 0.0,
                "note": (
                    "Optional score; not a lane-inference accuracy metric."
                ),
            }

        predicted_union = np.logical_or.reduce(
            [lane["mask"] for lane in lane_masks]
        )
        spatial_captured = 0
        spatial_total = 0
        directional_captured = 0
        directional_total = 0

        directional_masks = {
            direction_bin: self._directional_output_mask(
                lane_masks, direction_bin
            )
            for direction_bin in range(self.direction_bins)
        }

        for window in windows:
            support = window.support_mask.astype(bool)
            spatial_total += int(support.sum())
            spatial_captured += int(np.logical_and(support, predicted_union).sum())

            for direction_bin in range(self.direction_bins):
                direction_support = window.direction_support([direction_bin])
                support_count = int(direction_support.sum())
                if support_count == 0:
                    continue
                directional_total += support_count
                directional_captured += int(
                    np.logical_and(
                        direction_support,
                        directional_masks[direction_bin],
                    ).sum()
                )

        spatial_explanation = (
            spatial_captured / spatial_total if spatial_total else 0.0
        )
        directional_explanation = (
            directional_captured / directional_total
            if directional_total
            else 0.0
        )
        baseline = float(
            (results.get("reliability") or {}).get("score", 0.0) or 0.0
        )
        region_confidence = float(
            np.clip(results.get("global_confidence", 0.0) or 0.0, 0.0, 1.0)
        )

        components = [
            float(np.clip(baseline, 0.0, 1.0)),
            float(np.clip(spatial_explanation, 0.0, 1.0)),
            float(np.clip(directional_explanation, 0.0, 1.0)),
            region_confidence,
        ]
        component_weights = [0.30, 0.35, 0.25, 0.10]
        mean_score = self._weighted_mean(components, component_weights)
        bottleneck = min(components[1:])
        score = float(np.clip(0.65 * mean_score + 0.35 * bottleneck, 0.0, 1.0))

        return {
            "status": (
                "reliable" if score >= self.reliability_threshold else "unstable"
            ),
            "score": round(score, 4),
            "valid_windows": len(windows),
            "spatial_explanation": round(spatial_explanation, 4),
            "directional_explanation": round(directional_explanation, 4),
            "baseline_temporal_consensus": round(baseline, 4),
            "region_confidence": round(region_confidence, 4),
            "check_runtime_seconds": 0.0,
            "note": "Optional score; not a lane-inference accuracy metric.",
        }

    def _extract_lanes(self) -> dict:
        results = super()._extract_lanes()
        baseline_reliability = dict(results.get("reliability") or {})

        started = time.perf_counter()
        optional_reliability = self._output_consistency(results)
        optional_reliability["check_runtime_seconds"] = round(
            time.perf_counter() - started, 6
        )

        results["method"] = "STRIDE-EOC"
        results["baseline_reliability"] = baseline_reliability
        results["optional_reliability"] = optional_reliability
        results["reliability"] = optional_reliability
        results["abstain"] = optional_reliability["status"] != "reliable"
        return results

    def generate_outputs(self, output_dir: str, results: dict) -> None:
        super().generate_outputs(output_dir, results)

