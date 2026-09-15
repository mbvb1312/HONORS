"""
MAHA — Motion-Accumulated Heatmap Architecture for Lane Detection
================================================================================

This is the definitive lane detection architecture. No trajectory clustering,
no angle binning, no Ward linkage. Pure spatial accumulation + common sense.

PHILOSOPHY:
    "Cars drive on lanes. Wherever cars drive a lot, that's a lane.
     The direction they mostly go — that's the lane direction.
     Count the dense blobs — that's how many lanes."

HOW IT WORKS:
    1. YOLOv8 detects whole vehicles (not fragments) every frame.
    2. Frame-to-frame IoU matching gives displacement vectors (no long tracking).
    3. Density Map: paint each bounding box footprint → accumulates where cars are.
    4. Direction Field: at each pixel, accumulate normalized displacement vectors.
    5. Threshold density map → connected components → raw lane corridors.
    6. Split wide corridors using cross-section peak analysis.
    7. Average direction field per lane region → lane direction.
    8. Output: clean lane regions + direction arrows + heatmap.

WHAT IT HANDLES:
    - Any camera angle (top-down, oblique, side, tilted)
    - Any video length (auto-adapts parameters)
    - Crowded/sparse traffic
    - Curved lanes
    - Perspective distortion (big cars near, small cars far)
    - Cars close to camera (YOLO sees whole car, not fragments)

OUTPUT (saved to Desktop/COME GOOD/):
    - heatmap.png              — raw motion density heatmap
    - lane_regions.png         — colored lane regions overlaid on frame
    - direction_overlay.png    — direction arrows on each lane
    - combined_output.png      — regions + directions together
    - trajectories.png         — short displacement vectors visualized
    - results.json             — machine-readable lane data

================================================================================
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label
from scipy.signal import find_peaks
import json
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics: pip install ultralytics")


# =============================================================================
# ★ PERPENDICULAR DIRECTION GRADIENT — lane boundary by abrupt direction change
# =============================================================================
def perpendicular_direction_gradient_split(region_mask, avg_dx, avg_dy,
                                            min_area=100, n_bins=30,
                                            abruptness_thresh_deg=35.0,
                                            decay_sigma=2.5):
    """
    Detect lane boundaries by scanning across the road WIDTH (perpendicular
    to dominant flow) and finding where direction changes ABRUPTLY.

    KEY INSIGHT (from the user):
        "If along the width the direction vector changes smoothly, that's
         the same lane — even if total change is large (→ → ↗ → ↑).
         But if it ABRUPTLY changes (↑ suddenly → →), THAT is a boundary."

        "Not the closest one immediately — the pattern/trend with nearby
         ones weighted more."

    ALGORITHM:
        1. Compute dominant flow direction μ of this region.
        2. Build perpendicular axis (μ + 90°).
        3. Project all region pixels onto this perpendicular axis.
        4. Divide into n_bins along this axis.
        5. Compute mean direction per bin (circular mean).
        6. For each potential split point between bins:
             • LEFT side: weighted circular mean of bins to the left,
               with exponential decay (nearby bins get MUCH higher weight).
             • RIGHT side: weighted circular mean of bins to the right,
               same exponential decay from the split point.
             • "Abruptness" = angular difference between left-mean and
               right-mean.
        7. Find the split point with MAXIMUM abruptness.
        8. If abruptness > threshold → split there.

    WHY THIS IS BETTER THAN BIN-TO-BIN COMPARISON:
        Consider:  bin0=0° bin1=10° bin2=20° bin3=30° bin4=180°
        Old method: max bin-to-bin diff is 150° (bin3→bin4) — correct.
        But also:   bin0=0° bin1=45° bin2=90° → max is 45° each step.
        Old method would see 45° jumps and maybe split incorrectly.
        New method: at split between bin1 and bin2, left-weighted-mean ≈ 15°,
        right-weighted-mean ≈ 70° → only 55° → maybe not enough.
        At split between bin2 and bin3 (if bin3 were 180°):
        left-mean ≈ 45°, right-mean ≈ 180° → 135° → SPLIT!

    Args:
        region_mask:  boolean mask (H, W) for this lane region
        avg_dx:       smoothed average x-displacement field (H, W)
        avg_dy:       smoothed average y-displacement field (H, W)
        min_area:     minimum area for a valid sub-region
        n_bins:       number of bins along perpendicular axis
        abruptness_thresh_deg:  minimum abruptness to declare boundary
        decay_sigma:  exponential decay width (in bins); smaller = more
                      local, larger = considers wider neighbourhood

    Returns:
        list of boolean masks (1 if no split, ≥2 if split found)
    """
    ys, xs = np.where(region_mask)
    if len(ys) < 2 * min_area:
        return [region_mask]

    # --- Direction at each pixel ---
    dx_vals = avg_dx[ys, xs]
    dy_vals = avg_dy[ys, xs]
    magnitudes = np.hypot(dx_vals, dy_vals)

    # Only use pixels with meaningful direction
    valid = magnitudes > 0.01
    if valid.sum() < min_area:
        return [region_mask]

    # --- Dominant flow direction (circular mean) ---
    mu = np.arctan2(np.mean(dy_vals[valid]), np.mean(dx_vals[valid]))

    # --- Perpendicular axis (across road width) ---
    perp_angle = mu + np.pi / 2

    # Project ALL region pixel positions onto the perpendicular axis
    perp_proj = xs.astype(np.float64) * np.cos(perp_angle) + \
                ys.astype(np.float64) * np.sin(perp_angle)

    p_min, p_max = perp_proj.min(), perp_proj.max()
    if (p_max - p_min) < 10:
        return [region_mask]

    # --- Bin pixels along perpendicular axis ---
    actual_bins = min(n_bins, max(6, int((p_max - p_min) / 8)))
    bin_edges = np.linspace(p_min, p_max, actual_bins + 1)
    bin_indices = np.digitize(perp_proj, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, actual_bins - 1)

    # --- Compute mean direction vector per bin (not just angle — keeps it circular) ---
    bin_cos = np.full(actual_bins, np.nan)
    bin_sin = np.full(actual_bins, np.nan)
    bin_counts = np.zeros(actual_bins, dtype=int)

    for b in range(actual_bins):
        sel = (bin_indices == b) & valid
        if sel.sum() < 5:
            continue
        # Circular mean via vector sum of unit directions
        bx = dx_vals[sel]
        by = dy_vals[sel]
        bm = np.hypot(bx, by)
        bm = np.maximum(bm, 1e-10)
        bin_cos[b] = np.mean(bx / bm)
        bin_sin[b] = np.mean(by / bm)
        bin_counts[b] = sel.sum()

    # Fill gaps (empty bins) via nearest valid neighbour
    valid_bins = ~np.isnan(bin_cos)
    if valid_bins.sum() < 2:
        return [region_mask]

    valid_idx = np.where(valid_bins)[0]
    for b in range(actual_bins):
        if np.isnan(bin_cos[b]):
            nearest = valid_idx[np.argmin(np.abs(valid_idx - b))]
            bin_cos[b] = bin_cos[nearest]
            bin_sin[b] = bin_sin[nearest]

    # --- For each potential split point, compute abruptness ---
    #     Abruptness = angular diff between weighted-mean-LEFT and
    #                  weighted-mean-RIGHT
    #     Weights: exponential decay from the split point (nearby = heavy)
    best_abruptness = 0.0
    best_split = -1

    for sp in range(1, actual_bins):  # split BETWEEN bin sp-1 and bin sp
        # LEFT side: bins 0..sp-1, weighted by exp(-dist/sigma)
        left_bins = np.arange(sp)
        left_dists = (sp - 1) - left_bins  # distance from split
        left_weights = np.exp(-left_dists / decay_sigma)
        # Also weight by pixel count
        left_weights *= np.maximum(bin_counts[left_bins], 1)

        # RIGHT side: bins sp..actual_bins-1
        right_bins = np.arange(sp, actual_bins)
        right_dists = right_bins - sp  # distance from split
        right_weights = np.exp(-right_dists / decay_sigma)
        right_weights *= np.maximum(bin_counts[right_bins], 1)

        if left_weights.sum() < 1e-10 or right_weights.sum() < 1e-10:
            continue

        # Weighted circular mean for LEFT side
        lw = left_weights / left_weights.sum()
        left_cos = np.sum(lw * bin_cos[left_bins])
        left_sin = np.sum(lw * bin_sin[left_bins])

        # Weighted circular mean for RIGHT side
        rw = right_weights / right_weights.sum()
        right_cos = np.sum(rw * bin_cos[right_bins])
        right_sin = np.sum(rw * bin_sin[right_bins])

        # Angular difference between the two weighted means
        left_angle = np.arctan2(left_sin, left_cos)
        right_angle = np.arctan2(right_sin, right_cos)
        diff = abs(left_angle - right_angle)
        if diff > np.pi:
            diff = 2 * np.pi - diff

        if diff > best_abruptness:
            best_abruptness = diff
            best_split = sp

    best_abruptness_deg = np.degrees(best_abruptness)

    if best_abruptness_deg < abruptness_thresh_deg or best_split < 0:
        print(f"[MAHA]   ⊥-gradient: max abruptness={best_abruptness_deg:.0f}° "
              f"< {abruptness_thresh_deg}° → no split")
        return [region_mask]

    # --- SPLIT at the best boundary ---
    split_val = bin_edges[best_split]

    print(f"[MAHA]   ⊥-gradient split: abruptness={best_abruptness_deg:.0f}° "
          f"at bin {best_split}/{actual_bins} → SPLITTING")

    H, W = region_mask.shape
    left_mask = np.zeros((H, W), dtype=bool)
    right_mask = np.zeros((H, W), dtype=bool)

    left_sel = perp_proj <= split_val
    right_sel = perp_proj > split_val

    left_mask[ys[left_sel], xs[left_sel]] = True
    right_mask[ys[right_sel], xs[right_sel]] = True

    results = []
    for m in [left_mask, right_mask]:
        if m.sum() >= min_area:
            # Recursively check each half for more splits (multi-lane)
            sub = perpendicular_direction_gradient_split(
                m, avg_dx, avg_dy,
                min_area=min_area, n_bins=n_bins,
                abruptness_thresh_deg=abruptness_thresh_deg,
                decay_sigma=decay_sigma)
            results.extend(sub)

    if len(results) == 0:
        return [region_mask]

    return results


# =============================================================================
# SIMPLE FRAME-TO-FRAME MATCHER (not a full tracker — by design)
# =============================================================================
class FrameMatcher:
    """
    Matches detections between consecutive frames using IoU + centroid distance.
    Only cares about PREVIOUS frame → CURRENT frame displacement.
    No long-term trajectory. No ID persistence needed.
    """

    def __init__(self, iou_thresh=0.10):
        self.prev_dets = []  # list of (x1, y1, x2, y2)
        self.iou_thresh = iou_thresh

    def match(self, current_dets):
        """
        Match current detections to previous frame's detections.
        Returns list of (prev_box, curr_box) matched pairs.
        """
        if len(self.prev_dets) == 0 or len(current_dets) == 0:
            self.prev_dets = current_dets
            return []

        # Compute IoU + distance matrix
        n = len(self.prev_dets)
        m = len(current_dets)
        score = np.zeros((n, m), dtype=np.float32)

        for i, a in enumerate(self.prev_dets):
            for j, b in enumerate(current_dets):
                iou = self._iou(a, b)
                # Also consider centroid distance normalized by box size
                ca = ((a[0]+a[2])/2, (a[1]+a[3])/2)
                cb = ((b[0]+b[2])/2, (b[1]+b[3])/2)
                size = max(a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1], 1)
                dist_score = max(0, 1.0 - np.hypot(ca[0]-cb[0], ca[1]-cb[1]) / (size * 2))
                score[i, j] = iou * 0.6 + dist_score * 0.4

        # Greedy matching
        matches = []
        used_prev = set()
        used_curr = set()

        # Sort all pairs by score descending
        pairs = []
        for i in range(n):
            for j in range(m):
                if score[i, j] > 0.05:
                    pairs.append((score[i, j], i, j))
        pairs.sort(reverse=True)

        for _, i, j in pairs:
            if i in used_prev or j in used_curr:
                continue
            matches.append((self.prev_dets[i], current_dets[j]))
            used_prev.add(i)
            used_curr.add(j)

        self.prev_dets = current_dets
        return matches

    @staticmethod
    def _iou(a, b):
        xa = max(a[0], b[0])
        ya = max(a[1], b[1])
        xb = min(a[2], b[2])
        yb = min(a[3], b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0


# =============================================================================
# MAHA DETECTOR
# =============================================================================
class MAHALaneDetector:
    """
    Motion-Accumulated Heatmap Architecture.
    Detects lane regions and directions from vehicle motion patterns.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

    def __init__(self, video_path, model_path=None):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps
        self.diag = np.sqrt(self.W**2 + self.H**2)

        print(f"[MAHA] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
              f"{self.total_frames} frames, {self.duration:.1f}s")

        # Load YOLO
        if model_path is None:
            for candidate in [
                os.path.join(os.path.dirname(video_path), 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolov8n.pt'),
                'yolov8n.pt'
            ]:
                if os.path.exists(candidate):
                    model_path = candidate
                    break
            if model_path is None:
                model_path = 'yolov8n.pt'  # auto-download

        print(f"[MAHA] Loading YOLO: {model_path}")
        self.model = YOLO(model_path)

        # --- Accumulation maps ---
        self.density_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_x_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_y_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_count_map = np.zeros((self.H, self.W), dtype=np.float64)

        # Frame skip for speed (adapt to video length)
        if self.total_frames > 5000:
            self.frame_skip = 3
        elif self.total_frames > 2000:
            self.frame_skip = 2
        else:
            self.frame_skip = 1

        self.matcher = FrameMatcher(iou_thresh=0.10)
        self.first_frame = None
        self.last_frame = None
        self.displacement_count = 0

        # Auto-tuned params
        self.heatmap_sigma = max(10, int(self.diag * 0.018))
        self.min_lane_area = int(self.W * self.H * 0.008)
        # Adaptive threshold: for short videos lower, for long videos can be higher
        self.density_thresh_frac = 0.06 if self.duration < 60 else 0.10

        print(f"[MAHA] frame_skip={self.frame_skip}, sigma={self.heatmap_sigma}, "
              f"min_lane_area={self.min_lane_area}, thresh={self.density_thresh_frac}")

    # -----------------------------------------------------------------
    # DETECT
    # -----------------------------------------------------------------
    def _detect(self, frame):
        """Run YOLO, return list of (x1,y1,x2,y2) for vehicles."""
        results = self.model.predict(
            frame, conf=0.25, imgsz=640, verbose=False,
            classes=list(self.VEHICLE_CLASSES))
        boxes = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    boxes.append((float(x1), float(y1), float(x2), float(y2)))
        return boxes

    # -----------------------------------------------------------------
    # ACCUMULATE DENSITY (paint bounding box footprint)
    # -----------------------------------------------------------------
    def _paint_density(self, boxes):
        """Add +1 to every pixel inside each detection bounding box."""
        for (x1, y1, x2, y2) in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(self.W, int(x2)), min(self.H, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                self.density_map[iy1:iy2, ix1:ix2] += 1.0

    # -----------------------------------------------------------------
    # ACCUMULATE DIRECTION FIELD
    # -----------------------------------------------------------------
    def _paint_direction(self, matches):
        """
        For each matched (prev_box, curr_box), compute displacement vector,
        normalize it, and add to the direction field at the vehicle's region.
        """
        for prev, curr in matches:
            # Centroid displacement
            cx_p = (prev[0] + prev[2]) / 2
            cy_p = (prev[1] + prev[3]) / 2
            cx_c = (curr[0] + curr[2]) / 2
            cy_c = (curr[1] + curr[3]) / 2

            dx = cx_c - cx_p
            dy = cy_c - cy_p
            speed = np.hypot(dx, dy)

            if speed < 1.0:
                continue  # stationary — skip

            # Normalize
            nx = dx / speed
            ny = dy / speed

            # Paint direction onto the UNION of prev and curr bounding box
            x1 = max(0, int(min(prev[0], curr[0])))
            y1 = max(0, int(min(prev[1], curr[1])))
            x2 = min(self.W, int(max(prev[2], curr[2])))
            y2 = min(self.H, int(max(prev[3], curr[3])))

            if x2 > x1 and y2 > y1:
                self.dir_x_map[y1:y2, x1:x2] += nx
                self.dir_y_map[y1:y2, x1:x2] += ny
                self.dir_count_map[y1:y2, x1:x2] += 1.0
                self.displacement_count += 1

    # -----------------------------------------------------------------
    # MAIN PROCESSING LOOP
    # -----------------------------------------------------------------
    def process(self):
        """Process entire video. Returns lane results dict."""
        print(f"[MAHA] Processing...")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if frame_idx == 0:
                self.first_frame = frame.copy()
            self.last_frame = frame.copy()

            if frame_idx % self.frame_skip == 0:
                boxes = self._detect(frame)
                self._paint_density(boxes)
                matches = self.matcher.match(boxes)
                self._paint_direction(matches)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"[MAHA] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")

        self.cap.release()
        print(f"[MAHA] Finished. Total displacements: {self.displacement_count}")

        return self._extract_lanes()

    # -----------------------------------------------------------------
    # LANE EXTRACTION
    # -----------------------------------------------------------------
    def _extract_lanes(self):
        """
        1. Smooth density map.
        2. Threshold → binary lane mask.
        3. Connected components → lane corridors.
        4. Split wide corridors using cross-section peaks.
        5. Average direction per final lane region.
        """
        if self.density_map.max() == 0:
            return {'lanes': [], 'error': 'No detections'}

        # --- Normalize and smooth density map ---
        dm = self.density_map / self.density_map.max()
        dm_smooth = gaussian_filter(dm, sigma=self.heatmap_sigma)
        if dm_smooth.max() > 0:
            dm_smooth /= dm_smooth.max()
        self._density_smooth = dm_smooth

        # --- Average direction field ---
        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        # Smooth direction field too
        dir_sigma = self.heatmap_sigma * 1.5
        avg_dx = gaussian_filter(avg_dx, sigma=dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        # --- Threshold density to get lane mask ---
        lane_binary = (dm_smooth >= self.density_thresh_frac).astype(np.uint8)

        # Morphological clean
        k = max(15, int(self.diag * 0.012))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        lane_binary = cv2.morphologyEx(lane_binary, cv2.MORPH_CLOSE, kernel)
        lane_binary = cv2.morphologyEx(lane_binary, cv2.MORPH_OPEN, kernel)
        self._lane_binary = lane_binary

        # --- Connected components ---
        labeled, n_components = ndimage_label(lane_binary)
        print(f"[MAHA] {n_components} raw connected region(s)")

        # --- Try to split wide corridors into multiple lanes ---
        final_regions = []
        for comp_id in range(1, n_components + 1):
            comp_mask = (labeled == comp_id)
            area = int(comp_mask.sum())
            if area < self.min_lane_area:
                continue

            sub_lanes = self._try_split_corridor(comp_mask, dm_smooth)
            final_regions.extend(sub_lanes)

        # If splitting produced nothing, fall back to unsplit regions
        if len(final_regions) == 0:
            for comp_id in range(1, n_components + 1):
                comp_mask = (labeled == comp_id)
                area = int(comp_mask.sum())
                if area < self.min_lane_area:
                    continue
                final_regions.append(comp_mask)

        print(f"[MAHA] {len(final_regions)} lane(s) after density splitting")

        # --- ★ PERPENDICULAR DIRECTION GRADIENT SPLIT ---
        # For each region, check if the direction changes ABRUPTLY
        # across the road width. Smooth change = same lane (even if
        # total angle difference is large). Abrupt change = boundary.
        gradient_regions = []
        for reg in final_regions:
            sub = perpendicular_direction_gradient_split(
                reg, avg_dx, avg_dy,
                min_area=self.min_lane_area,
                n_bins=30, abruptness_thresh_deg=35.0,
                decay_sigma=2.5)
            gradient_regions.extend(sub)

        if len(gradient_regions) == 0:
            gradient_regions = final_regions  # fallback

        print(f"[MAHA] {len(gradient_regions)} lane(s) after "
              f"⊥-direction-gradient split")

        # --- Build final lane results ---
        # Rebuild labeled array for final regions
        self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
        lanes = []
        for i, region_mask in enumerate(gradient_regions):
            self._final_labeled[region_mask] = i + 1

            ys, xs = np.where(region_mask)
            cx, cy = float(xs.mean()), float(ys.mean())
            bbox = [int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min()), int(ys.max() - ys.min())]
            area = int(region_mask.sum())

            # Direction: average the direction field inside this region
            mask_f = region_mask.astype(np.float64)
            total_dx = np.sum(avg_dx * mask_f)
            total_dy = np.sum(avg_dy * mask_f)
            dir_magnitude = np.hypot(total_dx, total_dy)

            if dir_magnitude > 0.01:
                angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 360
                confidence = min(1.0, dir_magnitude / (area * 0.001 + 1))
            else:
                # Fallback: PCA on region shape
                angle = self._pca_orientation(region_mask)
                confidence = 0.1

            cardinal = self._to_cardinal(angle)
            rad = np.radians(angle)
            dir_vec = (float(np.cos(rad)), float(np.sin(rad)))

            lanes.append({
                'lane_id': i,
                'centroid': [cx, cy],
                'bbox': bbox,
                'area': area,
                'direction_angle': round(angle, 1),
                'direction_vector': [dir_vec[0], dir_vec[1]],
                'cardinal_direction': cardinal,
                'confidence': round(min(1.0, confidence), 3),
                'region_label': i + 1,
            })

        # Sort left-to-right
        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        print(f"[MAHA] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}°), conf={l['confidence']}")

        return {
            'method': 'MAHA',
            'lane_count': len(lanes),
            'lanes': lanes,
            'total_displacements': self.displacement_count,
            'video_info': {
                'width': self.W, 'height': self.H,
                'fps': self.fps, 'total_frames': self.total_frames,
                'duration_s': round(self.duration, 1)
            },
        }

    # -----------------------------------------------------------------
    # SPLIT WIDE CORRIDORS into multiple lanes
    # -----------------------------------------------------------------
    def _try_split_corridor(self, corridor_mask, density_smooth):
        """
        Take one connected region. Sample horizontal and vertical
        cross-sections of the density inside it. If there are multiple
        peaks separated by valleys, split into separate lane masks.
        """
        ys, xs = np.where(corridor_mask)
        if len(xs) == 0:
            return [corridor_mask]

        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        region_h = y_max - y_min
        region_w = x_max - x_min

        if region_h < 20 or region_w < 20:
            return [corridor_mask]

        # Decide whether to slice vertically or horizontally
        # based on the dominant direction inside this region
        mask_f = corridor_mask.astype(np.float64)
        tdx = np.sum(self._avg_dx * mask_f)
        tdy = np.sum(self._avg_dy * mask_f)

        # If motion is mostly horizontal, slice vertically (split by Y)
        # If motion is mostly vertical, slice horizontally (split by X)
        if abs(tdx) >= abs(tdy):
            # Mostly horizontal → lanes separated vertically → Y cross-section
            profiles = self._get_cross_section_y(corridor_mask, density_smooth,
                                                  x_min, x_max, y_min, y_max)
            split_axis = 'y'
        else:
            # Mostly vertical → lanes separated horizontally → X cross-section
            profiles = self._get_cross_section_x(corridor_mask, density_smooth,
                                                  x_min, x_max, y_min, y_max)
            split_axis = 'x'

        if profiles is None or len(profiles) == 0:
            return [corridor_mask]

        # Average profiles
        avg_profile = np.mean(profiles, axis=0)
        if avg_profile.max() == 0:
            return [corridor_mask]
        avg_profile = avg_profile / avg_profile.max()

        # Smooth
        from scipy.ndimage import uniform_filter1d
        avg_profile = uniform_filter1d(avg_profile, size=max(3, len(avg_profile)//20))

        # Find peaks
        min_dist = max(5, len(avg_profile) // 8)
        peaks, props = find_peaks(avg_profile, prominence=0.15,
                                  distance=min_dist, height=0.2)

        if len(peaks) <= 1:
            return [corridor_mask]

        # Found multiple peaks → split at valleys between peaks
        valleys = []
        for i in range(len(peaks) - 1):
            segment = avg_profile[peaks[i]:peaks[i+1]+1]
            valley_idx = peaks[i] + np.argmin(segment)
            valleys.append(valley_idx)

        # Create sub-masks
        if split_axis == 'y':
            return self._split_mask_by_y(corridor_mask, y_min, valleys)
        else:
            return self._split_mask_by_x(corridor_mask, x_min, valleys)

    def _get_cross_section_y(self, mask, density, x_min, x_max, y_min, y_max):
        """Sample vertical cross-sections at multiple x positions."""
        profiles = []
        n_samples = min(10, max(3, (x_max - x_min) // 50))
        for x in np.linspace(x_min + 10, x_max - 10, n_samples).astype(int):
            col = density[y_min:y_max+1, x] * mask[y_min:y_max+1, x].astype(float)
            if col.max() > 0:
                profiles.append(col)
        return profiles if profiles else None

    def _get_cross_section_x(self, mask, density, x_min, x_max, y_min, y_max):
        """Sample horizontal cross-sections at multiple y positions."""
        profiles = []
        n_samples = min(10, max(3, (y_max - y_min) // 50))
        for y in np.linspace(y_min + 10, y_max - 10, n_samples).astype(int):
            row = density[y, x_min:x_max+1] * mask[y, x_min:x_max+1].astype(float)
            if row.max() > 0:
                profiles.append(row)
        return profiles if profiles else None

    def _split_mask_by_y(self, mask, y_min, valley_offsets):
        """Split a mask into sub-masks along Y axis at valley positions."""
        sub_masks = []
        boundaries = [0] + [v for v in valley_offsets] + [self.H - y_min]
        for i in range(len(boundaries) - 1):
            y_lo = y_min + boundaries[i]
            y_hi = y_min + boundaries[i + 1]
            sub = mask.copy()
            sub[:y_lo, :] = False
            sub[y_hi:, :] = False
            if sub.sum() >= self.min_lane_area:
                sub_masks.append(sub)
        return sub_masks if sub_masks else [mask]

    def _split_mask_by_x(self, mask, x_min, valley_offsets):
        """Split a mask into sub-masks along X axis at valley positions."""
        sub_masks = []
        boundaries = [0] + [v for v in valley_offsets] + [self.W - x_min]
        for i in range(len(boundaries) - 1):
            x_lo = x_min + boundaries[i]
            x_hi = x_min + boundaries[i + 1]
            sub = mask.copy()
            sub[:, :x_lo] = False
            sub[:, x_hi:] = False
            if sub.sum() >= self.min_lane_area:
                sub_masks.append(sub)
        return sub_masks if sub_masks else [mask]

    # -----------------------------------------------------------------
    # HELPERS
    # -----------------------------------------------------------------
    @staticmethod
    def _pca_orientation(mask):
        ys, xs = np.where(mask)
        if len(xs) < 10:
            return 0.0
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        cov = np.cov((pts - pts.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, np.argmax(eigvals)]
        return float(np.degrees(np.arctan2(principal[1], principal[0])) % 360)

    @staticmethod
    def _to_cardinal(angle):
        if 315 <= angle or angle < 45:
            return "RIGHT"
        elif 45 <= angle < 135:
            return "DOWN"
        elif 135 <= angle < 225:
            return "LEFT"
        else:
            return "UP"

    # =================================================================
    # VISUALIZATION
    # =================================================================
    def generate_outputs(self, output_dir, results):
        os.makedirs(output_dir, exist_ok=True)
        frame = self.last_frame if self.last_frame is not None else \
            np.zeros((self.H, self.W, 3), dtype=np.uint8)
        lanes = results.get('lanes', [])

        COLORS = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0)]

        # --- 1) Heatmap ---
        hm8 = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, 'heatmap.png'),
                    cv2.applyColorMap(hm8, cv2.COLORMAP_JET))

        # --- 2) Lane regions ---
        vis_r = frame.copy()
        overlay = np.zeros_like(vis_r)
        for lane in lanes:
            mask = (self._final_labeled == lane['region_label'])
            overlay[mask] = COLORS[lane['lane_id'] % len(COLORS)]
        vis_r = cv2.addWeighted(vis_r, 0.55, overlay, 0.45, 0)
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            c = COLORS[lane['lane_id'] % len(COLORS)]
            txt = f"Lane {lane['lane_id']}"
            cv2.putText(vis_r, txt, (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis_r, txt, (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        cv2.putText(vis_r, "MAHA — LANE REGIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis_r)

        # --- 3) Direction overlay ---
        vis_d = frame.copy()
        arrow_len = int(self.diag * 0.09)
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            dx, dy = lane['direction_vector']
            ex, ey = int(cx + dx * arrow_len), int(cy + dy * arrow_len)
            c = COLORS[lane['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis_d, (cx, cy), (ex, ey), (255, 255, 255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis_d, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
            cv2.putText(vis_d, txt, (cx - 80, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(vis_d, txt, (cx - 80, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
        cv2.putText(vis_d, "MAHA — LANE DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), vis_d)

        # --- 4) Combined ---
        vis_c = frame.copy()
        overlay_c = np.zeros_like(vis_c)
        for lane in lanes:
            mask = (self._final_labeled == lane['region_label'])
            overlay_c[mask] = COLORS[lane['lane_id'] % len(COLORS)]
        vis_c = cv2.addWeighted(vis_c, 0.50, overlay_c, 0.50, 0)
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            dx, dy = lane['direction_vector']
            ex, ey = int(cx + dx * arrow_len), int(cy + dy * arrow_len)
            c = COLORS[lane['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis_c, (cx, cy), (ex, ey), (255, 255, 255), 10,
                            tipLength=0.25)
            cv2.arrowedLine(vis_c, (cx, cy), (ex, ey), c, 6, tipLength=0.25)
            txt = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
            cv2.putText(vis_c, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(vis_c, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(vis_c, "MAHA — LANES + DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), vis_c)

        # --- 5) Direction field visualization ---
        vis_df = frame.copy()
        step = max(20, int(self.diag * 0.015))
        for y in range(step, self.H - step, step):
            for x in range(step, self.W - step, step):
                if self._density_smooth[y, x] < self.density_thresh_frac:
                    continue
                ddx = self._avg_dx[y, x]
                ddy = self._avg_dy[y, x]
                mag = np.hypot(ddx, ddy)
                if mag < 0.01:
                    continue
                arrow_s = int(step * 0.8)
                ex = int(x + ddx / mag * arrow_s)
                ey = int(y + ddy / mag * arrow_s)
                cv2.arrowedLine(vis_df, (x, y), (ex, ey),
                                (0, 255, 0), 1, tipLength=0.4)
        cv2.putText(vis_df, "MAHA — DIRECTION FIELD", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_field.png'), vis_df)

        # --- 6) JSON ---
        export = {
            'method': results['method'],
            'timestamp': datetime.now().isoformat(),
            'lane_count': results['lane_count'],
            'lanes': results['lanes'],
            'total_displacements': results['total_displacements'],
            'video_info': results['video_info'],
        }
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(export, f, indent=2, default=str)

        print(f"[MAHA] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="MAHA — Select Video for Lane Detection",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv"),
            ("All files", "*.*")])
    root.destroy()

    if not video_path:
        print("No video selected. Exiting.")
        return

    # Output to Desktop / COME GOOD /
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    output_root = os.path.join(desktop, "COME GOOD")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_root, f"MAHA_{video_name}")

    print()
    print("=" * 70)
    print("  MAHA — Motion-Accumulated Heatmap Architecture")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = MAHALaneDetector(video_path)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print()
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Detected {results['lane_count']} lane(s):")
    for l in results['lanes']:
        print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
              f"({l['direction_angle']}°, conf={l['confidence']})")
    print(f"\n  Output: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
