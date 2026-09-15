"""
RD — Road Direction-Aware Lane Detection
================================================================================

Evolution of MAHA. Same proven pipeline, ONE critical upgrade:

THE PROBLEM WITH MAHA:
    MAHA builds a density map, thresholds it, runs connected components, and
    THEN assigns direction per region. If opposite-direction lanes are spatially
    adjacent (e.g., a two-way road seen from an overpass), they merge into ONE
    region and the direction gets averaged/confused.

THE FIX IN RD:
    RD uses the direction field to SPLIT the density mask BEFORE running
    connected components. Every pixel on the road gets a direction vote.
    Pixels pointing in roughly opposite directions are forced into separate
    masks — even if they touch spatially. This way, "Lane going UP" and
    "Lane going DOWN" on the same road are NEVER merged.

PIPELINE:
    1. YOLO detects vehicles (same as MAHA)
    2. Frame-to-frame matching → displacement vectors (same as MAHA)
    3. Build density map + direction field (same as MAHA)
    4. ** NEW ** Direction-aware segmentation:
       a. Compute per-pixel direction angle from smoothed direction field
       b. For each pixel on the road mask, determine which "directional group"
          it belongs to (using K-means on angle, K=2..4 auto-detected)
       c. Create separate binary masks per directional group
       d. Run connected components on EACH directional mask separately
    5. Lane direction = average of direction field inside each final region
    6. Corridor splitting (same as MAHA) if needed within a directional group
    7. Output images + JSON → Desktop/COME GOOD/

================================================================================
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label, uniform_filter1d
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
# FRAME-TO-FRAME MATCHER (identical to MAHA)
# =============================================================================
class FrameMatcher:
    def __init__(self, iou_thresh=0.10):
        self.prev_dets = []
        self.iou_thresh = iou_thresh

    def match(self, current_dets):
        if len(self.prev_dets) == 0 or len(current_dets) == 0:
            self.prev_dets = current_dets
            return []
        n, m = len(self.prev_dets), len(current_dets)
        score = np.zeros((n, m), dtype=np.float32)
        for i, a in enumerate(self.prev_dets):
            for j, b in enumerate(current_dets):
                iou = self._iou(a, b)
                ca = ((a[0]+a[2])/2, (a[1]+a[3])/2)
                cb = ((b[0]+b[2])/2, (b[1]+b[3])/2)
                sz = max(a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1], 1)
                ds = max(0, 1.0 - np.hypot(ca[0]-cb[0], ca[1]-cb[1]) / (sz*2))
                score[i, j] = iou * 0.6 + ds * 0.4
        matches, used_p, used_c = [], set(), set()
        pairs = sorted(
            [(score[i,j], i, j) for i in range(n) for j in range(m) if score[i,j]>0.05],
            reverse=True)
        for _, i, j in pairs:
            if i in used_p or j in used_c:
                continue
            matches.append((self.prev_dets[i], current_dets[j]))
            used_p.add(i); used_c.add(j)
        self.prev_dets = current_dets
        return matches

    @staticmethod
    def _iou(a, b):
        xa, ya = max(a[0],b[0]), max(a[1],b[1])
        xb, yb = min(a[2],b[2]), min(a[3],b[3])
        inter = max(0, xb-xa) * max(0, yb-ya)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter/union if union > 0 else 0


# =============================================================================
# RD DETECTOR
# =============================================================================
class RDLaneDetector:
    """
    Road Direction-Aware Lane Detection.
    Key difference from MAHA: direction-aware segmentation splits opposite
    lanes BEFORE connected components, so they never merge.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}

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

        print(f"[RD] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
              f"{self.total_frames} frames, {self.duration:.1f}s")

        # Load YOLO
        if model_path is None:
            for c in [
                os.path.join(os.path.dirname(video_path), 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolov8n.pt'),
                'yolov8n.pt'
            ]:
                if os.path.exists(c):
                    model_path = c
                    break
            if model_path is None:
                model_path = 'yolov8n.pt'

        print(f"[RD] Loading YOLO: {model_path}")
        self.model = YOLO(model_path)

        # Accumulation maps
        self.density_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_x_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_y_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_count_map = np.zeros((self.H, self.W), dtype=np.float64)

        # Frame skip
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

        # Auto params
        self.heatmap_sigma = max(8, int(self.diag * 0.015))
        self.min_lane_area = int(self.W * self.H * 0.006)
        self.density_thresh_frac = 0.06 if self.duration < 60 else 0.10

        print(f"[RD] frame_skip={self.frame_skip}, sigma={self.heatmap_sigma}, "
              f"min_area={self.min_lane_area}, thresh={self.density_thresh_frac}")

    # ---- DETECT ----
    def _detect(self, frame):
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

    # ---- ACCUMULATE ----
    def _paint_density(self, boxes):
        for (x1, y1, x2, y2) in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(self.W, int(x2)), min(self.H, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                self.density_map[iy1:iy2, ix1:ix2] += 1.0

    def _paint_direction(self, matches):
        for prev, curr in matches:
            cx_p = (prev[0]+prev[2])/2;  cy_p = (prev[1]+prev[3])/2
            cx_c = (curr[0]+curr[2])/2;  cy_c = (curr[1]+curr[3])/2
            dx, dy = cx_c - cx_p, cy_c - cy_p
            speed = np.hypot(dx, dy)
            if speed < 1.0:
                continue
            nx, ny = dx/speed, dy/speed
            x1 = max(0, int(min(prev[0], curr[0])))
            y1 = max(0, int(min(prev[1], curr[1])))
            x2 = min(self.W, int(max(prev[2], curr[2])))
            y2 = min(self.H, int(max(prev[3], curr[3])))
            if x2 > x1 and y2 > y1:
                self.dir_x_map[y1:y2, x1:x2] += nx
                self.dir_y_map[y1:y2, x1:x2] += ny
                self.dir_count_map[y1:y2, x1:x2] += 1.0
                self.displacement_count += 1

    # ---- PROCESS ----
    def process(self):
        print(f"[RD] Processing...")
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
                print(f"[RD] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")
        self.cap.release()
        print(f"[RD] Finished. {self.displacement_count} displacements.")
        return self._extract_lanes()

    # =================================================================
    # THE KEY DIFFERENCE: DIRECTION-AWARE LANE EXTRACTION
    # =================================================================
    def _extract_lanes(self):
        if self.density_map.max() == 0:
            return {'lanes': [], 'error': 'No detections'}

        # --- Smooth density ---
        dm = self.density_map / self.density_map.max()
        dm_smooth = gaussian_filter(dm, sigma=self.heatmap_sigma)
        if dm_smooth.max() > 0:
            dm_smooth /= dm_smooth.max()
        self._density_smooth = dm_smooth

        # --- Smooth direction field ---
        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        dir_sigma = self.heatmap_sigma * 1.2
        avg_dx = gaussian_filter(avg_dx, sigma=dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        # --- Road mask (where vehicles drive) ---
        road_mask = (dm_smooth >= self.density_thresh_frac).astype(np.uint8)
        k = max(11, int(self.diag * 0.01))
        if k % 2 == 0: k += 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kern)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kern)
        self._road_mask = road_mask

        # =============================================================
        # DIRECTION-AWARE SPLIT (the upgrade over MAHA)
        #
        # For every pixel on the road mask that has direction info,
        # compute the angle. Then find the dominant direction clusters
        # using circular histogram. Split the road mask into separate
        # masks per dominant direction.
        # =============================================================
        road_ys, road_xs = np.where(road_mask > 0)
        if len(road_ys) == 0:
            return {'lanes': [], 'error': 'No road detected'}

        # Per-pixel angle (only where we have direction data)
        angle_map = np.arctan2(avg_dy, avg_dx)  # radians, -pi..pi
        magnitude_map = np.hypot(avg_dx, avg_dy)

        # Collect angles of all road pixels that have meaningful direction
        mag_threshold = 0.02
        has_dir = (road_mask > 0) & (magnitude_map > mag_threshold)
        dir_ys, dir_xs = np.where(has_dir)

        if len(dir_xs) < 100:
            # Not enough directional data — fall back to density-only
            print("[RD] Sparse direction data, falling back to density-only segmentation")
            directional_masks = [road_mask.astype(bool)]
        else:
            directional_masks = self._split_by_direction(
                road_mask, angle_map, magnitude_map, mag_threshold)

        print(f"[RD] {len(directional_masks)} directional group(s)")

        # --- Connected components within each directional mask ---
        final_regions = []
        for dmask in directional_masks:
            dmask_u8 = dmask.astype(np.uint8)
            # Clean each directional mask
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_CLOSE, kern)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_OPEN, kern)

            labeled, n_cc = ndimage_label(dmask_u8)
            for cid in range(1, n_cc + 1):
                comp = (labeled == cid)
                area = int(comp.sum())
                if area < self.min_lane_area:
                    continue
                # Try density-based splitting within this component
                sub = self._try_split_corridor(comp, dm_smooth)
                final_regions.extend(sub)

        # Fallback if nothing survived
        if len(final_regions) == 0:
            labeled_all, n_all = ndimage_label(road_mask)
            for cid in range(1, n_all + 1):
                comp = (labeled_all == cid)
                if comp.sum() >= self.min_lane_area:
                    final_regions.append(comp)

        print(f"[RD] {len(final_regions)} lane(s) after CC + splitting")

        # --- Build final results ---
        self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
        lanes = []
        for i, rmask in enumerate(final_regions):
            self._final_labeled[rmask] = i + 1
            ys, xs = np.where(rmask)
            cx, cy = float(xs.mean()), float(ys.mean())
            bbox = [int(xs.min()), int(ys.min()),
                    int(xs.max()-xs.min()), int(ys.max()-ys.min())]
            area = int(rmask.sum())

            mask_f = rmask.astype(np.float64)
            total_dx = np.sum(avg_dx * mask_f)
            total_dy = np.sum(avg_dy * mask_f)
            mag = np.hypot(total_dx, total_dy)

            if mag > 0.01:
                angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 360
                confidence = min(1.0, mag / (area * 0.001 + 1))
            else:
                angle = self._pca_orientation(rmask)
                confidence = 0.1

            cardinal = self._to_cardinal(angle)
            rad = np.radians(angle)
            lanes.append({
                'lane_id': i,
                'centroid': [cx, cy],
                'bbox': bbox,
                'area': area,
                'direction_angle': round(angle, 1),
                'direction_vector': [float(np.cos(rad)), float(np.sin(rad))],
                'cardinal_direction': cardinal,
                'confidence': round(min(1.0, confidence), 3),
                'region_label': i + 1,
            })

        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        print(f"[RD] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}°), conf={l['confidence']}")

        return {
            'method': 'RD',
            'lane_count': len(lanes),
            'lanes': lanes,
            'total_displacements': self.displacement_count,
            'video_info': {
                'width': self.W, 'height': self.H,
                'fps': self.fps, 'total_frames': self.total_frames,
                'duration_s': round(self.duration, 1)
            },
        }

    # =================================================================
    # SPLIT ROAD MASK BY DIRECTION (the core innovation)
    # =================================================================
    def _split_by_direction(self, road_mask, angle_map, magnitude_map, mag_thresh):
        """
        Split the road mask into multiple masks based on dominant directions.

        Strategy:
        1. Build a circular histogram of angles on the road.
        2. Find dominant angle peaks (typically 1-3 on any road).
        3. Assign each road pixel to its nearest dominant direction.
        4. Return separate binary masks per direction group.

        This is what prevents opposite-direction lanes from merging.
        """
        has_dir = (road_mask > 0) & (magnitude_map > mag_thresh)

        # Collect weighted angles
        angles = angle_map[has_dir]  # radians -pi..pi
        weights = magnitude_map[has_dir]

        # Build circular histogram (36 bins = 10° each)
        n_bins = 36
        bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        hist = np.zeros(n_bins, dtype=np.float64)
        for a, w in zip(angles, weights):
            idx = int((a + np.pi) / (2 * np.pi) * n_bins)
            idx = min(idx, n_bins - 1)
            hist[idx] += w

        # Smooth the circular histogram (wrap around)
        hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
        hist_smooth = uniform_filter1d(hist_ext, size=5)[3:-3]

        # Find peaks in the circular histogram
        # Use prominence to avoid noise peaks
        peaks, props = find_peaks(hist_smooth, prominence=0.05 * hist_smooth.max(),
                                  distance=3, height=0.08 * hist_smooth.max())

        if len(peaks) == 0:
            return [road_mask.astype(bool)]

        # Get dominant angles (bin centers)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        dominant_angles = bin_centers[peaks]

        print(f"[RD] Dominant direction peaks: {len(peaks)}")
        for p, a in zip(peaks, dominant_angles):
            print(f"    Peak at {np.degrees(a):.0f}° (strength={hist_smooth[p]:.1f})")

        if len(dominant_angles) == 1:
            # Only one direction — no splitting needed
            return [road_mask.astype(bool)]

        # --- Assign each road pixel to nearest dominant direction ---
        # Use angular distance (circular)
        masks = [np.zeros((self.H, self.W), dtype=bool) for _ in dominant_angles]

        road_ys, road_xs = np.where(road_mask > 0)
        pixel_angles = angle_map[road_ys, road_xs]
        pixel_mags = magnitude_map[road_ys, road_xs]

        for idx in range(len(road_ys)):
            y, x = road_ys[idx], road_xs[idx]
            pa = pixel_angles[idx]
            pm = pixel_mags[idx]

            if pm < mag_thresh * 0.5:
                # Very weak direction — assign to nearest dominant based on
                # spatial proximity to already-strong pixels (handled below)
                # For now, assign to nearest dominant angle anyway
                pass

            # Angular distance to each dominant angle
            best_group = 0
            best_dist = float('inf')
            for gi, da in enumerate(dominant_angles):
                # Circular distance
                diff = abs(pa - da)
                if diff > np.pi:
                    diff = 2 * np.pi - diff
                if diff < best_dist:
                    best_dist = diff
                    best_group = gi

            masks[best_group][y, x] = True

        # Filter out masks that are too small
        valid_masks = [m for m in masks if m.sum() >= self.min_lane_area * 0.5]

        if len(valid_masks) == 0:
            return [road_mask.astype(bool)]

        return valid_masks

    # =================================================================
    # CORRIDOR SPLITTING (same logic as MAHA)
    # =================================================================
    def _try_split_corridor(self, corridor_mask, density_smooth):
        ys, xs = np.where(corridor_mask)
        if len(xs) == 0:
            return [corridor_mask]
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        if (y_max - y_min) < 20 or (x_max - x_min) < 20:
            return [corridor_mask]

        mask_f = corridor_mask.astype(np.float64)
        tdx = np.sum(self._avg_dx * mask_f)
        tdy = np.sum(self._avg_dy * mask_f)

        if abs(tdx) >= abs(tdy):
            profiles = self._cross_y(corridor_mask, density_smooth,
                                     x_min, x_max, y_min, y_max)
            axis = 'y'
        else:
            profiles = self._cross_x(corridor_mask, density_smooth,
                                     x_min, x_max, y_min, y_max)
            axis = 'x'

        if profiles is None or len(profiles) == 0:
            return [corridor_mask]

        avg_prof = np.mean(profiles, axis=0)
        if avg_prof.max() == 0:
            return [corridor_mask]
        avg_prof = avg_prof / avg_prof.max()
        avg_prof = uniform_filter1d(avg_prof, size=max(3, len(avg_prof)//20))

        min_d = max(5, len(avg_prof) // 8)
        peaks, _ = find_peaks(avg_prof, prominence=0.15, distance=min_d, height=0.2)

        if len(peaks) <= 1:
            return [corridor_mask]

        valleys = []
        for i in range(len(peaks) - 1):
            seg = avg_prof[peaks[i]:peaks[i+1]+1]
            valleys.append(peaks[i] + np.argmin(seg))

        if axis == 'y':
            return self._split_y(corridor_mask, y_min, valleys)
        else:
            return self._split_x(corridor_mask, x_min, valleys)

    def _cross_y(self, mask, density, x0, x1, y0, y1):
        profiles = []
        for x in np.linspace(x0+10, x1-10, min(10, max(3,(x1-x0)//50))).astype(int):
            col = density[y0:y1+1, x] * mask[y0:y1+1, x].astype(float)
            if col.max() > 0: profiles.append(col)
        return profiles or None

    def _cross_x(self, mask, density, x0, x1, y0, y1):
        profiles = []
        for y in np.linspace(y0+10, y1-10, min(10, max(3,(y1-y0)//50))).astype(int):
            row = density[y, x0:x1+1] * mask[y, x0:x1+1].astype(float)
            if row.max() > 0: profiles.append(row)
        return profiles or None

    def _split_y(self, mask, y_min, valleys):
        subs = []
        bounds = [0] + list(valleys) + [self.H - y_min]
        for i in range(len(bounds)-1):
            s = mask.copy()
            s[:y_min+bounds[i], :] = False
            s[y_min+bounds[i+1]:, :] = False
            if s.sum() >= self.min_lane_area: subs.append(s)
        return subs if subs else [mask]

    def _split_x(self, mask, x_min, valleys):
        subs = []
        bounds = [0] + list(valleys) + [self.W - x_min]
        for i in range(len(bounds)-1):
            s = mask.copy()
            s[:, :x_min+bounds[i]] = False
            s[:, x_min+bounds[i+1]:] = False
            if s.sum() >= self.min_lane_area: subs.append(s)
        return subs if subs else [mask]

    # ---- HELPERS ----
    @staticmethod
    def _pca_orientation(mask):
        ys, xs = np.where(mask)
        if len(xs) < 10: return 0.0
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        cov = np.cov((pts - pts.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        p = eigvecs[:, np.argmax(eigvals)]
        return float(np.degrees(np.arctan2(p[1], p[0])) % 360)

    @staticmethod
    def _to_cardinal(angle):
        if 315 <= angle or angle < 45: return "RIGHT"
        elif 45 <= angle < 135:        return "DOWN"
        elif 135 <= angle < 225:       return "LEFT"
        else:                          return "UP"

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
        arrow_len = int(self.diag * 0.09)

        # 1) Heatmap
        hm8 = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, 'heatmap.png'),
                    cv2.applyColorMap(hm8, cv2.COLORMAP_JET))

        # 2) Lane regions
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4)
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        cv2.putText(vis, "RD - LANE REGIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis)

        # 3) Direction overlay
        vis = frame.copy()
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx*arrow_len), int(cy + dy*arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx,cy), (ex,ey), (255,255,255), 8, tipLength=0.25)
            cv2.arrowedLine(vis, (cx,cy), (ex,ey), c, 5, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']}"
            cv2.putText(vis, txt, (cx-80, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 4)
            cv2.putText(vis, txt, (cx-80, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2)
        cv2.putText(vis, "RD - LANE DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), vis)

        # 4) Combined
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.50, ov, 0.50, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx*arrow_len), int(cy + dy*arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx,cy), (ex,ey), (255,255,255), 10, tipLength=0.25)
            cv2.arrowedLine(vis, (cx,cy), (ex,ey), c, 6, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']}"
            cv2.putText(vis, txt, (cx-90, cy-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 5)
            cv2.putText(vis, txt, (cx-90, cy-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        cv2.putText(vis, "RD - LANES + DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), vis)

        # 5) Direction field
        vis = frame.copy()
        step = max(20, int(self.diag * 0.015))
        for y in range(step, self.H - step, step):
            for x in range(step, self.W - step, step):
                if self._density_smooth[y, x] < self.density_thresh_frac:
                    continue
                ddx, ddy = self._avg_dx[y, x], self._avg_dy[y, x]
                m = np.hypot(ddx, ddy)
                if m < 0.01: continue
                s = int(step * 0.8)
                cv2.arrowedLine(vis, (x, y),
                                (int(x + ddx/m*s), int(y + ddy/m*s)),
                                (0, 255, 0), 1, tipLength=0.4)
        cv2.putText(vis, "RD - DIRECTION FIELD", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_field.png'), vis)

        # 6) Direction angle heatmap (shows the split visually)
        vis_angle = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        mag = np.hypot(self._avg_dx, self._avg_dy)
        angle_norm = ((np.arctan2(self._avg_dy, self._avg_dx) + np.pi) /
                      (2 * np.pi) * 180).astype(np.uint8)
        sat = (np.clip(mag / (mag.max() + 1e-10), 0, 1) * 255).astype(np.uint8)
        val = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        hsv = np.stack([angle_norm, sat, val], axis=-1)
        vis_angle = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.putText(vis_angle, "RD - DIRECTION ANGLE MAP (hue=angle)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'direction_angle_map.png'), vis_angle)

        # 7) JSON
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

        print(f"[RD] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="RD — Select Video for Lane Detection",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv"),
            ("All files", "*.*")])
    root.destroy()

    if not video_path:
        print("No video selected. Exiting.")
        return

    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    output_root = os.path.join(desktop, "COME GOOD")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_root, f"RD_{video_name}")

    print()
    print("=" * 70)
    print("  RD — Road Direction-Aware Lane Detection")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = RDLaneDetector(video_path)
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
