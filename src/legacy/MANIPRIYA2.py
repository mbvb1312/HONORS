"""
MANIPRIYA2 — RD-Plus: Confidence-Coherence Lane Detection
================================================================================

Intermediate evolution between RD and RD-Pro (MANIPRIYA3).

EVOLUTION PATH:
    MAHA → RD → **RD-Plus (this)** → RD-Pro (MANIPRIYA3)

WHAT THIS ADDS OVER RD:
    1. Confidence × speed-weighted direction field  (noise reduction)
    2. Direction coherence map κ via Rayleigh statistic  (quality signal)
    3. Temporal decay for streaming adaptation  (online capability)
    4. Adaptive circular histogram bin width  (robust peak detection)
    5. Wrong-way vehicle detection  (free application output)

WHAT THIS DOES NOT HAVE (saved for MANIPRIYA3 / RD-Pro):
    ✗ Von Mises Mixture Model  (uses adaptive histogram peaks instead)
    ✗ Guided filter smoothing  (uses Gaussian instead)
    ✗ VDR corridor splitting   (uses prominence-based instead)
    ✗ Global confidence gate Ω (no failure detection)

This serves as the ABLATION BASELINE in the paper:
    - MANIPRIYA3 vs MANIPRIYA2 shows the impact of Von Mises + guided filter
    - MANIPRIYA2 vs RD shows the impact of coherence + confidence weighting

PIPELINE:
    ══════════════════════════════════════════════════════
    Stage 1:  YOLOv8n detection → boxes with conf_k
    Stage 2:  Frame matching (MAHA scoring)
    Stage 3:  Conf × speed-weighted accumulation + temporal decay
       3a:    Density:   D(x,y) += λ^(T−t) · conf_k
       3b:    Direction: Z(x,y) += conf_k · tanh(speed/σ_v) · e^(iφ)
                         N(x,y) += conf_k · tanh(speed/σ_v)
       3c:    Raw dir fields for Gaussian smoothing
    Stage 4:  Gaussian smoothing of density + direction
    Stage 5:  Coherence map κ(x,y) = |Z|/N (Rayleigh statistic)
    Stage 6:  Joint road mask: D_smooth ≥ τ_D AND κ ≥ τ_κ
    Stage 7:  Adaptive circular histogram split
              (coarse → count N_d → fine resolution around peaks)
    Stage 8:  Connected components per direction group
    Stage 9:  Corridor splitting (prominence-based, from MAHA/RD)
    Stage 10: Direction estimation per lane (coherence = mean κ)
    Stage 11: Wrong-way detection: |φ_vehicle − θ_lane|_circ > 90°
    ══════════════════════════════════════════════════════

OUTPUT: Desktop/COME GOOD/MANIPRIYA2_{video}/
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
# FRAME MATCHER (from MAHA — unchanged)
# =============================================================================
class FrameMatcher:
    """
    score(i,j) = 0.6·IoU + 0.4·max(0, 1 − ‖c_i−c_j‖/(2·size))
    """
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
            [(score[i, j], i, j) for i in range(n) for j in range(m)
             if score[i, j] > 0.05], reverse=True)
        for _, i, j in pairs:
            if i in used_p or j in used_c:
                continue
            matches.append((self.prev_dets[i], current_dets[j]))
            used_p.add(i); used_c.add(j)
        self.prev_dets = current_dets
        return matches

    @staticmethod
    def _iou(a, b):
        xa, ya = max(a[0], b[0]), max(a[1], b[1])
        xb, yb = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, xb-xa) * max(0, yb-ya)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / union if union > 0 else 0


# =============================================================================
# MANIPRIYA2 — RD-Plus DETECTOR
# =============================================================================
class MANIPRIYA2Detector:
    """
    RD-Plus: Confidence-Coherence Lane Detection.
    Adds coherence map κ, confidence weighting, temporal decay, and
    adaptive histogram split over base RD.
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

        print(f"[MANIPRIYA2] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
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
        print(f"[MANIPRIYA2] Loading YOLO: {model_path}")
        self.model = YOLO(model_path)

        # ---- Accumulation maps ----
        self.density_map = np.zeros((self.H, self.W), dtype=np.float64)
        # Complex accumulator for coherence: Z = Σ w·e^(iφ)
        self.dir_Z_real = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_Z_imag = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_N = np.zeros((self.H, self.W), dtype=np.float64)
        # Cartesian direction field
        self.dir_x_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_y_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_count_map = np.zeros((self.H, self.W), dtype=np.float64)

        # Auto params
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

        # Parameters
        self.heatmap_sigma = max(8, int(self.diag * 0.015))
        self.dir_sigma = max(6, int(self.diag * 0.012))
        self.min_lane_area = int(self.W * self.H * 0.006)
        self.density_thresh = 0.06 if self.duration < 60 else 0.10
        self.coherence_thresh = 0.35
        self.speed_sigma = 5.0        # σ_v for tanh
        self.temporal_decay = 0.995   # λ per frame

        print(f"[MANIPRIYA2] frame_skip={self.frame_skip}, "
              f"σ_heat={self.heatmap_sigma}, σ_dir={self.dir_sigma}, "
              f"τ_D={self.density_thresh}, τ_κ={self.coherence_thresh}")

    # =================================================================
    # STAGE 1: DETECTION
    # =================================================================
    def _detect(self, frame):
        results = self.model.predict(
            frame, conf=0.25, imgsz=640, verbose=False,
            classes=list(self.VEHICLE_CLASSES))
        boxes = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    boxes.append((float(x1), float(y1), float(x2), float(y2), conf))
        return boxes

    # =================================================================
    # STAGE 3: TEMPORAL DECAY
    # =================================================================
    def _apply_temporal_decay(self):
        lam = self.temporal_decay
        self.density_map *= lam
        self.dir_Z_real *= lam
        self.dir_Z_imag *= lam
        self.dir_N *= lam
        self.dir_x_map *= lam
        self.dir_y_map *= lam
        self.dir_count_map *= lam

    # =================================================================
    # STAGE 3a: CONF-WEIGHTED DENSITY
    # =================================================================
    def _paint_density(self, boxes):
        for (x1, y1, x2, y2, conf) in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(self.W, int(x2)), min(self.H, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                self.density_map[iy1:iy2, ix1:ix2] += conf

    # =================================================================
    # STAGE 3b: CONF × SPEED WEIGHTED DIRECTION
    # =================================================================
    def _paint_direction(self, matches):
        """
        w = conf_k · tanh(speed / σ_v)
        Z(x,y) += w · e^(iφ)
        dir_x(x,y) += w · n̂_x
        """
        for prev, curr in matches:
            cx_p = (prev[0]+prev[2])/2; cy_p = (prev[1]+prev[3])/2
            cx_c = (curr[0]+curr[2])/2; cy_c = (curr[1]+curr[3])/2
            dx, dy = cx_c - cx_p, cy_c - cy_p
            speed = np.hypot(dx, dy)
            if speed < 1.0:
                continue

            conf_k = (prev[4] + curr[4]) / 2.0
            speed_w = np.tanh(speed / self.speed_sigma)
            w = conf_k * speed_w

            nx, ny = dx / speed, dy / speed
            phi = np.arctan2(dy, dx)

            x1 = max(0, int(min(prev[0], curr[0])))
            y1 = max(0, int(min(prev[1], curr[1])))
            x2 = min(self.W, int(max(prev[2], curr[2])))
            y2 = min(self.H, int(max(prev[3], curr[3])))

            if x2 > x1 and y2 > y1:
                self.dir_Z_real[y1:y2, x1:x2] += w * np.cos(phi)
                self.dir_Z_imag[y1:y2, x1:x2] += w * np.sin(phi)
                self.dir_N[y1:y2, x1:x2] += w
                self.dir_x_map[y1:y2, x1:x2] += w * nx
                self.dir_y_map[y1:y2, x1:x2] += w * ny
                self.dir_count_map[y1:y2, x1:x2] += w
                self.displacement_count += 1

    # =================================================================
    # MAIN LOOP
    # =================================================================
    def process(self):
        print(f"[MANIPRIYA2] Processing...")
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
                self._apply_temporal_decay()
                boxes = self._detect(frame)
                self._paint_density(boxes)
                matches = self.matcher.match(boxes)
                self._paint_direction(matches)
            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"[MANIPRIYA2] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")
        self.cap.release()
        print(f"[MANIPRIYA2] Finished. {self.displacement_count} displacements.")
        return self._extract_lanes()

    # =================================================================
    # LANE EXTRACTION (Stages 4–10)
    # =================================================================
    def _extract_lanes(self):
        if self.density_map.max() == 0:
            return {'lanes': [], 'error': 'No detections'}

        # ---- Stage 4: Gaussian smoothing ----
        dm = self.density_map / max(self.density_map.max(), 1e-10)
        dm_smooth = gaussian_filter(dm, sigma=self.heatmap_sigma)
        if dm_smooth.max() > 0:
            dm_smooth /= dm_smooth.max()
        self._density_smooth = dm_smooth

        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        avg_dx = gaussian_filter(avg_dx, sigma=self.dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=self.dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        # ---- Stage 5: Coherence map κ ----
        Z_r_smooth = gaussian_filter(self.dir_Z_real, sigma=self.dir_sigma)
        Z_i_smooth = gaussian_filter(self.dir_Z_imag, sigma=self.dir_sigma)
        N_smooth = gaussian_filter(self.dir_N, sigma=self.dir_sigma)
        N_safe = np.maximum(N_smooth, 1e-10)
        kappa = np.hypot(Z_r_smooth, Z_i_smooth) / N_safe
        kappa = np.clip(kappa, 0, 1)
        self._coherence_map = kappa
        print(f"[MANIPRIYA2] Stage 5: κ mean={kappa[kappa>0].mean():.3f}")

        # ---- Stage 6: Joint road mask ----
        mask_D = (dm_smooth >= self.density_thresh)
        mask_K = (kappa >= self.coherence_thresh)
        road_mask = (mask_D & mask_K).astype(np.uint8)

        k = max(11, int(self.diag * 0.01))
        if k % 2 == 0: k += 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kern)
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, kern)
        self._road_mask = road_mask

        road_pixels = np.sum(road_mask > 0)
        print(f"[MANIPRIYA2] Stage 6: Joint mask  {road_pixels} road pixels")

        if road_pixels < self.min_lane_area:
            return {'lanes': [], 'error': 'Insufficient road area'}

        # ---- Stage 7: Adaptive circular histogram split ----
        angle_map = np.arctan2(avg_dy, avg_dx)
        magnitude_map = np.hypot(avg_dx, avg_dy)
        mag_threshold = 0.02

        has_dir = (road_mask > 0) & (magnitude_map > mag_threshold)
        if np.sum(has_dir) < 100:
            print("[MANIPRIYA2] Sparse direction data, no split")
            directional_masks = [road_mask.astype(bool)]
        else:
            directional_masks = self._adaptive_histogram_split(
                road_mask, angle_map, magnitude_map, kappa, mag_threshold)

        print(f"[MANIPRIYA2] Stage 7: {len(directional_masks)} directional group(s)")

        # ---- Stage 8: CC per group ----
        final_regions = []
        for dmask in directional_masks:
            dmask_u8 = dmask.astype(np.uint8)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_CLOSE, kern)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_OPEN, kern)
            labeled, n_cc = ndimage_label(dmask_u8)
            for cid in range(1, n_cc + 1):
                comp = (labeled == cid)
                if comp.sum() >= self.min_lane_area:
                    # Stage 9: corridor splitting (prominence-based)
                    sub = self._try_split_corridor(comp, dm_smooth)
                    final_regions.extend(sub)

        if len(final_regions) == 0:
            labeled_all, n_all = ndimage_label(road_mask)
            for cid in range(1, n_all + 1):
                comp = (labeled_all == cid)
                if comp.sum() >= self.min_lane_area:
                    final_regions.append(comp)

        print(f"[MANIPRIYA2] {len(final_regions)} lane(s) after CC + split")

        # ---- Stage 10: Direction estimation ----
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
            weight = dm_smooth * mask_f
            total_dx = np.sum(avg_dx * weight)
            total_dy = np.sum(avg_dy * weight)
            mag = np.hypot(total_dx, total_dy)

            if mag > 0.01:
                angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 360
            else:
                angle = self._pca_orientation(rmask)

            # Confidence = mean κ inside lane
            omega_k = float(kappa[rmask].mean())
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
                'coherence': round(min(1.0, omega_k), 3),
                'confidence': round(min(1.0, omega_k), 3),
                'region_label': i + 1,
            })

        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        print(f"[MANIPRIYA2] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}°), κ={l['coherence']}")

        return {
            'method': 'MANIPRIYA2_RD-Plus',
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
    # STAGE 7: ADAPTIVE CIRCULAR HISTOGRAM SPLIT
    # =================================================================
    def _adaptive_histogram_split(self, road_mask, angle_map, magnitude_map,
                                  coherence_map, mag_thresh):
        """
        Two-pass adaptive histogram:
            Pass 1: Coarse 18 bins (20°) → count dominant directions N_d
            Pass 2: Fine resolution Δφ = max(5°, 120°/(N_d·3)) around each peak

        Weighted by magnitude × coherence (not just magnitude like RD).
        """
        has_dir = (road_mask > 0) & (magnitude_map > mag_thresh)
        road_ys, road_xs = np.where(has_dir)
        angles = angle_map[road_ys, road_xs]
        weights = magnitude_map[road_ys, road_xs] * coherence_map[road_ys, road_xs]
        weights = np.maximum(weights, 1e-10)

        # ---- Pass 1: Coarse histogram (20° bins) ----
        n_coarse = 18
        bin_edges_c = np.linspace(-np.pi, np.pi, n_coarse + 1)
        hist_c = np.zeros(n_coarse, dtype=np.float64)
        for a, w in zip(angles, weights):
            idx = int((a + np.pi) / (2 * np.pi) * n_coarse)
            idx = min(idx, n_coarse - 1)
            hist_c[idx] += w

        hist_c_ext = np.concatenate([hist_c[-2:], hist_c, hist_c[:2]])
        hist_c_smooth = uniform_filter1d(hist_c_ext, size=3)[2:-2]

        coarse_peaks, _ = find_peaks(hist_c_smooth,
                                     prominence=0.05 * hist_c_smooth.max(),
                                     distance=2, height=0.08 * hist_c_smooth.max())
        N_d = max(1, len(coarse_peaks))

        if N_d <= 1:
            return [road_mask.astype(bool)]

        # ---- Pass 2: Fine histogram around peaks ----
        delta_phi = max(np.radians(5), np.radians(120) / (N_d * 3))
        n_fine = int(2 * np.pi / delta_phi)
        n_fine = max(18, min(n_fine, 72))
        bin_edges_f = np.linspace(-np.pi, np.pi, n_fine + 1)
        hist_f = np.zeros(n_fine, dtype=np.float64)

        for a, w in zip(angles, weights):
            idx = int((a + np.pi) / (2 * np.pi) * n_fine)
            idx = min(idx, n_fine - 1)
            hist_f[idx] += w

        hist_f_ext = np.concatenate([hist_f[-3:], hist_f, hist_f[:3]])
        hist_f_smooth = uniform_filter1d(hist_f_ext, size=5)[3:-3]

        fine_peaks, _ = find_peaks(hist_f_smooth,
                                   prominence=0.05 * hist_f_smooth.max(),
                                   distance=max(2, n_fine // 12),
                                   height=0.08 * hist_f_smooth.max())

        if len(fine_peaks) == 0:
            return [road_mask.astype(bool)]

        bin_centers = (bin_edges_f[:-1] + bin_edges_f[1:]) / 2
        dominant_angles = bin_centers[fine_peaks]

        print(f"[MANIPRIYA2] Adaptive histogram: coarse N_d={N_d}, "
              f"fine Δφ={np.degrees(delta_phi):.0f}°, "
              f"{len(dominant_angles)} peak(s)")

        if len(dominant_angles) <= 1:
            return [road_mask.astype(bool)]

        # ---- Assign pixels to nearest dominant angle ----
        all_ys, all_xs = np.where(road_mask > 0)
        pixel_angles = angle_map[all_ys, all_xs]
        masks = [np.zeros((self.H, self.W), dtype=bool) for _ in dominant_angles]

        for idx in range(len(all_ys)):
            y, x = all_ys[idx], all_xs[idx]
            pa = pixel_angles[idx]
            best_k, best_d = 0, float('inf')
            for ki, da in enumerate(dominant_angles):
                diff = abs(pa - da)
                if diff > np.pi:
                    diff = 2 * np.pi - diff
                if diff < best_d:
                    best_d = diff
                    best_k = ki
            masks[best_k][y, x] = True

        valid = [m for m in masks if m.sum() >= self.min_lane_area * 0.5]
        return valid if valid else [road_mask.astype(bool)]

    # =================================================================
    # STAGE 9: CORRIDOR SPLITTING (prominence-based, same as RD)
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
        peaks, _ = find_peaks(avg_prof, prominence=0.15, distance=min_d,
                              height=0.2)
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
        for x in np.linspace(x0+10, x1-10,
                             min(10, max(3, (x1-x0)//50))).astype(int):
            col = density[y0:y1+1, x] * mask[y0:y1+1, x].astype(float)
            if col.max() > 0: profiles.append(col)
        return profiles or None

    def _cross_x(self, mask, density, x0, x1, y0, y1):
        profiles = []
        for y in np.linspace(y0+10, y1-10,
                             min(10, max(3, (y1-y0)//50))).astype(int):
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

    # =================================================================
    # STAGE 11: WRONG-WAY DETECTION
    # =================================================================
    @staticmethod
    def detect_wrong_way(vehicle_angle, lane_direction_angle):
        diff = abs(vehicle_angle - lane_direction_angle)
        if diff > 180:
            diff = 360 - diff
        return diff > 90

    # =================================================================
    # HELPERS
    # =================================================================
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

        # 2) Coherence map
        kap8 = (np.clip(self._coherence_map, 0, 1) * 255).astype(np.uint8)
        coh_vis = cv2.applyColorMap(kap8, cv2.COLORMAP_INFERNO)
        cv2.putText(coh_vis, "MANIPRIYA2 - COHERENCE MAP kappa", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'coherence_map.png'), coh_vis)

        # 3) Lane regions
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = \
                COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        cv2.putText(vis, "MANIPRIYA2 - LANE REGIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis)

        # 4) Direction overlay
        vis = frame.copy()
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx*arrow_len), int(cy + dy*arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255,255,255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']} (k={l['coherence']})"
            cv2.putText(vis, txt, (cx-90, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx-90, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        cv2.putText(vis, "MANIPRIYA2 - LANE DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), vis)

        # 5) Combined
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = \
                COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.50, ov, 0.50, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx*arrow_len), int(cy + dy*arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255,255,255), 10,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 6, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']}"
            cv2.putText(vis, txt, (cx-90, cy-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(vis, txt, (cx-90, cy-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        cv2.putText(vis, "MANIPRIYA2 - RD-Plus", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), vis)

        # 6) Direction field
        vis = frame.copy()
        step = max(20, int(self.diag * 0.015))
        for y in range(step, self.H - step, step):
            for x in range(step, self.W - step, step):
                if self._density_smooth[y, x] < self.density_thresh:
                    continue
                ddx, ddy = self._avg_dx[y, x], self._avg_dy[y, x]
                m = np.hypot(ddx, ddy)
                if m < 0.01: continue
                s = int(step * 0.8)
                cv2.arrowedLine(vis, (x, y),
                                (int(x + ddx/m*s), int(y + ddy/m*s)),
                                (0, 255, 0), 1, tipLength=0.4)
        cv2.putText(vis, "MANIPRIYA2 - DIRECTION FIELD", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_field.png'), vis)

        # 7) Direction angle map (HSV)
        mag = np.hypot(self._avg_dx, self._avg_dy)
        angle_norm = ((np.arctan2(self._avg_dy, self._avg_dx) + np.pi) /
                      (2 * np.pi) * 180).astype(np.uint8)
        sat = (np.clip(mag / (mag.max() + 1e-10), 0, 1) * 255).astype(np.uint8)
        val = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        hsv = np.stack([angle_norm, sat, val], axis=-1)
        vis_angle = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.putText(vis_angle, "MANIPRIYA2 - DIRECTION ANGLE MAP", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'direction_angle_map.png'), vis_angle)

        # 8) JSON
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

        print(f"[MANIPRIYA2] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="MANIPRIYA2 (RD-Plus) — Select Video",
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
    output_dir = os.path.join(output_root, f"MANIPRIYA2_{video_name}")

    print()
    print("=" * 70)
    print("  MANIPRIYA2 — RD-Plus: Confidence-Coherence Lane Detection")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = MANIPRIYA2Detector(video_path)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print()
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Detected {results['lane_count']} lane(s):")
    for l in results['lanes']:
        print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
              f"({l['direction_angle']}°, κ={l['coherence']})")
    print(f"\n  Output: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
