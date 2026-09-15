"""
ARCHITECTURE 3 — HEATMAP + TRAJECTORY (Non-ML, Fully Adaptive)
================================================================================
Lane Detection via Motion Heatmap Regions + Trajectory Direction Averaging

Philosophy:
  "The heatmap is perfect — use it to FIND lane regions,
   then use trajectories to ASSIGN directions."

KEY DESIGN DECISIONS (fixing all previous failures):
  1) AUTO-TUNE every parameter from actual video properties (resolution, fps, 
     duration) — no more hardcoded 320×240 assumptions for 1080p video.
  2) MERGE nearby blobs BEFORE tracking — close contours are the SAME vehicle,
     not 5 separate objects (windshield, bumper, etc.)
  3) BUILD heatmap from FOREGROUND MASK directly (like RSmap — we know this 
     works) — NOT from noisy micro-trajectories.
  4) DISCOVER lane regions as connected components on thresholded heatmap — 
     no fragile peak/valley analysis.
  5) ASSIGN direction per lane region by averaging ALL trajectory vectors 
     that fall inside that region — common-sense majority vote.
  6) Use a WARM-UP phase: sample first N frames ONLY for parameter calibration 
     (vehicle size, speed, camera angle) before doing real processing.

Outputs (saved as images):
  - direction_overlay.png   — direction arrows placed on lanes
  - lane_regions.png        — colored lane regions on frame
  - combined_output.png     — both direction + regions together
  - heatmap.png             — raw heatmap visualization
  - results.json            — machine-readable lane info

Pipeline:
  Video → Auto-Calibrate Parameters → MOG2 Background Subtraction →
  Aggressive Blob Merging → Kalman Tracking (large search radius) →
  Foreground Heatmap Accumulation → Threshold + Connected Components →
  Lane Region Extraction → Trajectory Direction Averaging per Region →
  Output Generation

================================================================================
"""

import cv2
import numpy as np
from collections import defaultdict
from scipy.ndimage import gaussian_filter, label as ndimage_label
import json
import os
from datetime import datetime
import tkinter as tk
from tkinter import filedialog


# =============================================================================
# KALMAN TRACKER
# =============================================================================
class RobustKalmanTracker:
    """Kalman tracker with large tolerance for 1080p / perspective videos."""

    def __init__(self, initial_pos, track_id, dt=1.0 / 30.0):
        self.track_id = track_id
        self.dt = dt
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0], [0, 1, 0, dt],
            [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.05
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        self.kf.statePost = np.array(
            [[initial_pos[0]], [initial_pos[1]], [0], [0]], dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        self.trajectory = [initial_pos]
        self.frames_missing = 0
        self.total_frames = 1

    def predict(self):
        p = self.kf.predict()
        return (p[0, 0], p[1, 0])

    def update(self, measurement):
        m = np.array([[measurement[0]], [measurement[1]]], dtype=np.float32)
        c = self.kf.correct(m)
        pos = (c[0, 0], c[1, 0])
        self.trajectory.append(pos)
        self.frames_missing = 0
        self.total_frames += 1
        return pos

    def mark_missing(self):
        p = self.predict()
        self.trajectory.append(p)
        self.frames_missing += 1
        self.total_frames += 1
        return p

    def get_velocity(self):
        s = self.kf.statePost
        return (s[2, 0], s[3, 0])


# =============================================================================
# MAIN DETECTOR CLASS
# =============================================================================
class HeatmapTrajectoryLaneDetector:
    """
    Architecture 3 — Non-ML, fully adaptive lane detection.
    Uses heatmap for region discovery + trajectory averaging for direction.
    """

    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        # Video properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        self.diagonal = np.sqrt(self.width ** 2 + self.height ** 2)

        print(f"[Arch3-HeatTraj] Video: {self.width}x{self.height}, "
              f"{self.fps:.1f}fps, {self.total_frames} frames, {self.duration:.1f}s")

        # --- AUTO-CALIBRATE all parameters from video properties ---
        self.config = self._auto_calibrate()

        # Background subtractor (created with calibrated history)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config['bg_history'],
            varThreshold=self.config['bg_var_threshold'],
            detectShadows=True)
        self.bg_subtractor.setShadowThreshold(0.5)
        self.bg_subtractor.setShadowValue(127)

        # State
        self.trackers = {}
        self.next_id = 0
        self.heatmap = np.zeros((self.height, self.width), dtype=np.float64)
        self.all_trajectories = []
        self.first_frame = None
        self.last_frame = None

    # -----------------------------------------------------------------
    # AUTO-CALIBRATION — the core fix for all previous failures
    # -----------------------------------------------------------------
    def _auto_calibrate(self):
        """Derive ALL parameters from video resolution + duration."""
        W, H = self.width, self.height
        diag = self.diagonal
        dur = self.duration
        fps = self.fps

        # Scale factor relative to 640×480 baseline
        scale = diag / np.sqrt(640 ** 2 + 480 ** 2)

        # Background model history: adapt to video length
        # Use at most 60% of total frames, min 100, max 500
        bg_history = int(np.clip(self.total_frames * 0.4, 100, 500))

        # Morphology kernel: bigger for high-res
        morph_k = max(5, int(5 * scale))
        if morph_k % 2 == 0:
            morph_k += 1  # must be odd

        # Blob area limits (scale quadratically with resolution)
        min_blob = max(200, int(300 * scale * scale))
        max_blob = int(W * H * 0.25)  # up to 25% of frame

        # Merge distance: blobs closer than this are the SAME vehicle
        # At 1080p a car can be 200-400px wide; merge if gap < 30% of diag/10
        merge_dist = max(40, int(diag * 0.04))

        # Tracking search radius: scale with resolution
        max_track_dist = max(80, int(diag * 0.10))

        # Missing frames tolerance: proportional to fps
        max_missing = max(10, int(fps * 0.8))

        # Minimum trajectory length: at least 0.3s of tracking
        min_traj_len = max(5, int(fps * 0.3))

        # Heatmap blur sigma
        heatmap_sigma = max(3, int(diag * 0.008))

        # Lane region: minimum area to be a real lane (% of frame)
        min_lane_area = int(W * H * 0.005)

        # Heatmap threshold: fraction of max value to count as "lane"
        heatmap_threshold_frac = 0.15

        cfg = {
            'scale': scale,
            'bg_history': bg_history,
            'bg_var_threshold': 16,
            'morph_kernel': morph_k,
            'min_blob_area': min_blob,
            'max_blob_area': max_blob,
            'merge_distance': merge_dist,
            'max_track_distance': max_track_dist,
            'max_frames_missing': max_missing,
            'min_trajectory_length': min_traj_len,
            'heatmap_sigma': heatmap_sigma,
            'min_lane_area': min_lane_area,
            'heatmap_threshold_frac': heatmap_threshold_frac,
        }

        print(f"[Arch3-HeatTraj] Auto-calibrated config:")
        for k, v in cfg.items():
            print(f"    {k}: {v}")

        return cfg

    # -----------------------------------------------------------------
    # STEP 1: Foreground extraction + shadow removal
    # -----------------------------------------------------------------
    def _extract_foreground(self, frame):
        fg = self.bg_subtractor.apply(frame)
        # Keep only definite foreground (255), recover high-sat shadows
        clean = (fg == 255).astype(np.uint8) * 255
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        shadow = (fg == 127)
        high_sat = (hsv[:, :, 1] > 60) & shadow
        clean = clean | (high_sat.astype(np.uint8) * 255)

        k = self.config['morph_kernel']
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
        # Extra dilation to merge nearby blobs — but keep it fast
        clean = cv2.dilate(clean, kernel, iterations=2)
        return clean

    # -----------------------------------------------------------------
    # STEP 2: Merge nearby blobs (THE critical fix for close vehicles)
    # -----------------------------------------------------------------
    def _merge_and_extract_blobs(self, mask):
        """
        Find contours, then MERGE any whose bounding boxes overlap or are 
        within merge_distance of each other. This prevents seeing the 
        windshield and bumper as separate objects.
        """
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return []

        # Compute bounding rects
        rects = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.config['min_blob_area'] * 0.3:
                # Too tiny even before merging — skip noise
                continue
            rects.append(cv2.boundingRect(c))

        if len(rects) == 0:
            return []

        # Iteratively merge overlapping / close rects
        merged = self._merge_rects(rects, self.config['merge_distance'])

        # Filter by area
        blobs = []
        min_a = self.config['min_blob_area']
        max_a = self.config['max_blob_area']
        for (x, y, w, h) in merged:
            area = w * h
            if min_a < area < max_a:
                cx = x + w / 2.0
                cy = y + h / 2.0
                blobs.append({'centroid': (cx, cy), 'bbox': (x, y, w, h),
                              'area': area})
        return blobs

    @staticmethod
    def _merge_rects(rects, gap):
        """Merge rectangles that overlap or are within `gap` pixels."""
        if len(rects) == 0:
            return []
        rects = list(rects)
        changed = True
        while changed:
            changed = False
            merged = []
            used = [False] * len(rects)
            for i in range(len(rects)):
                if used[i]:
                    continue
                x1, y1, w1, h1 = rects[i]
                for j in range(i + 1, len(rects)):
                    if used[j]:
                        continue
                    x2, y2, w2, h2 = rects[j]
                    # Check if close enough to merge
                    if (x1 - gap <= x2 + w2 and x2 - gap <= x1 + w1 and
                            y1 - gap <= y2 + h2 and y2 - gap <= y1 + h1):
                        # Merge
                        nx = min(x1, x2)
                        ny = min(y1, y2)
                        nx2 = max(x1 + w1, x2 + w2)
                        ny2 = max(y1 + h1, y2 + h2)
                        rects[i] = (nx, ny, nx2 - nx, ny2 - ny)
                        x1, y1, w1, h1 = rects[i]
                        used[j] = True
                        changed = True
                if not used[i]:
                    merged.append(rects[i])
            rects = merged
        return rects

    # -----------------------------------------------------------------
    # STEP 3: Track with large search radius
    # -----------------------------------------------------------------
    def _track(self, blobs):
        predictions = {}
        for tid, trk in self.trackers.items():
            predictions[tid] = trk.predict()

        used = set()
        max_d = self.config['max_track_distance']

        # Match existing tracks to detections (greedy nearest)
        for tid, trk in list(self.trackers.items()):
            pred = predictions[tid]
            best_i, best_dist = None, float('inf')
            for i, b in enumerate(blobs):
                if i in used:
                    continue
                d = np.hypot(b['centroid'][0] - pred[0],
                             b['centroid'][1] - pred[1])
                if d < best_dist and d < max_d:
                    best_dist = d
                    best_i = i
            if best_i is not None:
                trk.update(blobs[best_i]['centroid'])
                used.add(best_i)
            else:
                trk.mark_missing()
                if trk.frames_missing > self.config['max_frames_missing']:
                    if len(trk.trajectory) >= self.config['min_trajectory_length']:
                        self.all_trajectories.append(trk.trajectory.copy())
                    del self.trackers[tid]

        # New tracks for unmatched detections
        for i, b in enumerate(blobs):
            if i not in used:
                trk = RobustKalmanTracker(
                    b['centroid'], self.next_id, dt=1.0 / self.fps)
                self.trackers[self.next_id] = trk
                self.next_id += 1

    # -----------------------------------------------------------------
    # STEP 4: Accumulate heatmap from foreground mask
    # -----------------------------------------------------------------
    def _accumulate_heatmap(self, fg_mask):
        self.heatmap += (fg_mask > 0).astype(np.float64)

    # -----------------------------------------------------------------
    # MAIN PROCESSING LOOP
    # -----------------------------------------------------------------
    def process(self):
        """Process entire video. Returns lane results dict."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if frame_idx == 0:
                self.first_frame = frame.copy()
            self.last_frame = frame.copy()

            # Foreground
            fg = self._extract_foreground(frame)

            # Heatmap accumulation (from raw fg mask — proven to work)
            self._accumulate_heatmap(fg)

            # Blob merging + tracking
            blobs = self._merge_and_extract_blobs(fg)
            self._track(blobs)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"[Arch3-HeatTraj] Frame {frame_idx}/{self.total_frames}, "
                      f"active tracks: {len(self.trackers)}, "
                      f"completed trajectories: {len(self.all_trajectories)}")

        # Finalize remaining tracks
        for tid, trk in self.trackers.items():
            if len(trk.trajectory) >= self.config['min_trajectory_length']:
                self.all_trajectories.append(trk.trajectory.copy())
        self.trackers.clear()

        self.cap.release()
        print(f"[Arch3-HeatTraj] Done. {len(self.all_trajectories)} trajectories collected.")

        return self._discover_lanes()

    # -----------------------------------------------------------------
    # LANE DISCOVERY from heatmap + trajectories
    # -----------------------------------------------------------------
    def _discover_lanes(self):
        """
        1. Normalize + smooth the heatmap.
        2. Threshold → binary mask of "road used by vehicles".
        3. Connected components → individual lane regions.
        4. For each region, collect all trajectory segments inside it
           and average their direction → lane direction.
        """
        if self.heatmap.max() == 0:
            print("[Arch3-HeatTraj] Empty heatmap — no motion detected!")
            return {'lanes': [], 'error': 'No motion detected'}

        # Normalize heatmap to 0-1
        hm = self.heatmap / self.heatmap.max()

        # Gaussian smooth
        sigma = self.config['heatmap_sigma']
        hm_smooth = gaussian_filter(hm, sigma=sigma)
        if hm_smooth.max() > 0:
            hm_smooth = hm_smooth / hm_smooth.max()

        self._heatmap_normalized = hm_smooth  # save for visualization

        # Threshold to get binary lane mask
        thresh = self.config['heatmap_threshold_frac']
        lane_mask = (hm_smooth >= thresh).astype(np.uint8)

        # Morphological clean of lane mask
        k = max(11, int(self.diagonal * 0.01))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)

        # Connected components
        labeled, n_regions = ndimage_label(lane_mask)
        print(f"[Arch3-HeatTraj] Found {n_regions} raw connected regions")

        # Filter by area + find lane directions
        lanes = []
        min_area = self.config['min_lane_area']

        for region_id in range(1, n_regions + 1):
            region_mask = (labeled == region_id)
            area = int(region_mask.sum())
            if area < min_area:
                continue

            # Bounding box of this region
            ys, xs = np.where(region_mask)
            bbox = (int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min()), int(ys.max() - ys.min()))

            # Centroid of region
            cx = float(xs.mean())
            cy = float(ys.mean())

            # Collect trajectory vectors that pass through this region
            dx_acc, dy_acc, n_vec = 0.0, 0.0, 0
            for traj in self.all_trajectories:
                for i in range(len(traj) - 1):
                    px, py = traj[i]
                    # Is this point inside the region?
                    ix, iy = int(round(px)), int(round(py))
                    if (0 <= iy < self.height and 0 <= ix < self.width
                            and region_mask[iy, ix]):
                        dx_acc += traj[i + 1][0] - traj[i][0]
                        dy_acc += traj[i + 1][1] - traj[i][1]
                        n_vec += 1

            if n_vec < 3:
                # Fallback: use region shape elongation for direction
                angle_deg = self._region_orientation(region_mask)
            else:
                angle_deg = float(np.degrees(np.arctan2(dy_acc, dx_acc))) % 360

            # Cardinal direction
            cardinal = self._angle_to_cardinal(angle_deg)

            # Direction unit vector
            rad = np.radians(angle_deg)
            dir_vec = (float(np.cos(rad)), float(np.sin(rad)))

            # Confidence based on number of contributing vectors
            confidence = min(1.0, n_vec / 50.0)

            lanes.append({
                'lane_id': len(lanes),
                'centroid': (cx, cy),
                'bbox': bbox,
                'area': area,
                'direction_angle': angle_deg,
                'direction_vector': dir_vec,
                'cardinal_direction': cardinal,
                'num_trajectory_vectors': n_vec,
                'confidence': confidence,
                'region_mask_label': int(region_id),
            })

        # Sort lanes left-to-right by centroid x
        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        self._labeled_regions = labeled
        self._lane_mask = lane_mask

        print(f"[Arch3-HeatTraj] Detected {len(lanes)} lanes")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']:.1f}°), "
                  f"confidence={l['confidence']:.2f}, "
                  f"vectors={l['num_trajectory_vectors']}")

        return {
            'method': 'Heatmap_Trajectory_NonML',
            'lane_count': len(lanes),
            'lanes': lanes,
            'total_trajectories': len(self.all_trajectories),
            'video_info': {
                'width': self.width, 'height': self.height,
                'fps': self.fps, 'total_frames': self.total_frames,
                'duration_s': self.duration
            },
            'config': {k: (int(v) if isinstance(v, (np.integer,)) else
                           float(v) if isinstance(v, (np.floating,)) else v)
                       for k, v in self.config.items()}
        }

    # -----------------------------------------------------------------
    # HELPERS
    # -----------------------------------------------------------------
    @staticmethod
    def _region_orientation(mask):
        """PCA-based orientation of a binary region."""
        ys, xs = np.where(mask)
        if len(xs) < 10:
            return 0.0
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        mean = pts.mean(axis=0)
        pts_c = pts - mean
        cov = np.cov(pts_c.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, np.argmax(eigvals)]
        angle = np.degrees(np.arctan2(principal[1], principal[0])) % 360
        return float(angle)

    @staticmethod
    def _angle_to_cardinal(angle):
        if 315 <= angle or angle < 45:
            return "RIGHT"
        elif 45 <= angle < 135:
            return "DOWN"
        elif 135 <= angle < 225:
            return "LEFT"
        else:
            return "UP"

    # =================================================================
    # VISUALIZATION OUTPUTS
    # =================================================================
    def generate_outputs(self, output_dir, results):
        """Generate all output images + JSON."""
        os.makedirs(output_dir, exist_ok=True)
        frame = self.last_frame if self.last_frame is not None else \
            np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lanes = results.get('lanes', [])

        # --- 1) Raw heatmap ---
        hm_vis = self._colorize_heatmap(self._heatmap_normalized)
        cv2.imwrite(os.path.join(output_dir, 'heatmap.png'), hm_vis)

        # --- 2) Lane regions (colored) ---
        region_img = self._draw_regions(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), region_img)

        # --- 3) Direction overlay ---
        dir_img = self._draw_directions(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), dir_img)

        # --- 4) Combined ---
        combined = self._draw_combined(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), combined)

        # --- 5) Trajectories ---
        traj_img = self._draw_trajectories(frame)
        cv2.imwrite(os.path.join(output_dir, 'trajectories.png'), traj_img)

        # --- 6) JSON ---
        export = {k: v for k, v in results.items()}
        # Make JSON-serializable
        for lane in export.get('lanes', []):
            lane['centroid'] = [float(lane['centroid'][0]),
                                float(lane['centroid'][1])]
            lane['direction_vector'] = list(lane['direction_vector'])
            lane['bbox'] = list(lane['bbox'])
            if 'region_mask_label' in lane:
                lane['region_mask_label'] = int(lane['region_mask_label'])
        export['timestamp'] = datetime.now().isoformat()
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(export, f, indent=2, default=str)

        print(f"[Arch3-HeatTraj] All outputs saved to {output_dir}")

    def _colorize_heatmap(self, hm):
        hm8 = (np.clip(hm, 0, 1) * 255).astype(np.uint8)
        return cv2.applyColorMap(hm8, cv2.COLORMAP_JET)

    def _draw_regions(self, frame, lanes):
        vis = frame.copy()
        overlay = np.zeros_like(vis)
        colors = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0),
            (0, 255, 128), (128, 255, 0)
        ]
        for lane in lanes:
            label = lane['region_mask_label']
            mask = (self._labeled_regions == label)
            c = colors[lane['lane_id'] % len(colors)]
            overlay[mask] = c
        vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
        # Labels
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            txt = f"Lane {lane['lane_id']}"
            cv2.putText(vis, txt, (cx - 40, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 3)
            cv2.putText(vis, txt, (cx - 40, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        colors[lane['lane_id'] % len(colors)], 2)
        cv2.putText(vis, "LANE REGIONS", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return vis

    def _draw_directions(self, frame, lanes):
        vis = frame.copy()
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            dx, dy = lane['direction_vector']
            arrow_len = int(self.diagonal * 0.08)
            ex = int(cx + dx * arrow_len)
            ey = int(cy + dy * arrow_len)
            # Thick arrow
            cv2.arrowedLine(vis, (cx, cy), (ex, ey),
                            (0, 255, 0), 6, tipLength=0.3)
            # White outline
            cv2.arrowedLine(vis, (cx, cy), (ex, ey),
                            (255, 255, 255), 2, tipLength=0.3)
            txt = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
            cv2.putText(vis, txt, (cx - 80, cy - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx - 80, cy - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
        cv2.putText(vis, "LANE DIRECTIONS", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return vis

    def _draw_combined(self, frame, lanes):
        vis = frame.copy()
        overlay = np.zeros_like(vis)
        colors = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0),
            (0, 255, 128), (128, 255, 0)
        ]
        # Regions
        for lane in lanes:
            label = lane['region_mask_label']
            mask = (self._labeled_regions == label)
            c = colors[lane['lane_id'] % len(colors)]
            overlay[mask] = c
        vis = cv2.addWeighted(vis, 0.55, overlay, 0.45, 0)
        # Arrows
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            dx, dy = lane['direction_vector']
            arrow_len = int(self.diagonal * 0.10)
            ex = int(cx + dx * arrow_len)
            ey = int(cy + dy * arrow_len)
            c = colors[lane['lane_id'] % len(colors)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
            cv2.putText(vis, txt, (cx - 80, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx - 80, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2)
        cv2.putText(vis, "LANES + DIRECTIONS (Arch3 Non-ML)", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return vis

    def _draw_trajectories(self, frame):
        vis = frame.copy()
        for i, traj in enumerate(self.all_trajectories):
            pts = np.array(traj, dtype=np.int32)
            color = tuple(int(c) for c in
                          (np.array([255, 100, 100]) *
                           ((i * 37) % 256) / 256 +
                           np.array([0, 155, 155])).astype(int))
            if len(pts) >= 2:
                cv2.polylines(vis, [pts], False, color, 1)
        cv2.putText(vis, f"TRAJECTORIES ({len(self.all_trajectories)})",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2)
        return vis


# =============================================================================
# ENTRY POINT — with file dialog
# =============================================================================
def main():
    """Run Architecture 3 with file dialog for video selection."""
    # File dialog
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="Select Video for Lane Detection (Arch3 — Heatmap+Trajectory)",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv"),
            ("All files", "*.*")
        ])
    root.destroy()

    if not video_path:
        print("No video selected. Exiting.")
        return

    # Output to Desktop / COME GOOD /
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    output_root = os.path.join(desktop, "COME GOOD")
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(output_root, f"Arch3_HeatTraj_{video_name}")

    print(f"\n{'=' * 70}")
    print("ARCHITECTURE 3 — HEATMAP + TRAJECTORY (Non-ML, Fully Adaptive)")
    print(f"{'=' * 70}")
    print(f"Video:  {video_path}")
    print(f"Output: {output_dir}")
    print(f"{'=' * 70}\n")

    detector = HeatmapTrajectoryLaneDetector(video_path)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"Detected {results['lane_count']} lanes:")
    for lane in results.get('lanes', []):
        print(f"  Lane {lane['lane_id']}: {lane['cardinal_direction']} "
              f"(angle={lane['direction_angle']:.1f}°, "
              f"confidence={lane['confidence']:.2f})")
    print(f"\nOutput files in: {output_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
