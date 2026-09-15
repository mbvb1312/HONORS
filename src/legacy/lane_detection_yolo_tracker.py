"""
ARCHITECTURE 4 — YOLO + SMART TRACKER + HEATMAP LANE DISCOVERY
================================================================================
Lane Detection via YOLOv8 Object Detection + IoU Tracking + Heatmap Regions

Philosophy:
  "Let a pretrained detector find WHOLE vehicles (no training needed),
   track them properly, build a heatmap from their paths, and discover
   lane regions + directions from that heatmap."

WHY YOLO FIXES THE CORE PROBLEM:
  Background subtraction (MOG2) sees the windshield, roof, and bumper as
  SEPARATE blobs when cars are close to the camera. YOLOv8 outputs a single
  bounding box per vehicle regardless of distance or angle — that's exactly
  what we need.

  We use the pretrained `yolov8n.pt` (nano) — no training, no fine-tuning,
  just inference. It detects cars, trucks, buses, motorcycles out of the box.

DESIGN:
  1) YOLOv8 detects vehicles → one box per vehicle, always.
  2) IoU-based tracker links detections across frames → stable trajectories.
  3) Heatmap is built from tracked centroid paths (not from raw foreground).
  4) Lane regions = connected components on thresholded heatmap.
  5) Direction per lane = average trajectory direction inside that region.
  6) All parameters auto-tuned from video resolution/duration.

Outputs:
  - direction_overlay.png   — arrows on each lane
  - lane_regions.png        — colored lane regions
  - combined_output.png     — regions + arrows together
  - heatmap.png             — centroid heatmap
  - trajectories.png        — all tracked vehicle paths
  - results.json            — machine-readable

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

# YOLOv8 — import at top level so error is immediate if missing
try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed. Run: pip install ultralytics")
    raise


# =============================================================================
# IoU TRACKER — links YOLO detections across frames
# =============================================================================
class IoUTracker:
    """Simple IoU-based multi-object tracker. No Kalman needed since YOLO
    gives clean detections every frame."""

    def __init__(self, iou_threshold=0.15, max_age=15):
        self.iou_threshold = iou_threshold
        self.max_age = max_age  # frames before a lost track is deleted
        self.tracks = {}  # id -> track info
        self.next_id = 0

    def update(self, detections):
        """
        Args:
            detections: list of (x1, y1, x2, y2, conf, cls)
        Returns:
            matched: list of (track_id, (x1,y1,x2,y2))
        """
        if len(self.tracks) == 0:
            # First frame or all tracks lost — create new
            matched = []
            for det in detections:
                x1, y1, x2, y2 = det[:4]
                tid = self._create_track(x1, y1, x2, y2)
                matched.append((tid, (x1, y1, x2, y2)))
            return matched

        # Compute IoU between all tracks and all detections
        track_ids = list(self.tracks.keys())
        track_boxes = [self.tracks[tid]['box'] for tid in track_ids]

        # Also use centroid distance as fallback for low-IoU but close objects
        det_boxes = [d[:4] for d in detections]

        iou_matrix = self._compute_iou_matrix(track_boxes, det_boxes)
        dist_matrix = self._compute_dist_matrix(track_boxes, det_boxes)

        # Greedy matching: best IoU first
        used_tracks = set()
        used_dets = set()
        matches = []

        # Sort all (track, det) pairs by IoU descending
        pairs = []
        for i in range(len(track_ids)):
            for j in range(len(detections)):
                pairs.append((iou_matrix[i, j], dist_matrix[i, j], i, j))
        pairs.sort(key=lambda p: p[0], reverse=True)

        for iou_val, dist_val, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            # Accept if IoU > threshold OR distance is very close
            max_dist = max(
                self.tracks[track_ids[ti]]['box'][2] -
                self.tracks[track_ids[ti]]['box'][0],
                self.tracks[track_ids[ti]]['box'][3] -
                self.tracks[track_ids[ti]]['box'][1]) * 2
            if iou_val >= self.iou_threshold or dist_val < max_dist:
                matches.append((ti, di))
                used_tracks.add(ti)
                used_dets.add(di)

        # Update matched tracks
        matched_output = []
        for ti, di in matches:
            tid = track_ids[ti]
            x1, y1, x2, y2 = detections[di][:4]
            trk = self.tracks[tid]
            trk['box'] = (x1, y1, x2, y2)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            trk['trajectory'].append((cx, cy))
            trk['age'] = 0
            matched_output.append((tid, (x1, y1, x2, y2)))

        # Age unmatched tracks
        for i, tid in enumerate(track_ids):
            if i not in used_tracks:
                self.tracks[tid]['age'] += 1

        # Remove old tracks
        to_del = [tid for tid, trk in self.tracks.items()
                  if trk['age'] > self.max_age]
        for tid in to_del:
            del self.tracks[tid]

        # Create new tracks for unmatched detections
        for j in range(len(detections)):
            if j not in used_dets:
                x1, y1, x2, y2 = detections[j][:4]
                tid = self._create_track(x1, y1, x2, y2)
                matched_output.append((tid, (x1, y1, x2, y2)))

        return matched_output

    def _create_track(self, x1, y1, x2, y2):
        tid = self.next_id
        self.next_id += 1
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        self.tracks[tid] = {
            'box': (x1, y1, x2, y2),
            'trajectory': [(cx, cy)],
            'age': 0
        }
        return tid

    def get_all_trajectories(self, min_length=5):
        """Return all trajectories (including active) with min length."""
        trajs = []
        for tid, trk in self.tracks.items():
            if len(trk['trajectory']) >= min_length:
                trajs.append(trk['trajectory'].copy())
        return trajs

    @staticmethod
    def _compute_iou_matrix(boxes_a, boxes_b):
        n, m = len(boxes_a), len(boxes_b)
        iou = np.zeros((n, m), dtype=np.float32)
        for i, a in enumerate(boxes_a):
            for j, b in enumerate(boxes_b):
                xa = max(a[0], b[0])
                ya = max(a[1], b[1])
                xb = min(a[2], b[2])
                yb = min(a[3], b[3])
                inter = max(0, xb - xa) * max(0, yb - ya)
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                union = area_a + area_b - inter
                iou[i, j] = inter / union if union > 0 else 0
        return iou

    @staticmethod
    def _compute_dist_matrix(boxes_a, boxes_b):
        n, m = len(boxes_a), len(boxes_b)
        dist = np.zeros((n, m), dtype=np.float32)
        for i, a in enumerate(boxes_a):
            ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
            for j, b in enumerate(boxes_b):
                cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                dist[i, j] = np.hypot(ca[0] - cb[0], ca[1] - cb[1])
        return dist


# =============================================================================
# MAIN DETECTOR
# =============================================================================
class YOLOTrackerLaneDetector:
    """
    Architecture 4 — YOLOv8 + IoU Tracker + Heatmap lane discovery.
    No training needed. Uses pretrained YOLOv8 weights.
    """

    # COCO class IDs for vehicles
    VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

    def __init__(self, video_path, model_path=None):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        self.diagonal = np.sqrt(self.width ** 2 + self.height ** 2)

        print(f"[Arch4-YOLO] Video: {self.width}x{self.height}, "
              f"{self.fps:.1f}fps, {self.total_frames} frames, {self.duration:.1f}s")

        # Load YOLO model
        if model_path is None:
            # Try to find yolov8n.pt in common locations
            candidates = [
                os.path.join(os.path.dirname(video_path), 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'yolov8n.pt'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yolov8n.pt'),
                'yolov8n.pt',
            ]
            model_path = None
            for c in candidates:
                if os.path.exists(c):
                    model_path = c
                    break
            if model_path is None:
                # ultralytics will auto-download yolov8n.pt
                model_path = 'yolov8n.pt'

        print(f"[Arch4-YOLO] Loading model: {model_path}")
        self.model = YOLO(model_path)

        # Auto-calibrate
        self.config = self._auto_calibrate()

        # Tracker
        self.tracker = IoUTracker(
            iou_threshold=self.config['iou_threshold'],
            max_age=self.config['max_age'])

        # Heatmap
        self.heatmap = np.zeros((self.height, self.width), dtype=np.float64)
        # Also build a "paintbrush" heatmap from bounding boxes
        self.bbox_heatmap = np.zeros((self.height, self.width), dtype=np.float64)

        self.all_trajectories = []
        self.first_frame = None
        self.last_frame = None

    def _auto_calibrate(self):
        """Derive parameters from video properties."""
        W, H = self.width, self.height
        diag = self.diagonal
        fps = self.fps

        # Process every N-th frame for speed
        # YOLO is heavy — skip frames to stay fast, even short videos
        if self.total_frames > 6000:
            frame_skip = 4
        elif self.total_frames > 3000:
            frame_skip = 3
        else:
            frame_skip = 2  # always skip at least every other frame

        # YOLO confidence threshold
        yolo_conf = 0.25

        # IoU threshold for tracking
        iou_threshold = 0.15

        # Max frames before track is deleted (account for frame_skip)
        max_age = max(15, int(fps * 1.0 / frame_skip))

        # Min trajectory length (in frames)
        min_traj_len = max(3, int(fps * 0.2))

        # Heatmap settings
        heatmap_sigma = max(8, int(diag * 0.02))
        heatmap_line_thickness = max(3, int(diag * 0.005))

        # Lane discovery
        min_lane_area = int(W * H * 0.003)
        heatmap_thresh_frac = 0.10

        cfg = {
            'frame_skip': frame_skip,
            'yolo_conf': yolo_conf,
            'yolo_imgsz': 640,
            'iou_threshold': iou_threshold,
            'max_age': max_age,
            'min_traj_length': min_traj_len,
            'heatmap_sigma': heatmap_sigma,
            'heatmap_line_thickness': heatmap_line_thickness,
            'min_lane_area': min_lane_area,
            'heatmap_thresh_frac': heatmap_thresh_frac,
        }

        print(f"[Arch4-YOLO] Auto-calibrated config:")
        for k, v in cfg.items():
            print(f"    {k}: {v}")

        return cfg

    # -----------------------------------------------------------------
    # DETECTION + TRACKING
    # -----------------------------------------------------------------
    def _detect_vehicles(self, frame):
        """Run YOLOv8 on frame, return vehicle detections as (x1,y1,x2,y2,conf,cls)."""
        results = self.model.predict(
            frame,
            conf=self.config['yolo_conf'],
            imgsz=self.config['yolo_imgsz'],
            verbose=False,
            classes=list(self.VEHICLE_CLASSES)
        )
        dets = []
        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    dets.append((float(x1), float(y1), float(x2), float(y2),
                                 conf, cls))
        return dets

    def _accumulate_heatmap_from_track(self, trajectory, bbox=None):
        """Draw trajectory path on heatmap."""
        if len(trajectory) < 2:
            return
        thickness = self.config['heatmap_line_thickness']
        for i in range(len(trajectory) - 1):
            pt1 = (int(trajectory[i][0]), int(trajectory[i][1]))
            pt2 = (int(trajectory[i + 1][0]), int(trajectory[i + 1][1]))
            cv2.line(self.heatmap, pt1, pt2, 1.0, thickness)

    def _accumulate_bbox_heatmap(self, x1, y1, x2, y2):
        """Paint bounding box footprint on heatmap (paintbrush style)."""
        ix1 = max(0, int(x1))
        iy1 = max(0, int(y1))
        ix2 = min(self.width, int(x2))
        iy2 = min(self.height, int(y2))
        if ix2 > ix1 and iy2 > iy1:
            self.bbox_heatmap[iy1:iy2, ix1:ix2] += 1.0

    # -----------------------------------------------------------------
    # MAIN LOOP
    # -----------------------------------------------------------------
    def process(self):
        """Process entire video. Returns lane results."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        skip = self.config['frame_skip']

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if frame_idx == 0:
                self.first_frame = frame.copy()
            self.last_frame = frame.copy()

            if frame_idx % skip == 0:
                # Detect
                dets = self._detect_vehicles(frame)

                # Track
                matched = self.tracker.update(dets)

                # Accumulate bbox heatmap
                for tid, (x1, y1, x2, y2) in matched:
                    self._accumulate_bbox_heatmap(x1, y1, x2, y2)

            frame_idx += 1
            if frame_idx % 100 == 0:
                n_tracks = len(self.tracker.tracks)
                print(f"[Arch4-YOLO] Frame {frame_idx}/{self.total_frames}, "
                      f"active tracks: {n_tracks}")

        # Collect all trajectories
        min_len = self.config['min_traj_length']
        self.all_trajectories = self.tracker.get_all_trajectories(min_len)

        # Also accumulate centroid-path heatmap from trajectories
        for traj in self.all_trajectories:
            self._accumulate_heatmap_from_track(traj)

        self.cap.release()
        print(f"[Arch4-YOLO] Done. {len(self.all_trajectories)} trajectories.")

        return self._discover_lanes()

    # -----------------------------------------------------------------
    # LANE DISCOVERY — same proven approach as Arch3
    # -----------------------------------------------------------------
    def _discover_lanes(self):
        # Combine centroid heatmap and bbox heatmap
        combined = self.heatmap + self.bbox_heatmap * 0.3
        if combined.max() == 0:
            print("[Arch4-YOLO] Empty heatmap!")
            return {'lanes': [], 'error': 'No motion detected'}

        hm = combined / combined.max()
        sigma = self.config['heatmap_sigma']
        hm_smooth = gaussian_filter(hm, sigma=sigma)
        if hm_smooth.max() > 0:
            hm_smooth = hm_smooth / hm_smooth.max()
        self._heatmap_normalized = hm_smooth

        # Threshold
        thresh = self.config['heatmap_thresh_frac']
        lane_mask = (hm_smooth >= thresh).astype(np.uint8)

        # Morphological clean
        k = max(15, int(self.diagonal * 0.012))
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_CLOSE, kernel)
        lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)

        labeled, n_regions = ndimage_label(lane_mask)
        print(f"[Arch4-YOLO] Found {n_regions} raw regions")

        lanes = []
        min_area = self.config['min_lane_area']

        for region_id in range(1, n_regions + 1):
            region_mask = (labeled == region_id)
            area = int(region_mask.sum())
            if area < min_area:
                continue

            ys, xs = np.where(region_mask)
            bbox = (int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min()), int(ys.max() - ys.min()))
            cx, cy = float(xs.mean()), float(ys.mean())

            # Trajectory direction inside this region
            dx_acc, dy_acc, n_vec = 0.0, 0.0, 0
            for traj in self.all_trajectories:
                for i in range(len(traj) - 1):
                    px, py = traj[i]
                    ix, iy = int(round(px)), int(round(py))
                    if (0 <= iy < self.height and 0 <= ix < self.width
                            and region_mask[iy, ix]):
                        dx_acc += traj[i + 1][0] - traj[i][0]
                        dy_acc += traj[i + 1][1] - traj[i][1]
                        n_vec += 1

            if n_vec < 3:
                angle_deg = self._region_orientation(region_mask)
            else:
                angle_deg = float(np.degrees(np.arctan2(dy_acc, dx_acc))) % 360

            cardinal = self._angle_to_cardinal(angle_deg)
            rad = np.radians(angle_deg)
            dir_vec = (float(np.cos(rad)), float(np.sin(rad)))
            confidence = min(1.0, n_vec / 30.0)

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

        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        self._labeled_regions = labeled
        self._lane_mask = lane_mask

        print(f"[Arch4-YOLO] Detected {len(lanes)} lanes")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']:.1f}°), "
                  f"conf={l['confidence']:.2f}, "
                  f"vecs={l['num_trajectory_vectors']}")

        return {
            'method': 'YOLO_Tracker_HeatmapLane',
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

    # helpers
    @staticmethod
    def _region_orientation(mask):
        ys, xs = np.where(mask)
        if len(xs) < 10:
            return 0.0
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        mean = pts.mean(axis=0)
        cov = np.cov((pts - mean).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, np.argmax(eigvals)]
        return float(np.degrees(np.arctan2(principal[1], principal[0])) % 360)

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
    # VISUALIZATION
    # =================================================================
    def generate_outputs(self, output_dir, results):
        os.makedirs(output_dir, exist_ok=True)
        frame = self.last_frame if self.last_frame is not None else \
            np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lanes = results.get('lanes', [])

        # 1) Heatmap
        hm8 = (np.clip(self._heatmap_normalized, 0, 1) * 255).astype(np.uint8)
        hm_vis = cv2.applyColorMap(hm8, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(output_dir, 'heatmap.png'), hm_vis)

        # 2) Lane regions
        region_img = self._draw_regions(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), region_img)

        # 3) Direction overlay
        dir_img = self._draw_directions(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), dir_img)

        # 4) Combined
        combined = self._draw_combined(frame, lanes)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), combined)

        # 5) Trajectories
        traj_img = self._draw_trajectories(frame)
        cv2.imwrite(os.path.join(output_dir, 'trajectories.png'), traj_img)

        # 6) JSON
        export = {k: v for k, v in results.items()}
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

        print(f"[Arch4-YOLO] All outputs saved to {output_dir}")

    def _draw_regions(self, frame, lanes):
        vis = frame.copy()
        overlay = np.zeros_like(vis)
        colors = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0)]
        for lane in lanes:
            label = lane['region_mask_label']
            mask = (self._labeled_regions == label)
            c = colors[lane['lane_id'] % len(colors)]
            overlay[mask] = c
        vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
        for lane in lanes:
            cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
            txt = f"Lane {lane['lane_id']}"
            cv2.putText(vis, txt, (cx - 40, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
            cv2.putText(vis, txt, (cx - 40, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        colors[lane['lane_id'] % len(colors)], 2)
        cv2.putText(vis, "LANE REGIONS (YOLO)", (10, 35),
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
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 0), 6,
                            tipLength=0.3)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 2,
                            tipLength=0.3)
            txt = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
            cv2.putText(vis, txt, (cx - 80, cy - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx - 80, cy - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(vis, "LANE DIRECTIONS (YOLO)", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return vis

    def _draw_combined(self, frame, lanes):
        vis = frame.copy()
        overlay = np.zeros_like(vis)
        colors = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0)]
        for lane in lanes:
            label = lane['region_mask_label']
            mask = (self._labeled_regions == label)
            c = colors[lane['lane_id'] % len(colors)]
            overlay[mask] = c
        vis = cv2.addWeighted(vis, 0.55, overlay, 0.45, 0)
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
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx - 80, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(vis, "LANES + DIRECTIONS (Arch4 YOLO)", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return vis

    def _draw_trajectories(self, frame):
        vis = frame.copy()
        colors_pool = [
            (255, 50, 50), (50, 255, 50), (50, 50, 255),
            (255, 255, 50), (255, 50, 255), (50, 255, 255),
            (200, 100, 50), (50, 200, 100)]
        for i, traj in enumerate(self.all_trajectories):
            pts = np.array(traj, dtype=np.int32)
            c = colors_pool[i % len(colors_pool)]
            if len(pts) >= 2:
                cv2.polylines(vis, [pts], False, c, 2)
                # Draw arrow at end
                if len(pts) >= 3:
                    cv2.arrowedLine(vis,
                                    tuple(pts[-3]), tuple(pts[-1]),
                                    c, 2, tipLength=0.4)
        cv2.putText(vis, f"TRAJECTORIES ({len(self.all_trajectories)}) - YOLO",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2)
        return vis


# =============================================================================
# ENTRY POINT — with file dialog
# =============================================================================
def main():
    """Run Architecture 4 with file dialog."""
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="Select Video for Lane Detection (Arch4 — YOLO + Tracker)",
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
    output_dir = os.path.join(output_root, f"Arch4_YOLO_{video_name}")

    print(f"\n{'=' * 70}")
    print("ARCHITECTURE 4 — YOLO + SMART TRACKER + HEATMAP LANE DISCOVERY")
    print(f"{'=' * 70}")
    print(f"Video:  {video_path}")
    print(f"Output: {output_dir}")
    print(f"{'=' * 70}\n")

    detector = YOLOTrackerLaneDetector(video_path)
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
