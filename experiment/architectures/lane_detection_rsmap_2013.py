"""
ARCHITECTURE 2 — 2013 PAPER ONLY (Chen & Ellis, 2013)
================================================================================
Lane Detection via Road Score Map (RSmap) and Active Contours

Goal:
- Accurate vehicle detection
- Smooth trajectories via Kalman filtering
- Lane boundaries via RSmap density accumulation
- Works best for high-angle CCTV

Pipeline:
Video → Adaptive GMM Background Model → Shadow Removal → Morphological Cleaning →
Kalman Tracking → Trajectory Extraction → Road Score Map (RSmap) →
Active Contours → Lane Centerlines + Boundaries

Reference: Chen & Ellis, "A Self-Adaptive Gaussian Mixture Model" (2013)
================================================================================
"""

import cv2
import numpy as np
from collections import defaultdict
from scipy.ndimage import gaussian_filter, label as ndimage_label
from scipy.signal import find_peaks
import json
import os
from datetime import datetime


class KalmanTracker:
    """Kalman Filter based tracker for smooth trajectory estimation"""
    
    def __init__(self, initial_pos, track_id, dt=1.0/30.0):
        self.track_id = track_id
        self.dt = dt
        
        # State: [x, y, vx, vy]
        self.kf = cv2.KalmanFilter(4, 2)
        
        # Transition matrix
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        
        # Measurement noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        
        # Initial state
        self.kf.statePost = np.array([
            [initial_pos[0]], [initial_pos[1]], [0], [0]
        ], dtype=np.float32)
        
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        
        # Tracking state
        self.trajectory = [initial_pos]
        self.predicted_trajectory = [initial_pos]
        self.frames_missing = 0
        self.total_frames = 1
        self.bounding_boxes = []
        
    def predict(self):
        """Predict next state"""
        prediction = self.kf.predict()
        return (prediction[0, 0], prediction[1, 0])
    
    def update(self, measurement, bbox=None):
        """Update with measurement"""
        measurement = np.array([[measurement[0]], [measurement[1]]], dtype=np.float32)
        corrected = self.kf.correct(measurement)
        
        pos = (corrected[0, 0], corrected[1, 0])
        self.trajectory.append(pos)
        self.predicted_trajectory.append(pos)
        self.frames_missing = 0
        self.total_frames += 1
        
        if bbox is not None:
            self.bounding_boxes.append(bbox)
        
        return pos
    
    def mark_missing(self):
        """Mark frame as missing - use prediction"""
        prediction = self.predict()
        self.predicted_trajectory.append(prediction)
        self.frames_missing += 1
        self.total_frames += 1
        return prediction
    
    def get_velocity(self):
        """Get current velocity estimate"""
        state = self.kf.statePost
        return (state[2, 0], state[3, 0])


class RSMapLaneDetector2013:
    """
    2013 Chen & Ellis RSmap Framework for Lane Detection
    Focuses on accurate detection, smooth trajectories, and density-based lanes
    """
    
    def __init__(self, config=None):
        """Initialize detector with configuration"""
        self.config = config or self._default_config()
        
        # Adaptive GMM Background Model
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config['gmm_history'],
            varThreshold=self.config['gmm_var_threshold'],
            detectShadows=True
        )
        self.bg_subtractor.setShadowThreshold(self.config['shadow_threshold'])
        self.bg_subtractor.setShadowValue(127)  # Mark shadows as gray
        
        # Tracking state
        self.trackers = {}  # track_id -> KalmanTracker
        self.next_track_id = 0
        self.frame_count = 0
        
        # RSmap accumulation
        self.rsmap = None
        self.rsmap_count = 0
        
        # Results storage
        self.all_trajectories = []
        self.lane_results = {}
        
    def _default_config(self):
        """Default configuration parameters"""
        return {
            # GMM Background
            'gmm_history': 500,
            'gmm_var_threshold': 16,
            'shadow_threshold': 0.5,
            
            # Shadow removal (chromaticity)
            'shadow_alpha_low': 0.3,
            'shadow_alpha_high': 0.9,
            'shadow_beta': 0.1,
            
            # Morphological cleaning
            'morph_kernel_size': 5,
            'min_blob_area': 300,
            'max_blob_area': 80000,
            
            # Kalman tracking
            'max_track_distance': 100,
            'max_frames_missing': 20,
            'min_trajectory_length': 15,
            
            # RSmap
            'rsmap_blur_sigma': 5,
            'rsmap_threshold': 0.1,
            
            # Lane detection
            'peak_prominence': 0.1,
            'peak_distance': 30,
            'min_lane_length': 80,
            
            # Active contour
            'snake_alpha': 0.1,
            'snake_beta': 1.0,
            'snake_gamma': 0.1,
        }
    
    # =========================================================================
    # FUNCTION 1: build_gmm_background
    # =========================================================================
    def build_gmm_background(self, frame):
        """
        Adaptive GMM per pixel for background modeling
        
        Args:
            frame: Input BGR frame
            
        Returns:
            fg_mask: Foreground mask with shadow markings
        """
        # Apply GMM background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        return fg_mask
    
    # =========================================================================
    # FUNCTION 2: remove_shadows
    # =========================================================================
    def remove_shadows(self, frame, fg_mask):
        """
        Shadow removal using chromaticity and brightness distortion
        Based on Horprasert et al. shadow detection
        
        Args:
            frame: Input BGR frame
            fg_mask: Foreground mask from GMM
            
        Returns:
            clean_mask: Foreground mask with shadows removed
        """
        # Get shadow pixels (marked as 127 by MOG2)
        shadow_mask = (fg_mask == 127).astype(np.uint8) * 255
        
        # Get definite foreground
        fg_definite = (fg_mask == 255).astype(np.uint8) * 255
        
        # Additional chromaticity-based shadow verification
        if np.any(shadow_mask > 0):
            # Convert to float
            frame_float = frame.astype(np.float32) / 255.0
            
            # Get background model (approximate using blurred frame)
            # In practice, MOG2 handles this internally
            
            # For marked shadows, verify using chromaticity
            # Shadow pixels should have similar chromaticity but lower brightness
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Shadows typically have low saturation change but significant value drop
            # Verify shadow pixels
            h, s, v = cv2.split(hsv)
            
            # Potential vehicles in shadow regions (high saturation)
            high_sat = (s > 50) & (shadow_mask > 0)
            
            # Recover some shadow pixels as foreground
            fg_definite = fg_definite | (high_sat.astype(np.uint8) * 255)
        
        return fg_definite
    
    # =========================================================================
    # FUNCTION 3: clean_foreground
    # =========================================================================
    def clean_foreground(self, fg_mask):
        """
        Morphological open/close operations to remove noise
        
        Args:
            fg_mask: Binary foreground mask
            
        Returns:
            clean_mask: Cleaned foreground mask
        """
        kernel_size = self.config['morph_kernel_size']
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        
        # Opening: remove small noise
        clean_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # Closing: fill small holes
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)
        
        # Additional dilation for connected components
        clean_mask = cv2.dilate(clean_mask, kernel, iterations=1)
        
        return clean_mask
    
    # =========================================================================
    # FUNCTION 4: kalman_track_vehicles
    # =========================================================================
    def kalman_track_vehicles(self, clean_mask, frame=None):
        """
        Stable ID tracking using Kalman filter motion model
        
        Args:
            clean_mask: Cleaned foreground mask
            frame: Optional frame for visualization
            
        Returns:
            active_tracks: Dict of track_id -> (position, velocity, bbox)
        """
        # Find contours
        contours, _ = cv2.findContours(
            clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Extract detections
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config['min_blob_area'] < area < self.config['max_blob_area']:
                M = cv2.moments(contour)
                if M['m00'] > 0:
                    cx = M['m10'] / M['m00']
                    cy = M['m01'] / M['m00']
                    x, y, w, h = cv2.boundingRect(contour)
                    detections.append({
                        'centroid': (cx, cy),
                        'bbox': (x, y, w, h),
                        'area': area
                    })
        
        # Predict all existing tracks
        predictions = {}
        for track_id, tracker in self.trackers.items():
            predictions[track_id] = tracker.predict()
        
        # Hungarian-style assignment (greedy for simplicity)
        used_detections = set()
        active_tracks = {}
        
        # Match detections to predictions
        for track_id, tracker in list(self.trackers.items()):
            pred = predictions[track_id]
            best_match = None
            best_dist = float('inf')
            
            for i, det in enumerate(detections):
                if i in used_detections:
                    continue
                
                dist = np.sqrt(
                    (det['centroid'][0] - pred[0])**2 + 
                    (det['centroid'][1] - pred[1])**2
                )
                
                if dist < best_dist and dist < self.config['max_track_distance']:
                    best_dist = dist
                    best_match = i
            
            if best_match is not None:
                det = detections[best_match]
                pos = tracker.update(det['centroid'], det['bbox'])
                vel = tracker.get_velocity()
                active_tracks[track_id] = {
                    'position': pos,
                    'velocity': vel,
                    'bbox': det['bbox']
                }
                used_detections.add(best_match)
            else:
                # Mark missing
                tracker.mark_missing()
                
                # Remove if too many missing frames
                if tracker.frames_missing > self.config['max_frames_missing']:
                    if len(tracker.trajectory) >= self.config['min_trajectory_length']:
                        self.all_trajectories.append({
                            'track_id': track_id,
                            'trajectory': tracker.trajectory.copy(),
                            'predicted_trajectory': tracker.predicted_trajectory.copy(),
                            'bounding_boxes': tracker.bounding_boxes.copy()
                        })
                    del self.trackers[track_id]
        
        # Create new tracks for unmatched detections
        for i, det in enumerate(detections):
            if i not in used_detections:
                tracker = KalmanTracker(det['centroid'], self.next_track_id)
                tracker.bounding_boxes.append(det['bbox'])
                self.trackers[self.next_track_id] = tracker
                active_tracks[self.next_track_id] = {
                    'position': det['centroid'],
                    'velocity': (0, 0),
                    'bbox': det['bbox']
                }
                self.next_track_id += 1
        
        return active_tracks
    
    # =========================================================================
    # FUNCTION 5: extract_trajectories
    # =========================================================================
    def extract_trajectories(self, finalize=False):
        """
        Extract long, smooth trajectories from Kalman-filtered tracks
        
        Args:
            finalize: If True, extract all remaining tracks
            
        Returns:
            trajectories: List of trajectory dicts
        """
        if finalize:
            for track_id, tracker in self.trackers.items():
                if len(tracker.trajectory) >= self.config['min_trajectory_length']:
                    self.all_trajectories.append({
                        'track_id': track_id,
                        'trajectory': tracker.trajectory.copy(),
                        'predicted_trajectory': tracker.predicted_trajectory.copy(),
                        'bounding_boxes': tracker.bounding_boxes.copy()
                    })
            self.trackers.clear()
        
        return self.all_trajectories
    
    # =========================================================================
    # FUNCTION 6: build_road_score_map
    # =========================================================================
    def build_road_score_map(self, fg_mask, frame_shape=None):
        """
        Accumulate vehicle frequency per pixel to build RSmap
        
        Args:
            fg_mask: Current frame's foreground mask
            frame_shape: (height, width) for initialization
            
        Returns:
            rsmap: Current road score map (accumulated)
        """
        if self.rsmap is None:
            if frame_shape is not None:
                self.rsmap = np.zeros(frame_shape[:2], dtype=np.float32)
            else:
                self.rsmap = np.zeros(fg_mask.shape[:2], dtype=np.float32)
        
        # Accumulate foreground presence
        fg_binary = (fg_mask > 0).astype(np.float32)
        self.rsmap += fg_binary
        self.rsmap_count += 1
        
        return self.rsmap
    
    def get_normalized_rsmap(self):
        """Get normalized RSmap (0-1 range)"""
        if self.rsmap is None or self.rsmap_count == 0:
            return None
        
        normalized = self.rsmap / self.rsmap_count
        
        # Apply Gaussian smoothing
        sigma = self.config['rsmap_blur_sigma']
        smoothed = gaussian_filter(normalized, sigma=sigma)
        
        return smoothed
    
    # =========================================================================
    # FUNCTION 7: extract_rsmap_peaks_valleys
    # =========================================================================
    def extract_rsmap_peaks_valleys(self, rsmap):
        """
        Extract lane centers (peaks) and boundaries (valleys) from RSmap
        
        Args:
            rsmap: Normalized road score map
            
        Returns:
            peaks_valleys: Dict with lane centers and boundaries
        """
        if rsmap is None:
            return {'centers': [], 'boundaries': []}
        
        height, width = rsmap.shape
        
        # Analyze RSmap along multiple horizontal slices
        # (assuming roughly horizontal road)
        
        all_peaks = []
        all_valleys = []
        
        # Sample at multiple y-positions
        y_samples = np.linspace(height * 0.2, height * 0.8, 10).astype(int)
        
        for y in y_samples:
            profile = rsmap[y, :]
            
            if profile.max() < self.config['rsmap_threshold']:
                continue
            
            # Smooth profile
            profile_smooth = gaussian_filter(profile, sigma=3)
            
            # Find peaks (lane centers)
            peaks, properties = find_peaks(
                profile_smooth,
                prominence=self.config['peak_prominence'] * profile_smooth.max(),
                distance=self.config['peak_distance']
            )
            
            # Find valleys (lane boundaries)
            valleys, _ = find_peaks(
                -profile_smooth,
                prominence=self.config['peak_prominence'] * profile_smooth.max() * 0.5,
                distance=self.config['peak_distance'] // 2
            )
            
            for peak in peaks:
                all_peaks.append((peak, y, profile_smooth[peak]))
            
            for valley in valleys:
                all_valleys.append((valley, y, profile_smooth[valley]))
        
        # Cluster peaks and valleys to form lane structures
        lane_centers = self._cluster_points(all_peaks, min_points=3)
        lane_boundaries = self._cluster_points(all_valleys, min_points=2)
        
        return {
            'centers': lane_centers,
            'boundaries': lane_boundaries,
            'raw_peaks': all_peaks,
            'raw_valleys': all_valleys
        }
    
    def _cluster_points(self, points, min_points=3):
        """Cluster detected points into lane structures"""
        if len(points) < min_points:
            return []
        
        # Simple x-based clustering
        points_sorted = sorted(points, key=lambda p: p[0])
        
        clusters = []
        current_cluster = [points_sorted[0]]
        
        for i in range(1, len(points_sorted)):
            if points_sorted[i][0] - current_cluster[-1][0] < self.config['peak_distance'] * 1.5:
                current_cluster.append(points_sorted[i])
            else:
                if len(current_cluster) >= min_points:
                    clusters.append(current_cluster)
                current_cluster = [points_sorted[i]]
        
        if len(current_cluster) >= min_points:
            clusters.append(current_cluster)
        
        # Convert clusters to lane structures
        lane_structures = []
        for cluster in clusters:
            xs = [p[0] for p in cluster]
            ys = [p[1] for p in cluster]
            weights = [p[2] for p in cluster]
            
            # Fit line through points
            if len(xs) >= 2:
                coeffs = np.polyfit(ys, xs, deg=1)
                lane_structures.append({
                    'mean_x': np.average(xs, weights=weights),
                    'points': cluster,
                    'line_coeffs': coeffs,
                    'confidence': np.mean(weights)
                })
        
        return lane_structures
    
    # =========================================================================
    # FUNCTION 8: active_contour_refinement
    # =========================================================================
    def active_contour_refinement(self, rsmap, initial_boundaries):
        """
        Refine lane boundaries using active contours (snakes)
        
        Args:
            rsmap: Road score map as energy landscape
            initial_boundaries: Initial boundary estimates
            
        Returns:
            refined_boundaries: Refined lane boundary curves
        """
        if rsmap is None or len(initial_boundaries) == 0:
            return initial_boundaries
        
        height, width = rsmap.shape
        refined_boundaries = []
        
        # Compute gradient of RSmap for external energy
        grad_x = cv2.Sobel(rsmap, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(rsmap, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize gradient
        if grad_mag.max() > 0:
            grad_mag = grad_mag / grad_mag.max()
        
        # External energy: negative gradient magnitude (attracts to edges)
        external_energy = -grad_mag
        
        for boundary in initial_boundaries:
            # Initialize snake along boundary line
            if 'line_coeffs' not in boundary:
                refined_boundaries.append(boundary)
                continue
            
            coeffs = boundary['line_coeffs']
            
            # Generate initial contour points
            y_points = np.linspace(height * 0.1, height * 0.9, 50)
            x_points = np.polyval(coeffs, y_points)
            
            # Clip to image bounds
            x_points = np.clip(x_points, 0, width - 1)
            
            # Simple snake evolution (gradient descent)
            alpha = self.config['snake_alpha']  # Continuity weight
            beta = self.config['snake_beta']    # Curvature weight  
            gamma = self.config['snake_gamma']  # External energy weight
            
            snake_x = x_points.copy()
            snake_y = y_points.copy()
            
            for iteration in range(50):
                # Compute internal forces (smoothness)
                x_smooth = np.convolve(snake_x, [0.25, 0.5, 0.25], mode='same')
                y_smooth = np.convolve(snake_y, [0.25, 0.5, 0.25], mode='same')
                
                # Compute external forces
                fx = np.zeros_like(snake_x)
                fy = np.zeros_like(snake_y)
                
                for i in range(len(snake_x)):
                    xi, yi = int(snake_x[i]), int(snake_y[i])
                    if 0 < xi < width - 1 and 0 < yi < height - 1:
                        fx[i] = grad_x[yi, xi]
                        fy[i] = grad_y[yi, xi]
                
                # Update snake position
                snake_x = (1 - alpha) * snake_x + alpha * x_smooth + gamma * fx
                snake_y = (1 - beta) * snake_y + beta * y_smooth + gamma * fy
                
                # Clip to bounds
                snake_x = np.clip(snake_x, 0, width - 1)
                snake_y = np.clip(snake_y, 0, height - 1)
            
            refined_boundaries.append({
                'mean_x': np.mean(snake_x),
                'contour': list(zip(snake_x, snake_y)),
                'confidence': boundary.get('confidence', 0.5)
            })
        
        return refined_boundaries
    
    # =========================================================================
    # COMPUTE MOTION DIRECTION
    # =========================================================================
    def compute_motion_directions(self):
        """
        Compute motion direction for each lane based on trajectories
        
        Returns:
            directions: Dict mapping lane_id -> direction info
        """
        if len(self.all_trajectories) == 0:
            return {}
        
        # Compute overall motion vectors from trajectories
        motion_vectors = []
        
        for traj_data in self.all_trajectories:
            traj = traj_data['trajectory']
            if len(traj) < 2:
                continue
            
            # Use start and end points for overall direction
            start = np.array(traj[0])
            end = np.array(traj[-1])
            
            direction = end - start
            length = np.linalg.norm(direction)
            
            if length > self.config['min_lane_length']:
                angle = np.degrees(np.arctan2(direction[1], direction[0])) % 360
                centroid = (start + end) / 2
                motion_vectors.append({
                    'start': start,
                    'end': end,
                    'angle': angle,
                    'centroid': centroid,
                    'length': length
                })
        
        return motion_vectors
    
    # =========================================================================
    # MAIN PROCESSING PIPELINE
    # =========================================================================
    def process_frame(self, frame):
        """
        Process a single frame through the 2013 pipeline
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result: Dict with current tracking state
        """
        self.frame_count += 1
        
        # Step 1: GMM Background
        fg_mask_raw = self.build_gmm_background(frame)
        
        # Step 2: Shadow Removal
        fg_mask_no_shadow = self.remove_shadows(frame, fg_mask_raw)
        
        # Step 3: Morphological Cleaning
        clean_mask = self.clean_foreground(fg_mask_no_shadow)
        
        # Step 4: Kalman Tracking
        active_tracks = self.kalman_track_vehicles(clean_mask, frame)
        
        # Step 5: Build RSmap incrementally
        self.build_road_score_map(clean_mask, frame.shape)
        
        return {
            'frame_number': self.frame_count,
            'fg_mask': clean_mask,
            'active_tracks': active_tracks,
            'num_trajectories': len(self.all_trajectories),
            'num_active_tracks': len(self.trackers)
        }
    
    def finalize_detection(self, frame_shape):
        """
        Finalize lane detection after processing all frames
        
        Args:
            frame_shape: (height, width) of frames
            
        Returns:
            lane_results: Complete lane detection results
        """
        # Extract remaining trajectories
        self.extract_trajectories(finalize=True)
        
        print(f"[RSmap 2013] Total trajectories: {len(self.all_trajectories)}")
        
        # Get normalized RSmap
        rsmap = self.get_normalized_rsmap()
        
        if rsmap is None:
            print("[RSmap 2013] No RSmap data collected")
            return {'lanes': [], 'error': 'No RSmap data'}
        
        # Extract peaks and valleys
        peaks_valleys = self.extract_rsmap_peaks_valleys(rsmap)
        print(f"[RSmap 2013] Lane centers: {len(peaks_valleys['centers'])}")
        print(f"[RSmap 2013] Lane boundaries: {len(peaks_valleys['boundaries'])}")
        
        # Refine boundaries with active contours
        refined_boundaries = self.active_contour_refinement(
            rsmap, peaks_valleys['boundaries']
        )
        
        # Compute motion directions
        motion_vectors = self.compute_motion_directions()
        
        # Build lane results
        lanes = []
        for i, center in enumerate(peaks_valleys['centers']):
            # Find associated boundaries
            center_x = center['mean_x']
            
            left_boundary = None
            right_boundary = None
            
            for boundary in refined_boundaries:
                bx = boundary['mean_x']
                if bx < center_x and (left_boundary is None or bx > left_boundary['mean_x']):
                    left_boundary = boundary
                elif bx > center_x and (right_boundary is None or bx < right_boundary['mean_x']):
                    right_boundary = boundary
            
            # Compute lane direction from nearby motion vectors
            lane_direction = None
            lane_directions = []
            
            for mv in motion_vectors:
                if abs(mv['centroid'][0] - center_x) < 100:
                    lane_directions.append(mv['angle'])
            
            if lane_directions:
                # Circular mean
                sin_sum = np.sum(np.sin(np.radians(lane_directions)))
                cos_sum = np.sum(np.cos(np.radians(lane_directions)))
                mean_angle = np.degrees(np.arctan2(sin_sum, cos_sum)) % 360
                lane_direction = mean_angle
            
            # Cardinal direction
            cardinal = "UNKNOWN"
            if lane_direction is not None:
                if 315 <= lane_direction or lane_direction < 45:
                    cardinal = "RIGHT"
                elif 45 <= lane_direction < 135:
                    cardinal = "DOWN"
                elif 135 <= lane_direction < 225:
                    cardinal = "LEFT"
                else:
                    cardinal = "UP"
            
            # Compute width
            width = 0
            if left_boundary and right_boundary:
                width = right_boundary['mean_x'] - left_boundary['mean_x']
            
            lanes.append({
                'lane_id': i,
                'centerline_x': center_x,
                'centerline': center,
                'left_boundary': left_boundary,
                'right_boundary': right_boundary,
                'direction_angle': lane_direction,
                'cardinal_direction': cardinal,
                'width': width,
                'confidence': center['confidence']
            })
        
        self.lane_results = {
            'lane_count': len(lanes),
            'lanes': lanes,
            'rsmap': rsmap,
            'motion_vectors': motion_vectors,
            'total_trajectories': len(self.all_trajectories),
            'frame_shape': frame_shape
        }
        
        return self.lane_results
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    def visualize_results(self, frame, show_rsmap=True, show_trajectories=True):
        """
        Visualize lane detection results
        
        Args:
            frame: Background frame for visualization
            show_rsmap: Overlay RSmap heatmap
            show_trajectories: Draw trajectories
            
        Returns:
            vis_frame: Visualization image
        """
        vis_frame = frame.copy()
        
        # Overlay RSmap
        if show_rsmap and 'rsmap' in self.lane_results:
            rsmap = self.lane_results['rsmap']
            rsmap_normalized = (rsmap / rsmap.max() * 255).astype(np.uint8)
            rsmap_color = cv2.applyColorMap(rsmap_normalized, cv2.COLORMAP_JET)
            vis_frame = cv2.addWeighted(vis_frame, 0.6, rsmap_color, 0.4, 0)
        
        # Draw trajectories
        if show_trajectories:
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255),
                     (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            
            for i, traj_data in enumerate(self.all_trajectories):
                traj = traj_data['trajectory']
                color = colors[i % len(colors)]
                points = np.array(traj, dtype=np.int32)
                cv2.polylines(vis_frame, [points], False, color, 2)
        
        # Draw lanes
        if 'lanes' in self.lane_results:
            for lane in self.lane_results['lanes']:
                # Draw centerline
                cx = int(lane['centerline_x'])
                height = vis_frame.shape[0]
                cv2.line(vis_frame, (cx, 0), (cx, height), (0, 255, 0), 2)
                
                # Draw boundaries
                if lane['left_boundary']:
                    lx = int(lane['left_boundary']['mean_x'])
                    cv2.line(vis_frame, (lx, 0), (lx, height), (0, 0, 255), 2)
                
                if lane['right_boundary']:
                    rx = int(lane['right_boundary']['mean_x'])
                    cv2.line(vis_frame, (rx, 0), (rx, height), (0, 0, 255), 2)
                
                # Draw direction arrow
                if lane['direction_angle'] is not None:
                    arrow_y = height // 2
                    arrow_len = 60
                    angle_rad = np.radians(lane['direction_angle'])
                    dx = int(arrow_len * np.cos(angle_rad))
                    dy = int(arrow_len * np.sin(angle_rad))
                    cv2.arrowedLine(vis_frame, (cx, arrow_y),
                                   (cx + dx, arrow_y + dy),
                                   (0, 255, 255), 3, tipLength=0.3)
                
                # Label
                label = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
                cv2.putText(vis_frame, label, (cx - 60, 30 + lane['lane_id'] * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame
    
    def visualize_rsmap(self):
        """Generate standalone RSmap visualization"""
        if 'rsmap' not in self.lane_results:
            return None
        
        rsmap = self.lane_results['rsmap']
        rsmap_normalized = (rsmap / rsmap.max() * 255).astype(np.uint8)
        rsmap_color = cv2.applyColorMap(rsmap_normalized, cv2.COLORMAP_JET)
        
        return rsmap_color
    
    # =========================================================================
    # EXPORT RESULTS
    # =========================================================================
    def export_results(self, output_path):
        """Export lane detection results to JSON"""
        export_data = {
            'method': 'RSmap_2013',
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'results': {
                'lane_count': self.lane_results.get('lane_count', 0),
                'lanes': []
            }
        }
        
        for lane in self.lane_results.get('lanes', []):
            lane_data = {
                'lane_id': lane['lane_id'],
                'centerline_x': float(lane['centerline_x']),
                'cardinal_direction': lane['cardinal_direction'],
                'width': float(lane['width']) if lane['width'] else None,
                'confidence': float(lane['confidence'])
            }
            
            if lane['direction_angle'] is not None:
                lane_data['direction_angle'] = float(lane['direction_angle'])
            
            export_data['results']['lanes'].append(lane_data)
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"[RSmap 2013] Results exported to {output_path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def process_video(video_path, output_dir=None):
    """
    Process a video file for lane detection using RSmap 2013 method
    
    Args:
        video_path: Path to input video
        output_dir: Directory for output files
        
    Returns:
        results: Lane detection results
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"[RSmap 2013] Processing video: {video_path}")
    print(f"[RSmap 2013] Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Initialize detector
    detector = RSMapLaneDetector2013()
    
    # Process frames
    frame_count = 0
    last_frame = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        last_frame = frame.copy()
        result = detector.process_frame(frame)
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"[RSmap 2013] Processed {frame_count}/{total_frames} frames, "
                  f"Active tracks: {result['num_active_tracks']}, "
                  f"Trajectories: {result['num_trajectories']}")
    
    cap.release()
    
    # Finalize detection
    results = detector.finalize_detection((height, width))
    
    # Output results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        # Export JSON
        json_path = os.path.join(output_dir, 'rsmap_2013_results.json')
        detector.export_results(json_path)
        
        # Save visualization
        if last_frame is not None:
            vis_frame = detector.visualize_results(last_frame)
            vis_path = os.path.join(output_dir, 'rsmap_2013_visualization.png')
            cv2.imwrite(vis_path, vis_frame)
            print(f"[RSmap 2013] Visualization saved to {vis_path}")
            
            # Save RSmap
            rsmap_vis = detector.visualize_rsmap()
            if rsmap_vis is not None:
                rsmap_path = os.path.join(output_dir, 'rsmap_2013_heatmap.png')
                cv2.imwrite(rsmap_path, rsmap_vis)
                print(f"[RSmap 2013] RSmap saved to {rsmap_path}")
    
    return results, detector


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python lane_detection_rsmap_2013.py <video_path> [output_dir]")
        print("\nExample:")
        print("  python lane_detection_rsmap_2013.py traffic.mp4 ./output_rsmap")
        sys.exit(1)
    
    video_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./output_rsmap_2013"
    
    results, detector = process_video(video_path, output_dir)
    
    print("\n" + "="*60)
    print("RSmap 2013 LANE DETECTION RESULTS")
    print("="*60)
    print(f"Detected {results['lane_count']} lanes:")
    for lane in results['lanes']:
        direction = lane.get('direction_angle', 'N/A')
        if direction != 'N/A':
            direction = f"{direction:.1f}°"
        print(f"  Lane {lane['lane_id']}: {lane['cardinal_direction']} "
              f"(angle={direction}, width={lane['width']:.1f}px, "
              f"confidence={lane['confidence']:.2f})")
