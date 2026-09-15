"""
ARCHITECTURE 1 — 2015 PAPER ONLY (Teng et al., 2015 – VSTC Framework)
================================================================================
Lane Detection via Vector-Based Spatial-Temporal Clustering

Goal:
- Discover lane count
- Discover lane direction  
- Discover lane boundaries
- Accept noisy & broken trajectories
- No focus on accurate detection

Pipeline:
Video → Foreground Detection → Object Tracking → Trajectory Extraction →
Trajectory → Inertial Vectors → Vector-Based Hierarchical Clustering →
Density Verification → Lane Direction + Boundaries

Reference: Teng et al., "Video-based Traffic Flow Characterization via
Spatial-Temporal Clustering" (2015)
================================================================================
"""

import cv2
import numpy as np
from collections import defaultdict
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from scipy.ndimage import label as ndimage_label
import json
import os
from datetime import datetime


class VSTCLaneDetector2015:
    """
    2015 VSTC Framework for Lane Detection
    Focuses on robust lane inference from noisy trajectories
    """
    
    def __init__(self, config=None):
        """Initialize detector with configuration"""
        self.config = config or self._default_config()
        
        # Background subtractor (simple MOG2)
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config['bg_history'],
            varThreshold=self.config['bg_var_threshold'],
            detectShadows=False  # Simple detection, no shadow perfection
        )
        
        # Tracking state
        self.tracks = {}  # track_id -> trajectory list
        self.next_track_id = 0
        self.frame_count = 0
        
        # Results storage
        self.all_trajectories = []
        self.all_vectors = []
        self.lane_clusters = []
        self.lane_results = {}
        
    def _default_config(self):
        """Default configuration parameters"""
        return {
            # Background subtraction
            'bg_history': 500,
            'bg_var_threshold': 50,
            
            # Blob detection
            'min_blob_area': 200,
            'max_blob_area': 50000,
            
            # Tracking
            'max_track_distance': 80,
            'max_frames_missing': 15,
            'min_trajectory_length': 10,
            
            # Vector segmentation (Douglas-Peucker)
            'dp_epsilon': 8.0,
            'min_vector_length': 15,
            
            # Directional partitioning
            'angle_bin_size': 30,  # degrees
            
            # Clustering
            'spatial_threshold': 50,
            'min_cluster_vectors': 5,
            
            # Density verification
            'grid_cell_size': 20,
            'density_valley_threshold': 0.3,
            
            # Lane validation
            'min_lane_length': 100,
        }
    
    # =========================================================================
    # FUNCTION 1: detect_foreground_simple
    # =========================================================================
    def detect_foreground_simple(self, frame):
        """
        Simple background subtraction using MOG2
        No shadow perfection - accepts noise
        
        Args:
            frame: Input BGR frame
            
        Returns:
            fg_mask: Binary foreground mask
        """
        # Apply MOG2 background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Simple thresholding (no elaborate cleaning)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        # Minimal morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        return fg_mask
    
    # =========================================================================
    # FUNCTION 2: track_objects_basic
    # =========================================================================
    def track_objects_basic(self, fg_mask):
        """
        Basic blob tracking - associate blobs across frames
        Extract centroids for trajectory building
        
        Args:
            fg_mask: Binary foreground mask
            
        Returns:
            active_tracks: Dict of track_id -> current centroid
        """
        # Find contours (blobs)
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Extract centroids from valid blobs
        current_centroids = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.config['min_blob_area'] < area < self.config['max_blob_area']:
                M = cv2.moments(contour)
                if M['m00'] > 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    current_centroids.append((cx, cy, area))
        
        # Associate centroids with existing tracks (simple nearest-neighbor)
        active_tracks = {}
        used_centroids = set()
        
        for track_id, trajectory in list(self.tracks.items()):
            if len(trajectory) == 0:
                continue
                
            last_pos = trajectory[-1]
            best_match = None
            best_dist = float('inf')
            
            for i, (cx, cy, area) in enumerate(current_centroids):
                if i in used_centroids:
                    continue
                dist = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2)
                if dist < best_dist and dist < self.config['max_track_distance']:
                    best_dist = dist
                    best_match = i
            
            if best_match is not None:
                cx, cy, area = current_centroids[best_match]
                trajectory.append((cx, cy))
                active_tracks[track_id] = (cx, cy)
                used_centroids.add(best_match)
                self.tracks[track_id] = trajectory
            else:
                # Track lost - check if should terminate
                if hasattr(self, '_frames_missing'):
                    self._frames_missing[track_id] = self._frames_missing.get(track_id, 0) + 1
                    if self._frames_missing[track_id] > self.config['max_frames_missing']:
                        # Save trajectory if long enough
                        if len(trajectory) >= self.config['min_trajectory_length']:
                            self.all_trajectories.append(trajectory.copy())
                        del self.tracks[track_id]
                        del self._frames_missing[track_id]
                else:
                    self._frames_missing = {track_id: 1}
        
        # Create new tracks for unmatched centroids
        for i, (cx, cy, area) in enumerate(current_centroids):
            if i not in used_centroids:
                self.tracks[self.next_track_id] = [(cx, cy)]
                active_tracks[self.next_track_id] = (cx, cy)
                self.next_track_id += 1
        
        return active_tracks
    
    # =========================================================================
    # FUNCTION 3: extract_trajectories
    # =========================================================================
    def extract_trajectories(self, finalize=False):
        """
        Store and return raw trajectories
        Accepts fragmentation - no smoothing
        
        Args:
            finalize: If True, extract all remaining tracks
            
        Returns:
            trajectories: List of trajectory point lists
        """
        if finalize:
            # Extract all remaining tracks
            for track_id, trajectory in self.tracks.items():
                if len(trajectory) >= self.config['min_trajectory_length']:
                    self.all_trajectories.append(trajectory.copy())
            self.tracks.clear()
        
        return self.all_trajectories
    
    # =========================================================================
    # FUNCTION 4: segment_trajectory_to_vectors
    # =========================================================================
    def segment_trajectory_to_vectors(self, trajectory):
        """
        Convert trajectory to short directional vectors using Douglas-Peucker
        segmentation based on direction changes
        
        Args:
            trajectory: List of (x, y) points
            
        Returns:
            vectors: List of (x_start, y_start, x_end, y_end, angle) tuples
        """
        if len(trajectory) < 2:
            return []
        
        # Convert to numpy array
        points = np.array(trajectory, dtype=np.float32)
        
        # Douglas-Peucker simplification
        epsilon = self.config['dp_epsilon']
        simplified = cv2.approxPolyDP(
            points.reshape(-1, 1, 2), epsilon, closed=False
        ).reshape(-1, 2)
        
        vectors = []
        for i in range(len(simplified) - 1):
            x1, y1 = simplified[i]
            x2, y2 = simplified[i + 1]
            
            # Calculate vector length
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if length < self.config['min_vector_length']:
                continue
            
            # Calculate angle (in degrees, 0-360)
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 360
            
            vectors.append({
                'x_start': float(x1),
                'y_start': float(y1),
                'x_end': float(x2),
                'y_end': float(y2),
                'angle': float(angle),
                'length': float(length),
                'midpoint': ((x1 + x2) / 2, (y1 + y2) / 2)
            })
        
        return vectors
    
    # =========================================================================
    # FUNCTION 5: directional_partitioning
    # =========================================================================
    def directional_partitioning(self, vectors):
        """
        Group vectors by angle bins for initial directional clustering
        
        Args:
            vectors: List of vector dicts
            
        Returns:
            direction_groups: Dict of angle_bin -> list of vectors
        """
        bin_size = self.config['angle_bin_size']
        direction_groups = defaultdict(list)
        
        for vec in vectors:
            # Assign to angle bin
            angle_bin = int(vec['angle'] / bin_size) * bin_size
            direction_groups[angle_bin].append(vec)
        
        # Merge opposite directions (same lane, different direction)
        # 0° and 180° are opposite, etc.
        merged_groups = defaultdict(list)
        processed_bins = set()
        
        for angle_bin in direction_groups.keys():
            if angle_bin in processed_bins:
                continue
            
            opposite_bin = (angle_bin + 180) % 360
            
            # Normalize to primary direction (0-180)
            primary_bin = min(angle_bin, opposite_bin)
            
            merged_groups[primary_bin].extend(direction_groups[angle_bin])
            if opposite_bin in direction_groups:
                merged_groups[primary_bin].extend(direction_groups[opposite_bin])
                processed_bins.add(opposite_bin)
            
            processed_bins.add(angle_bin)
        
        return dict(merged_groups)
    
    # =========================================================================
    # FUNCTION 6: hierarchical_vector_clustering
    # =========================================================================
    def hierarchical_vector_clustering(self, direction_groups):
        """
        Merge vectors spatially within each direction group
        Form candidate lane clusters
        
        Args:
            direction_groups: Dict of angle_bin -> vectors
            
        Returns:
            lane_clusters: List of lane cluster dicts
        """
        lane_clusters = []
        
        for angle_bin, vectors in direction_groups.items():
            if len(vectors) < self.config['min_cluster_vectors']:
                continue
            
            # Extract midpoints for spatial clustering
            midpoints = np.array([v['midpoint'] for v in vectors])
            
            if len(midpoints) < 2:
                # Single vector - create cluster
                lane_clusters.append({
                    'vectors': vectors,
                    'direction_bin': angle_bin,
                    'centroid': midpoints[0],
                    'mean_angle': vectors[0]['angle']
                })
                continue
            
            # Hierarchical clustering on midpoints
            try:
                distances = pdist(midpoints)
                linkage_matrix = linkage(distances, method='ward')
                
                # Cut at spatial threshold
                cluster_labels = fcluster(
                    linkage_matrix, 
                    t=self.config['spatial_threshold'],
                    criterion='distance'
                )
                
                # Group vectors by cluster
                cluster_vectors = defaultdict(list)
                for i, label in enumerate(cluster_labels):
                    cluster_vectors[label].append(vectors[i])
                
                # Create lane clusters
                for label, vecs in cluster_vectors.items():
                    if len(vecs) >= self.config['min_cluster_vectors']:
                        mps = np.array([v['midpoint'] for v in vecs])
                        angles = [v['angle'] for v in vecs]
                        
                        lane_clusters.append({
                            'vectors': vecs,
                            'direction_bin': angle_bin,
                            'centroid': np.mean(mps, axis=0),
                            'mean_angle': np.mean(angles),
                            'angle_std': np.std(angles)
                        })
                        
            except Exception as e:
                print(f"Clustering error for bin {angle_bin}: {e}")
                continue
        
        return lane_clusters
    
    # =========================================================================
    # FUNCTION 7: density_verification
    # =========================================================================
    def density_verification(self, lane_clusters, frame_shape):
        """
        Build density grid to verify lanes
        Detect density valleys to split merged lanes
        
        Args:
            lane_clusters: List of lane cluster dicts
            frame_shape: (height, width) of frame
            
        Returns:
            verified_lanes: List of verified lane dicts
        """
        height, width = frame_shape[:2]
        cell_size = self.config['grid_cell_size']
        
        verified_lanes = []
        
        for cluster in lane_clusters:
            vectors = cluster['vectors']
            
            # Build density grid for this cluster
            grid_h = height // cell_size + 1
            grid_w = width // cell_size + 1
            density_grid = np.zeros((grid_h, grid_w), dtype=np.float32)
            
            # Accumulate vector contributions
            for vec in vectors:
                # Sample points along vector
                x1, y1 = vec['x_start'], vec['y_start']
                x2, y2 = vec['x_end'], vec['y_end']
                
                num_samples = max(int(vec['length'] / cell_size), 2)
                for t in np.linspace(0, 1, num_samples):
                    x = x1 + t * (x2 - x1)
                    y = y1 + t * (y2 - y1)
                    
                    gx = int(x / cell_size)
                    gy = int(y / cell_size)
                    
                    if 0 <= gx < grid_w and 0 <= gy < grid_h:
                        density_grid[gy, gx] += 1
            
            # Normalize
            if density_grid.max() > 0:
                density_grid /= density_grid.max()
            
            # Find density peaks (lane centers)
            # Use perpendicular direction to find cross-section
            mean_angle = cluster['mean_angle']
            perp_angle = (mean_angle + 90) % 360
            
            # Project vectors onto perpendicular axis
            perp_rad = np.radians(perp_angle)
            perp_vec = (np.cos(perp_rad), np.sin(perp_rad))
            
            projections = []
            for vec in vectors:
                mx, my = vec['midpoint']
                proj = mx * perp_vec[0] + my * perp_vec[1]
                projections.append(proj)
            
            projections = np.array(projections)
            
            # Find valleys in projection distribution
            hist, bin_edges = np.histogram(projections, bins=20)
            hist_smooth = np.convolve(hist, [0.25, 0.5, 0.25], mode='same')
            
            # Detect valleys (local minima below threshold)
            valleys = []
            threshold = self.config['density_valley_threshold'] * hist_smooth.max()
            
            for i in range(1, len(hist_smooth) - 1):
                if (hist_smooth[i] < hist_smooth[i-1] and 
                    hist_smooth[i] < hist_smooth[i+1] and
                    hist_smooth[i] < threshold):
                    valleys.append(bin_edges[i])
            
            # Split cluster at valleys if found
            if len(valleys) > 0:
                # Sort vectors by perpendicular projection
                sorted_indices = np.argsort(projections)
                
                # Split at each valley
                split_points = [projections.min()] + valleys + [projections.max()]
                
                for i in range(len(split_points) - 1):
                    sub_vectors = []
                    for idx in sorted_indices:
                        if split_points[i] <= projections[idx] < split_points[i+1]:
                            sub_vectors.append(vectors[idx])
                    
                    if len(sub_vectors) >= self.config['min_cluster_vectors']:
                        mps = np.array([v['midpoint'] for v in sub_vectors])
                        verified_lanes.append({
                            'vectors': sub_vectors,
                            'centroid': np.mean(mps, axis=0),
                            'mean_angle': np.mean([v['angle'] for v in sub_vectors]),
                            'density_grid': density_grid,
                            'split': True
                        })
            else:
                # No valleys - keep cluster as is
                cluster['split'] = False
                verified_lanes.append(cluster)
        
        return verified_lanes
    
    # =========================================================================
    # FUNCTION 8: estimate_lane_direction
    # =========================================================================
    def estimate_lane_direction(self, lane_cluster):
        """
        Compute dominant direction vector for a lane cluster
        
        Args:
            lane_cluster: Lane cluster dict
            
        Returns:
            direction_info: Dict with direction details
        """
        vectors = lane_cluster['vectors']
        
        # Compute mean direction
        angles = np.array([v['angle'] for v in vectors])
        
        # Handle circular mean for angles
        sin_sum = np.sum(np.sin(np.radians(angles)))
        cos_sum = np.sum(np.cos(np.radians(angles)))
        mean_angle = np.degrees(np.arctan2(sin_sum, cos_sum)) % 360
        
        # Compute direction vector
        dir_rad = np.radians(mean_angle)
        direction_vector = (np.cos(dir_rad), np.sin(dir_rad))
        
        # Determine cardinal direction
        if 315 <= mean_angle or mean_angle < 45:
            cardinal = "RIGHT"
        elif 45 <= mean_angle < 135:
            cardinal = "DOWN"
        elif 135 <= mean_angle < 225:
            cardinal = "LEFT"
        else:
            cardinal = "UP"
        
        # Compute lane boundaries (approximate)
        midpoints = np.array([v['midpoint'] for v in vectors])
        
        # Project onto perpendicular axis
        perp_rad = np.radians(mean_angle + 90)
        perp_vec = np.array([np.cos(perp_rad), np.sin(perp_rad)])
        
        projections = midpoints @ perp_vec
        
        # Boundary positions
        min_proj = projections.min()
        max_proj = projections.max()
        
        # Convert back to coordinates
        centroid = lane_cluster['centroid']
        boundary1 = centroid + perp_vec * (min_proj - np.mean(projections))
        boundary2 = centroid + perp_vec * (max_proj - np.mean(projections))
        
        return {
            'mean_angle': mean_angle,
            'direction_vector': direction_vector,
            'cardinal_direction': cardinal,
            'angle_std': np.std(angles),
            'centroid': centroid,
            'boundary_left': boundary1,
            'boundary_right': boundary2,
            'width_estimate': max_proj - min_proj,
            'confidence': 1.0 / (1.0 + np.std(angles) / 10.0)
        }
    
    # =========================================================================
    # MAIN PROCESSING PIPELINE
    # =========================================================================
    def process_frame(self, frame):
        """
        Process a single frame through the pipeline
        
        Args:
            frame: Input BGR frame
            
        Returns:
            result: Dict with current tracking state
        """
        self.frame_count += 1
        
        # Step 1: Simple foreground detection
        fg_mask = self.detect_foreground_simple(frame)
        
        # Step 2: Basic object tracking
        active_tracks = self.track_objects_basic(fg_mask)
        
        return {
            'frame_number': self.frame_count,
            'fg_mask': fg_mask,
            'active_tracks': active_tracks,
            'num_trajectories': len(self.all_trajectories),
            'num_active_tracks': len(self.tracks)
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
        
        print(f"[VSTC 2015] Total trajectories: {len(self.all_trajectories)}")
        
        # Convert all trajectories to vectors
        all_vectors = []
        for traj in self.all_trajectories:
            vectors = self.segment_trajectory_to_vectors(traj)
            all_vectors.extend(vectors)
        
        print(f"[VSTC 2015] Total vectors: {len(all_vectors)}")
        
        if len(all_vectors) < self.config['min_cluster_vectors']:
            print("[VSTC 2015] Insufficient vectors for lane detection")
            return {'lanes': [], 'error': 'Insufficient data'}
        
        # Directional partitioning
        direction_groups = self.directional_partitioning(all_vectors)
        print(f"[VSTC 2015] Direction groups: {list(direction_groups.keys())}")
        
        # Hierarchical clustering
        lane_clusters = self.hierarchical_vector_clustering(direction_groups)
        print(f"[VSTC 2015] Initial clusters: {len(lane_clusters)}")
        
        # Density verification
        verified_lanes = self.density_verification(lane_clusters, frame_shape)
        print(f"[VSTC 2015] Verified lanes: {len(verified_lanes)}")
        
        # Estimate lane directions
        lanes = []
        for i, lane in enumerate(verified_lanes):
            direction_info = self.estimate_lane_direction(lane)
            direction_info['lane_id'] = i
            direction_info['num_vectors'] = len(lane['vectors'])
            lanes.append(direction_info)
        
        self.lane_results = {
            'lane_count': len(lanes),
            'lanes': lanes,
            'total_trajectories': len(self.all_trajectories),
            'total_vectors': len(all_vectors),
            'frame_shape': frame_shape
        }
        
        return self.lane_results
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    def visualize_results(self, frame, show_trajectories=True, show_vectors=True):
        """
        Visualize lane detection results
        
        Args:
            frame: Background frame for visualization
            show_trajectories: Draw raw trajectories
            show_vectors: Draw direction vectors
            
        Returns:
            vis_frame: Visualization image
        """
        vis_frame = frame.copy()
        
        # Draw trajectories
        if show_trajectories:
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), 
                     (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            
            for i, traj in enumerate(self.all_trajectories):
                color = colors[i % len(colors)]
                points = np.array(traj, dtype=np.int32)
                cv2.polylines(vis_frame, [points], False, color, 1)
        
        # Draw lane results
        if 'lanes' in self.lane_results:
            for lane in self.lane_results['lanes']:
                # Draw centroid
                cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
                cv2.circle(vis_frame, (cx, cy), 10, (0, 255, 0), -1)
                
                # Draw direction arrow
                length = 80
                dx = int(length * lane['direction_vector'][0])
                dy = int(length * lane['direction_vector'][1])
                cv2.arrowedLine(vis_frame, (cx, cy), (cx + dx, cy + dy),
                               (0, 255, 0), 3, tipLength=0.3)
                
                # Draw lane ID and direction
                label = f"Lane {lane['lane_id']}: {lane['cardinal_direction']}"
                cv2.putText(vis_frame, label, (cx - 50, cy - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Draw approximate boundaries
                if 'boundary_left' in lane and 'boundary_right' in lane:
                    b1 = tuple(map(int, lane['boundary_left']))
                    b2 = tuple(map(int, lane['boundary_right']))
                    cv2.line(vis_frame, b1, b2, (0, 0, 255), 2)
        
        return vis_frame
    
    # =========================================================================
    # EXPORT RESULTS
    # =========================================================================
    def export_results(self, output_path):
        """Export lane detection results to JSON"""
        export_data = {
            'method': 'VSTC_2015',
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'results': {
                'lane_count': self.lane_results.get('lane_count', 0),
                'lanes': []
            }
        }
        
        for lane in self.lane_results.get('lanes', []):
            export_data['results']['lanes'].append({
                'lane_id': lane['lane_id'],
                'mean_angle': float(lane['mean_angle']),
                'cardinal_direction': lane['cardinal_direction'],
                'centroid': [float(lane['centroid'][0]), float(lane['centroid'][1])],
                'width_estimate': float(lane['width_estimate']),
                'confidence': float(lane['confidence']),
                'num_vectors': lane['num_vectors']
            })
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"[VSTC 2015] Results exported to {output_path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def process_video(video_path, output_dir=None):
    """
    Process a video file for lane detection using VSTC 2015 method
    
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
    
    print(f"[VSTC 2015] Processing video: {video_path}")
    print(f"[VSTC 2015] Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Initialize detector
    detector = VSTCLaneDetector2015()
    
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
            print(f"[VSTC 2015] Processed {frame_count}/{total_frames} frames, "
                  f"Active tracks: {result['num_active_tracks']}, "
                  f"Trajectories: {result['num_trajectories']}")
    
    cap.release()
    
    # Finalize detection
    results = detector.finalize_detection((height, width))
    
    # Output results
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        # Export JSON
        json_path = os.path.join(output_dir, 'vstc_2015_results.json')
        detector.export_results(json_path)
        
        # Save visualization
        if last_frame is not None:
            vis_frame = detector.visualize_results(last_frame)
            vis_path = os.path.join(output_dir, 'vstc_2015_visualization.png')
            cv2.imwrite(vis_path, vis_frame)
            print(f"[VSTC 2015] Visualization saved to {vis_path}")
    
    return results, detector


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python lane_detection_vstc_2015.py <video_path> [output_dir]")
        print("\nExample:")
        print("  python lane_detection_vstc_2015.py traffic.mp4 ./output_vstc")
        sys.exit(1)
    
    video_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./output_vstc_2015"
    
    results, detector = process_video(video_path, output_dir)
    
    print("\n" + "="*60)
    print("VSTC 2015 LANE DETECTION RESULTS")
    print("="*60)
    print(f"Detected {results['lane_count']} lanes:")
    for lane in results['lanes']:
        print(f"  Lane {lane['lane_id']}: {lane['cardinal_direction']} "
              f"(angle={lane['mean_angle']:.1f}°, confidence={lane['confidence']:.2f})")
