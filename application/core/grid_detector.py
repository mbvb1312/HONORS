"""
Grid-Based Vehicle Detection and Centroid Non-Maximum Suppression (NMS).
"""
import cv2
import numpy as np


class GridDetector:
    """
    Partitions ROI into an HxW cell lattice, determining vehicle occupancy
    via vectorized thresholding and connected component grouping.
    """
    def __init__(self, rows=7, cols=14, pixel_threshold=100, min_cluster_size=2):
        self.rows = rows
        self.cols = cols
        self.pixel_threshold = pixel_threshold
        self.min_cluster_size = min_cluster_size

    def compute_occupancy(self, fg_mask):
        """
        Vectorized grid cell counting on binary foreground mask.
        Returns binary matrix of shape (rows, cols).
        """
        h, w = fg_mask.shape[:2]
        cell_h = h // self.rows
        cell_w = w // self.cols
        if cell_h == 0 or cell_w == 0:
            return np.zeros((self.rows, self.cols), dtype=np.int8)

        # Crop to exact grid multiple
        cropped = fg_mask[:self.rows * cell_h, :self.cols * cell_w]
        reshaped = cropped.reshape(self.rows, cell_h, self.cols, cell_w)
        cell_counts = reshaped.astype(np.uint32).sum(axis=(1, 3)) // 255
        return (cell_counts >= self.pixel_threshold).astype(np.int8)

    def detect(self, fg_mask, min_dist_nms=3.0):
        """
        Detect vehicle components and apply Centroid NMS.
        """
        matrix = self.compute_occupancy(fg_mask)
        components = find_connected_components(matrix, min_cluster_size=self.min_cluster_size)
        return centroid_nms(components, min_dist=min_dist_nms), matrix


def find_connected_components(binary_matrix, min_cluster_size=2):
    """Find 8-connected components on binary occupancy lattice."""
    if binary_matrix.sum() == 0:
        return []

    mat_u8 = binary_matrix.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mat_u8, connectivity=8
    )

    components = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_cluster_size:
            continue

        cy, cx = centroids[label_id]
        min_row = int(stats[label_id, cv2.CC_STAT_TOP])
        min_col = int(stats[label_id, cv2.CC_STAT_LEFT])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])

        components.append({
            'centroid': (float(cy), float(cx)),  # (col, row)
            'area': area,
            'bbox': (min_row, min_col, min_row + h - 1, min_col + w - 1)
        })
    return components


def centroid_nms(components, min_dist=3.0):
    """
    Vectorized Non-Maximum Suppression for grid centroids.
    Merges duplicate detections when two components are closer than min_dist grid units.
    """
    if len(components) <= 1:
        return components

    sorted_comps = sorted(components, key=lambda x: x['area'], reverse=True)
    centroids = np.array([c['centroid'] for c in sorted_comps])
    keep_indices = []

    for i in range(len(centroids)):
        if len(keep_indices) == 0:
            keep_indices.append(i)
            continue

        kept_centroids = centroids[keep_indices]
        curr_centroid = centroids[i]
        dists = np.sqrt(np.sum((kept_centroids - curr_centroid) ** 2, axis=1))

        if np.all(dists >= min_dist):
            keep_indices.append(i)

    return [sorted_comps[i] for i in keep_indices]
