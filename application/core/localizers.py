"""Interchangeable vehicle-localisation strategies."""
import cv2
import numpy as np

from .grid_detector import GridDetector


class MuthuLocalizer(GridDetector):
    """Vectorized occupancy localisation from the Muthu implementation."""


class JaisuriyaLocalizer(GridDetector):
    """Per-cell contour localisation retained as an optional comparison."""
    def compute_occupancy(self, fg_mask):
        height, width = fg_mask.shape[:2]
        cell_h, cell_w = height // self.rows, width // self.cols
        matrix = np.zeros((self.rows, self.cols), dtype=np.int8)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(1, cell_w), max(1, cell_h // 2))
        )
        for row in range(self.rows):
            for col in range(self.cols):
                cell = fg_mask[row * cell_h:(row + 1) * cell_h,
                               col * cell_w:(col + 1) * cell_w]
                blurred = cv2.GaussianBlur(cell, (5, 5), 1)
                _, binary = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY)
                dilated = cv2.dilate(binary, kernel, iterations=5)
                contours, _ = cv2.findContours(
                    dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                matrix[row, col] = int(any(cv2.contourArea(c) > 100 for c in contours))
        return matrix


def create_localizer(name, **kwargs):
    implementations = {
        "muthu": MuthuLocalizer,
        "jaisuriya": JaisuriyaLocalizer,
    }
    if name not in implementations:
        raise ValueError(f"Unknown localisation backend: {name}")
    return implementations[name](**kwargs)
