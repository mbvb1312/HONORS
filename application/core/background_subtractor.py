"""
Adaptive Background Subtractor with Dynamic Learning Rate & Local Variance Gating.
"""
import cv2
import numpy as np


class AdaptiveBackgroundSubtractor:
    """
    MOG2 Background Subtractor with dynamic learning rate modulation
    and SuBSENSE-inspired local variance gating.
    """
    def __init__(self, history=200, var_threshold=16, detect_shadows=True,
                 lr_bg=0.01, lr_fg=0.002, fg_ratio_thresh=0.04,
                 local_var_thresh=4.0, max_fg_ratio_gate=0.35):
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self.lr_bg = lr_bg
        self.lr_fg = lr_fg
        self.fg_ratio_thresh = fg_ratio_thresh
        self.local_var_thresh = local_var_thresh
        self.max_fg_ratio_gate = max_fg_ratio_gate
        self.prev_fg_ratio = 0.0

        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def apply(self, gray_roi, enable_variance_gate=True):
        """
        Compute foreground mask on grayscale ROI.
        """
        lr = self.lr_fg if self.prev_fg_ratio >= self.fg_ratio_thresh else self.lr_bg
        fg_raw = self.subtractor.apply(gray_roi, learningRate=lr)

        # Remove shadows (marked 127 by MOG2) - keep only true foreground (255)
        _, fg_mask = cv2.threshold(fg_raw, 254, 255, cv2.THRESH_BINARY)

        fg_ratio = 0.0
        if fg_mask.size > 0 and fg_mask.shape[0] > 11 and fg_mask.shape[1] > 11:
            # Morphological cleaning
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.k_open)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.k_close)

            # Local variance gate (SuBSENSE)
            if enable_variance_gate and fg_mask.any():
                fg_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
                if fg_ratio <= self.max_fg_ratio_gate:
                    roi_f32 = gray_roi.astype(np.float32)
                    local_var = cv2.boxFilter(roi_f32 ** 2, -1, (9, 9), normalize=True) - \
                                cv2.boxFilter(roi_f32, -1, (9, 9), normalize=True) ** 2
                    stable_mask = (local_var < self.local_var_thresh).astype(np.uint8) * 255
                    fg_mask = cv2.bitwise_and(fg_mask, cv2.bitwise_not(stable_mask))

        self.prev_fg_ratio = fg_ratio
        return fg_mask
