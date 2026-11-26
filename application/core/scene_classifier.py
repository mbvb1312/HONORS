"""
Scene Classification and Adaptive Enhancement.
Detects lighting (day, dusk, night) and weather (fog) using classical statistics and DCP.
"""
import cv2
import numpy as np

BRIGHTNESS_NIGHT = 50.0
BRIGHTNESS_DUSK = 90.0
FOG_THRESHOLD = 0.75

CLAHE_NIGHT = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
CLAHE_DUSK = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def classify_scene(frame_bgr_or_gray):
    """
    Classify scene lighting and weather conditions.

    Returns:
        lighting (str): 'day', 'dusk', or 'night'
        is_foggy (bool): True if fog detected via Dark Channel Prior
        brightness (float): Mean grayscale intensity [0..255]
        fog_index (float): Estimated fog density [0..1]
    """
    if len(frame_bgr_or_gray.shape) == 3:
        frame_gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        frame_bgr = frame_bgr_or_gray
    else:
        frame_gray = frame_bgr_or_gray
        frame_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

    brightness = float(np.mean(frame_gray))
    if brightness < BRIGHTNESS_NIGHT:
        lighting = 'night'
    elif brightness < BRIGHTNESS_DUSK:
        lighting = 'dusk'
    else:
        lighting = 'day'

    # Dark Channel Prior fog detection
    img_f = frame_bgr.astype(np.float32) / 255.0
    dark = np.min(img_f, axis=2)

    dcp_kernel = np.ones((15, 15), np.uint8)
    dark_eroded = cv2.erode(dark, dcp_kernel)

    num_pixels = dark_eroded.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat = dark_eroded.ravel()
    top_indices = np.argpartition(flat, -num_top)[-num_top:]

    flat_bgr = img_f.reshape(-1, 3)
    A_rgb = flat_bgr[top_indices].mean(axis=0)
    A = float(np.max(A_rgb))
    A = max(A, 0.01)

    dark_mean = float(np.mean(dark_eroded))
    fog_index = float(np.clip(1.0 - dark_mean / A, 0.0, 1.0))
    is_foggy = bool(fog_index > FOG_THRESHOLD)

    return lighting, is_foggy, brightness, fog_index


def dehaze_dcp(img_bgr, omega=0.95, t_min=0.1, radius=40):
    """Single-image dehazing using Dark Channel Prior."""
    img = img_bgr.astype(np.float64) / 255.0
    dark = np.min(img, axis=2)
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(dark.astype(np.float32), kernel).astype(np.float64)

    num_pixels = dark.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat_dark = dark.ravel()
    indices = np.argpartition(flat_dark, -num_top)[-num_top:]

    flat_img = img.reshape(-1, 3)
    A = flat_img[indices].mean(axis=0)
    A = np.clip(A, 0.01, 1.0)

    normalized = img / A[np.newaxis, np.newaxis, :]
    dark_norm = np.min(normalized, axis=2)
    dark_norm = cv2.erode(dark_norm.astype(np.float32), kernel).astype(np.float64)
    t_map = 1.0 - omega * dark_norm

    guide = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, 'ximgproc'):
        t_refined = cv2.ximgproc.guidedFilter(guide, t_map.astype(np.float32), radius, 1e-3)
    else:
        t_refined = cv2.GaussianBlur(t_map.astype(np.float32), (radius * 2 + 1, radius * 2 + 1), 0)
    t_refined = np.clip(t_refined.astype(np.float64), t_min, 1.0)

    J = np.empty_like(img)
    for c in range(3):
        J[:, :, c] = (img[:, :, c] - A[c]) / t_refined + A[c]
    return np.clip(J * 255, 0, 255).astype(np.uint8)


def adaptive_equalize(roi_gray, lighting):
    """Apply scene-adaptive contrast enhancement."""
    if lighting == 'night':
        return CLAHE_NIGHT.apply(roi_gray)
    elif lighting == 'dusk':
        return CLAHE_DUSK.apply(roi_gray)
    else:
        return cv2.equalizeHist(roi_gray)
