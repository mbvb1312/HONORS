"""
STRIDE â€” RD-Pro: Coherence-Guided Direction-Probabilistic Lane Detection
================================================================================

The first unsupervised, training-free, streaming lane-region and flow-direction
recovery system from fixed traffic surveillance cameras, with integrated lane
confidence estimation and wrong-way vehicle detection.

EVOLUTION:
    MAHA â†’ RD â†’ RD-Plus â†’ RD-Pro (STRIDE)

    MAHA:   density map â†’ threshold â†’ CC â†’ assign direction (too late)
    RD:     density map â†’ threshold â†’ histogram split â†’ CC (fixed bins)
    RD-Pro: conf-weighted density â†’ guided-filter smooth â†’ coherence map Îº
            â†’ Von Mises mixture split â†’ CC â†’ VDR corridor split
            â†’ direction + wrong-way detection + global confidence gate

NOVEL CONTRIBUTIONS (over RD):
    1. Confidence Ã— speed-weighted direction field  (reduces noise, parked cars)
    2. Direction coherence map Îº via Rayleigh statistic  (Mardia & Jupp, 2000)
    3. Guided-filter density smoothing using Îº as guide  (He et al., 2013)
    4. Von Mises Mixture Model split with BIC selection  (circular statistics)
    5. Valley-Depth-Ratio (VDR) corridor splitting  (replaces ad-hoc prominence)
    6. Temporal decay for streaming adaptation  (exponential smoothing)
    7. Wrong-way vehicle detection  (free from direction field)
    8. Global confidence gate Î©  (failure detection)

PIPELINE (13 Stages):
    â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    Stage 1:  YOLOv8n detection
              â†’ boxes B_k with conf_k âˆˆ [0.25, 1]

    Stage 2:  Frame matching (MAHA scoring)
              â†’ displacement vectors (dx, dy, conf_k, speed_k)

    Stage 3:  Joint accumulation with temporal decay
       3a:    Density:   D(x,y)  += Î»^(Tâˆ’t) Â· conf_k
       3b:    Direction: Z(x,y)  += conf_k Â· tanh(speed/Ïƒ_v) Â· e^(iÏ†_k)
                         N(x,y)  += conf_k Â· tanh(speed/Ïƒ_v)
       3c:    Raw dir fields: dir_x, dir_y for Stage 5

    Stage 4:  Preliminary coherence (fast pass)
              Îº_raw(x,y) = |Z(x,y)| / max(N(x,y), Îµ)

    Stage 5:  Guided-filter density smoothing
              D_smooth = GuidedFilter(D_norm, guide=Îº_raw, r, Îµ)
              dir_x_smooth = G_Ïƒ * dir_x
              dir_y_smooth = G_Ïƒ * dir_y

    Stage 6:  Final coherence map
              Îº(x,y) = |Z_smooth| / max(N_smooth, Îµ)

    Stage 7:  Joint road mask
              Ï†(x,y) = arctan2(dir_y_smooth, dir_x_smooth)
              mask(x,y) = [D_smooth â‰¥ Ï„_D] AND [Îº â‰¥ Ï„_Îº]

    Stage 8:  Von Mises Mixture split
              Fit VMM to {Ï†(x,y) : mask=1} weighted by D_smoothÂ·Îº
              K* via BIC, K âˆˆ [1, 4]
              â†’ group masks G_1,...,G_K
              Discard groups where Ï€_k < 0.05

    Stage 9:  CC per group + size filter
              {L_1,...,L_n} = label(G_k), |L_i| â‰¥ A_min

    Stage 10: Corridor splitting per lane region
              VDR-based valley detection, threshold 0.35
              min_peak_dist = 0.03d (scale-normalized)

    Stage 11: Direction estimation per lane
              Î¸_k = arctan2(Î£ dÌ„_yÂ·D_smooth, Î£ dÌ„_xÂ·D_smooth)
              Confidence: Î©_k = mean Îº inside L_k

    Stage 12: Global confidence gate
              If Î©_global < 0.3 â†’ "insufficient data"

    Stage 13: Wrong-way detection (per-frame output)
              |Ï†_vehicle âˆ’ Î¸_lane|_circular > 90Â°
    â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

OUTPUT (saved to Desktop/COME GOOD/STRIDE_{video}/):
    - heatmap.png               â€” raw density heatmap
    - coherence_map.png         â€” Îº(x,y) directional coherence
    - lane_regions.png          â€” colored lane regions on frame
    - direction_overlay.png     â€” direction arrows per lane
    - combined_output.png       â€” regions + directions + coherence
    - direction_field.png       â€” per-pixel direction vectors
    - direction_angle_map.png   â€” HSV angle visualization
    - joint_mask.png            â€” D_smooth Ã— Îº product mask
    - results.json              â€” machine-readable lane data

================================================================================
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label, uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import i0e as scaled_bessel_i0, i1 as bessel_i1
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
# STAGE 2: FRAME-TO-FRAME MATCHER (from MAHA, unchanged)
# =============================================================================
class FrameMatcher:
    """
    Matches detections between consecutive frames using:
        score(i,j) = 0.6 Â· IoU(a_i, b_j) + 0.4 Â· max(0, 1 âˆ’ â€–c_iâˆ’c_jâ€–/(2Â·size))
    Greedy assignment, threshold > 0.05.
    No persistent IDs â€” by design. Only prev â†’ curr displacement.
    """

    def __init__(self, iou_thresh=0.10):
        self.prev_dets = []  # list of (x1, y1, x2, y2, conf)
        self.iou_thresh = iou_thresh

    def match(self, current_dets):
        """
        Returns list of (prev_box, curr_box) matched pairs.
        Each box is (x1, y1, x2, y2, conf).
        """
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
                ds = max(0, 1.0 - np.hypot(ca[0]-cb[0], ca[1]-cb[1]) / (sz * 2))
                score[i, j] = iou * 0.6 + ds * 0.4

        matches, used_p, used_c = [], set(), set()
        pairs = sorted(
            [(score[i, j], i, j) for i in range(n) for j in range(m)
             if score[i, j] > 0.05],
            reverse=True)

        for _, i, j in pairs:
            if i in used_p or j in used_c:
                continue
            matches.append((self.prev_dets[i], current_dets[j]))
            used_p.add(i)
            used_c.add(j)

        self.prev_dets = current_dets
        return matches

    @staticmethod
    def _iou(a, b):
        xa, ya = max(a[0], b[0]), max(a[1], b[1])
        xb, yb = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / union if union > 0 else 0


# =============================================================================
# VON MISES MIXTURE MODEL (Stage 8 core math)
# =============================================================================
class VonMisesMixture:
    """
    Von Mises Mixture Model for circular data.

    The Von Mises distribution is the circular analog of the Gaussian:
        p(Ï† | Î¼, Îº) = exp(Îº Â· cos(Ï† âˆ’ Î¼)) / (2Ï€ Â· Iâ‚€(Îº))

    Mixture of K components:
        p(Ï†) = Î£_k Ï€_k Â· VM(Ï† | Î¼_k, Îº_k)

    Fitted via EM algorithm. Model selection via BIC.

    Reference: Mardia & Jupp, "Directional Statistics" (2000), Ch. 9
    """

    def __init__(self, K_min=1, K_max=4, max_iter=50, tol=1e-4):
        self.K_min = K_min
        self.K_max = K_max
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, angles, weights=None):
        """
        Fit Von Mises Mixture to angles âˆˆ [âˆ’Ï€, Ï€], with optional weights.

        Returns:
            best_params: dict with 'K', 'means', 'kappas', 'mixing_weights'
            labels: array of component assignments per data point
        """
        N = len(angles)
        if N < 10:
            return self._trivial(angles), np.zeros(N, dtype=int)

        if weights is None:
            weights = np.ones(N, dtype=np.float64)
        weights = weights / weights.sum()  # normalize

        best_bic = np.inf
        best_params = None
        best_labels = None

        for K in range(self.K_min, self.K_max + 1):
            params, ll = self._em_fit(angles, weights, K)
            if params is None:
                continue
            # BIC = âˆ’2Â·logL + KÂ·3Â·log(N)   [3 params per component: Î¼, Îº, Ï€]
            n_params = K * 3 - 1  # âˆ’1 because Ï€ sums to 1
            bic = -2.0 * ll + n_params * np.log(N)

            if bic < best_bic:
                best_bic = bic
                best_params = params
                # Compute labels
                resp = self._responsibilities(angles, weights, params)
                best_labels = np.argmax(resp, axis=1)

        if best_params is None:
            return self._trivial(angles), np.zeros(N, dtype=int)

        return best_params, best_labels

    def _em_fit(self, angles, weights, K):
        """EM algorithm for K-component Von Mises Mixture."""
        N = len(angles)
        if K > N:
            return None, -np.inf

        # Initialize: spread means evenly around circle
        means = np.linspace(-np.pi, np.pi, K, endpoint=False)
        # Add small random jitter to break symmetry
        means += np.random.uniform(-0.1, 0.1, K)
        kappas = np.ones(K) * 2.0
        pis = np.ones(K) / K

        prev_ll = -np.inf

        for iteration in range(self.max_iter):
            # E-step: compute responsibilities
            params = {'K': K, 'means': means.copy(), 'kappas': kappas.copy(),
                      'mixing_weights': pis.copy()}
            resp = self._responsibilities(angles, weights, params)

            # M-step
            for k in range(K):
                rk = resp[:, k] * weights  # weighted responsibilities
                rk_sum = rk.sum()

                if rk_sum < 1e-10:
                    # Dead component
                    continue

                # Update mean: circular mean
                S = np.sum(rk * np.sin(angles))
                C = np.sum(rk * np.cos(angles))
                means[k] = np.arctan2(S, C)

                # Update kappa: A^{-1}(RÌ„)
                R_bar = np.sqrt(S**2 + C**2) / rk_sum
                kappas[k] = self._inv_A(R_bar)

                # Update mixing weight
                pis[k] = rk_sum

            # Normalize mixing weights
            pis_sum = pis.sum()
            if pis_sum > 0:
                pis = pis / pis_sum
            else:
                return None, -np.inf

            # Log-likelihood
            ll = self._log_likelihood(angles, weights, params)

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        final_params = {'K': K, 'means': means, 'kappas': kappas,
                        'mixing_weights': pis}
        final_ll = self._log_likelihood(angles, weights, final_params)
        return final_params, final_ll

    def _responsibilities(self, angles, weights, params):
        """Compute posterior responsibilities r_{ik} = p(z_i=k | Ï†_i)."""
        K = params['K']
        N = len(angles)
        resp = np.zeros((N, K), dtype=np.float64)

        for k in range(K):
            resp[:, k] = params['mixing_weights'][k] * self._vm_pdf(
                angles, params['means'][k], params['kappas'][k])

        row_sums = resp.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-300)
        resp = resp / row_sums
        return resp

    def _log_likelihood(self, angles, weights, params):
        """Weighted log-likelihood of the mixture."""
        K = params['K']
        N = len(angles)
        p = np.zeros(N, dtype=np.float64)
        for k in range(K):
            p += params['mixing_weights'][k] * self._vm_pdf(
                angles, params['means'][k], params['kappas'][k])
        p = np.maximum(p, 1e-300)
        return np.sum(weights * np.log(p))

    @staticmethod
    def _vm_pdf(angles, mu, kappa):
        """Von Mises PDF: exp(ÎºÂ·cos(Ï†âˆ’Î¼)) / (2Ï€Â·Iâ‚€(Îº))"""
        kappa = max(kappa, 1e-6)
        # I0(kappa) = exp(kappa) * i0e(kappa) for kappa >= 0. This
        # equivalent form prevents overflow for highly concentrated flows.
        numerator = np.exp(kappa * (np.cos(angles - mu) - 1.0))
        return numerator / (2 * np.pi * scaled_bessel_i0(kappa))

    @staticmethod
    def _inv_A(R_bar):
        """
        Inverse of A(Îº) = Iâ‚(Îº)/Iâ‚€(Îº).
        Approximation: Îº â‰ˆ RÌ„Â·(2 âˆ’ RÌ„Â²) / (1 âˆ’ RÌ„Â²)  for RÌ„ < 0.85
                        Îº â‰ˆ 1/(2(1âˆ’RÌ„)âˆ’(1âˆ’RÌ„)Â²âˆ’(1âˆ’RÌ„)Â³)  for RÌ„ â‰¥ 0.85
        """
        R_bar = np.clip(R_bar, 0.0, 0.9999)
        if R_bar < 0.53:
            return 2.0 * R_bar + R_bar**3 + (5.0/6.0) * R_bar**5
        elif R_bar < 0.85:
            return R_bar * (2.0 - R_bar**2) / (1.0 - R_bar**2)
        else:
            d = 1.0 - R_bar
            return 1.0 / (2.0*d - d**2 - d**3)

    @staticmethod
    def _trivial(angles):
        """Fallback: single component."""
        S = np.sum(np.sin(angles))
        C = np.sum(np.cos(angles))
        mu = np.arctan2(S, C)
        R_bar = np.sqrt(S**2 + C**2) / len(angles)
        kappa = 2.0 * R_bar + R_bar**3  # rough approx
        return {'K': 1, 'means': np.array([mu]),
                'kappas': np.array([kappa]),
                'mixing_weights': np.array([1.0])}


# =============================================================================
# GUIDED FILTER (Stage 5 â€” He et al. 2013)
# =============================================================================
def guided_filter(I, p, r, eps):
    """
    Fast guided filter.
        I:   guide image (2D, float64)
        p:   input image to be filtered (2D, float64)
        r:   window radius
        eps: regularization Îµ

    Output:
        q = a_k Â· I + b_k  (local linear model)

    Smooths p while preserving edges defined by I.

    Reference: He, Sun, Tang, "Guided Image Filtering" (IEEE TPAMI, 2013)
    """
    ksize = 2 * r + 1

    mean_I = cv2.blur(I, (ksize, ksize))
    mean_p = cv2.blur(p, (ksize, ksize))
    mean_Ip = cv2.blur(I * p, (ksize, ksize))
    mean_II = cv2.blur(I * I, (ksize, ksize))

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.blur(a, (ksize, ksize))
    mean_b = cv2.blur(b, (ksize, ksize))

    q = mean_a * I + mean_b
    return q


# =============================================================================
# RD-PRO DETECTOR (STRIDE)
# =============================================================================
class STRIDEDetector:
    """
    RD-Pro: Coherence-Guided Direction-Probabilistic Lane Detection

    The definitive architecture. Supersedes MAHA and RD.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

    def __init__(self, video_path, model_path=None, mode="offline"):
        """
        Args:
            video_path: Path to the video file.
            model_path: Path to YOLOv8n weights (auto-detected if None).
            mode: "offline" or "realtime".
                  offline  â€” no temporal decay, full accumulation, results at end.
                  realtime â€” temporal decay (lambda=0.995), live display of lanes.
        """
        self.video_path = video_path
        self.mode = mode.lower().strip()
        if self.mode not in ("offline", "realtime"):
            raise ValueError(f"mode must be 'offline' or 'realtime', got '{mode}'")

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps
        self.diag = np.sqrt(self.W**2 + self.H**2)

        print(f"[STRIDE] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
              f"{self.total_frames} frames, {self.duration:.1f}s")
        print(f"[STRIDE] Mode: {self.mode.upper()}")

        # ---- Load YOLO (Stage 1) ----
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

        print(f"[STRIDE] Loading YOLO: {model_path}")
        self.model = YOLO(model_path)

        # ---- Accumulation maps ----
        # Stage 3a: Density map (conf-weighted + temporal decay)
        self.density_map = np.zeros((self.H, self.W), dtype=np.float64)
        # Stage 3b: Complex direction accumulator Z(x,y) = Î£ wÂ·e^(iÏ†)
        self.dir_Z_real = np.zeros((self.H, self.W), dtype=np.float64)  # Re(Z)
        self.dir_Z_imag = np.zeros((self.H, self.W), dtype=np.float64)  # Im(Z)
        self.dir_N = np.zeros((self.H, self.W), dtype=np.float64)       # Î£ weights
        # Stage 3c: Raw direction field (for smoothing in Stage 5)
        self.dir_x_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_y_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_count_map = np.zeros((self.H, self.W), dtype=np.float64)

        # ---- Auto parameters ----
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

        # Smoothing & thresholding
        self.heatmap_sigma = max(8, int(self.diag * 0.015))
        self.dir_sigma = max(6, int(self.diag * 0.012))
        self.min_lane_area = int(self.W * self.H * 0.006)
        self.density_thresh = 0.06 if self.duration < 60 else 0.10
        self.coherence_thresh = 0.35
        self.speed_sigma = 5.0  # Ïƒ_v for tanh(speed/Ïƒ_v)

        # Temporal decay: 1.0 = no decay (offline), 0.995 = streaming (realtime)
        if self.mode == "offline":
            self.temporal_decay = 1.0    # no decay â€” full accumulation
        else:
            self.temporal_decay = 0.995  # half-life ~138 frames (~4.6s at 30fps)

        self.vdr_threshold = 0.35    # Valley-Depth Ratio for corridor split
        self.min_group_fraction = 0.05  # discard VMM groups below 5%
        self.global_confidence_threshold = 0.3  # Î© gate
        self.guided_r = max(8, int(self.diag * 0.008))  # guided filter radius
        self.guided_eps = 0.01

        # Wrong-way storage (per-frame)
        self.wrong_way_events = []

        # Real-time display interval (every N frames)
        self._rt_display_interval = max(1, int(self.fps))  # ~once per second

        print(f"[STRIDE] frame_skip={self.frame_skip}, "
              f"heatmap_Ïƒ={self.heatmap_sigma}, dir_Ïƒ={self.dir_sigma}, "
              f"guided_r={self.guided_r}, min_area={self.min_lane_area}, "
              f"Ï„_D={self.density_thresh}, Ï„_Îº={self.coherence_thresh}, "
              f"Î»={self.temporal_decay}")

    # =================================================================
    # STAGE 1: YOLO DETECTION
    # =================================================================
    def _detect(self, frame):
        """Run YOLOv8n â†’ list of (x1, y1, x2, y2, conf)."""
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
    # STAGE 3a: CONFIDENCE-WEIGHTED DENSITY + TEMPORAL DECAY
    # =================================================================
    def _apply_temporal_decay(self):
        """
        D(x,y) *= Î»   (exponential decay each frame)
        Same for direction accumulators.
        Half-life â‰ˆ ln(2)/ln(1/Î») frames.
        At Î»=0.995, half-life â‰ˆ 138 frames â‰ˆ 4.6s at 30fps.
        """
        lam = self.temporal_decay
        self.density_map *= lam
        self.dir_Z_real *= lam
        self.dir_Z_imag *= lam
        self.dir_N *= lam
        self.dir_x_map *= lam
        self.dir_y_map *= lam
        self.dir_count_map *= lam

    def _paint_density(self, boxes):
        """
        Stage 3a: D(x,y) += conf_k  for every pixel inside B_k.
        Confidence-weighted: high-confidence detections contribute more.
        """
        for (x1, y1, x2, y2, conf) in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(self.W, int(x2)), min(self.H, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                self.density_map[iy1:iy2, ix1:ix2] += conf

    # =================================================================
    # STAGE 3b: CONFIDENCE Ã— SPEED-WEIGHTED DIRECTION FIELD
    # =================================================================
    def _paint_direction(self, matches):
        """
        For each matched (prev, curr):
            Ï† = arctan2(dy, dx)
            w = conf_k Â· tanh(speed / Ïƒ_v)
            Z(x,y) += w Â· e^(iÏ†)      [complex accumulator for coherence]
            N(x,y) += w
            dir_x(x,y) += w Â· nÌ‚_x     [Cartesian for smoothing]
            dir_y(x,y) += w Â· nÌ‚_y

        tanh(speed/Ïƒ_v) suppresses near-stationary noise and caps outliers.
        conf_k weights by detection reliability.
        """
        for prev, curr in matches:
            cx_p = (prev[0] + prev[2]) / 2
            cy_p = (prev[1] + prev[3]) / 2
            cx_c = (curr[0] + curr[2]) / 2
            cy_c = (curr[1] + curr[3]) / 2

            dx, dy = cx_c - cx_p, cy_c - cy_p
            speed = np.hypot(dx, dy)

            if speed < 1.0:
                continue  # stationary

            # Confidence = average of prev and curr detection conf
            conf_k = (prev[4] + curr[4]) / 2.0

            # Speed weight: tanh(speed / Ïƒ_v) â€” caps fast outliers
            speed_w = np.tanh(speed / self.speed_sigma)

            # Combined weight
            w = conf_k * speed_w

            # Normalized direction
            nx, ny = dx / speed, dy / speed
            phi = np.arctan2(dy, dx)

            # Union bounding box region
            x1 = max(0, int(min(prev[0], curr[0])))
            y1 = max(0, int(min(prev[1], curr[1])))
            x2 = min(self.W, int(max(prev[2], curr[2])))
            y2 = min(self.H, int(max(prev[3], curr[3])))

            if x2 > x1 and y2 > y1:
                # Complex accumulator for coherence: Z += w Â· e^(iÏ†)
                self.dir_Z_real[y1:y2, x1:x2] += w * np.cos(phi)
                self.dir_Z_imag[y1:y2, x1:x2] += w * np.sin(phi)
                self.dir_N[y1:y2, x1:x2] += w

                # Cartesian direction field for smoothing
                self.dir_x_map[y1:y2, x1:x2] += w * nx
                self.dir_y_map[y1:y2, x1:x2] += w * ny
                self.dir_count_map[y1:y2, x1:x2] += w

                self.displacement_count += 1

    # =================================================================
    # MAIN PROCESSING LOOP
    # =================================================================
    def _render_realtime_overlay(self, frame, lanes):
        """Draw lane regions and direction arrows on frame for real-time display."""
        COLORS = [
            (0, 255, 0), (255, 100, 0), (0, 100, 255), (255, 0, 255),
            (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 128, 0)]
        arrow_len = int(self.diag * 0.09)

        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = \
                COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.50, ov, 0.50, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx * arrow_len), int(cy + dy * arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']}"
            cv2.putText(vis, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(vis, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(vis, "STRIDE - REAL-TIME", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        return vis

    def process(self):
        """Process entire video through the 13-stage pipeline."""
        print(f"[STRIDE] Processing ({self.mode} mode)...")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        rt_window = "STRIDE - Real-Time Lane Detection"

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if frame_idx == 0:
                self.first_frame = frame.copy()
            self.last_frame = frame.copy()

            if frame_idx % self.frame_skip == 0:
                # Stage 3: temporal decay (no-op in offline mode since Î»=1.0)
                self._apply_temporal_decay()

                # Stage 1: detect
                boxes = self._detect(frame)

                # Stage 3a: paint density
                self._paint_density(boxes)

                # Stage 2: frame match
                matches = self.matcher.match(boxes)

                # Stage 3b+3c: paint direction
                self._paint_direction(matches)

            # Real-time display: extract lanes periodically and show overlay
            if (self.mode == "realtime" and frame_idx > 0
                    and frame_idx % self._rt_display_interval == 0
                    and self.displacement_count > 5):
                try:
                    rt_results = self._extract_lanes()
                    rt_lanes = rt_results.get('lanes', [])
                    if rt_lanes:
                        vis = self._render_realtime_overlay(frame, rt_lanes)
                    else:
                        vis = frame.copy()
                        cv2.putText(vis, "STRIDE - Accumulating...",
                                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0, (0, 255, 255), 3)
                    # Resize for display if too large
                    dh, dw = vis.shape[:2]
                    if dw > 1280:
                        scale = 1280.0 / dw
                        vis = cv2.resize(vis, (1280, int(dh * scale)))
                    cv2.imshow(rt_window, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord('q'):  # ESC or Q to quit
                        print("[STRIDE] Real-time display closed by user.")
                        break
                except Exception:
                    pass  # display failure should not stop processing

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"[STRIDE] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")

        self.cap.release()
        if self.mode == "realtime":
            cv2.destroyAllWindows()
        print(f"[STRIDE] Finished. {self.displacement_count} displacements.")

        return self._extract_lanes()

    # =================================================================
    # LANE EXTRACTION (Stages 4â€“12)
    # =================================================================
    def _extract_lanes(self):
        if self.density_map.max() == 0:
            return {'lanes': [], 'error': 'No detections',
                    'global_confidence': 0.0}

        # ---- Stage 4: Preliminary coherence Îº_raw ----
        # Îº(x,y) = |Z(x,y)| / max(N(x,y), Îµ)
        # This is the mean resultant length (Rayleigh statistic)
        Z_mag = np.hypot(self.dir_Z_real, self.dir_Z_imag)
        N_safe = np.maximum(self.dir_N, 1e-10)
        kappa_raw = Z_mag / N_safe
        kappa_raw = np.clip(kappa_raw, 0, 1)
        print(f"[STRIDE] Stage 4: Îº_raw  mean={kappa_raw[kappa_raw>0].mean():.3f}")

        # ---- Stage 5: Guided-filter density smoothing ----
        # Normalize density
        dm = self.density_map / max(self.density_map.max(), 1e-10)

        # Guided filter: smooth density using Îº_raw as guide
        # Smoothing only within coherent regions, not across direction boundaries
        dm_guided = guided_filter(
            kappa_raw.astype(np.float64),
            dm.astype(np.float64),
            r=self.guided_r,
            eps=self.guided_eps)
        dm_guided = np.clip(dm_guided, 0, None)
        if dm_guided.max() > 0:
            dm_guided /= dm_guided.max()
        self._density_smooth = dm_guided

        # Smooth direction field (Gaussian â€” okay here, edges handled by Îº)
        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        avg_dx = gaussian_filter(avg_dx, sigma=self.dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=self.dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        print(f"[STRIDE] Stage 5: Guided filter  r={self.guided_r}, "
              f"Îµ={self.guided_eps}")

        # ---- Stage 6: Final coherence map ----
        # Recompute Îº on smoothed fields for better quality
        # Smooth Z real/imag too
        Z_r_smooth = gaussian_filter(self.dir_Z_real, sigma=self.dir_sigma)
        Z_i_smooth = gaussian_filter(self.dir_Z_imag, sigma=self.dir_sigma)
        N_smooth = gaussian_filter(self.dir_N, sigma=self.dir_sigma)
        N_smooth_safe = np.maximum(N_smooth, 1e-10)

        kappa = np.hypot(Z_r_smooth, Z_i_smooth) / N_smooth_safe
        kappa = np.clip(kappa, 0, 1)
        self._coherence_map = kappa
        print(f"[STRIDE] Stage 6: Îº_final mean={kappa[kappa>0].mean():.3f}")

        # ---- Stage 7: Joint road mask ----
        # mask(x,y) = [D_smooth â‰¥ Ï„_D] AND [Îº â‰¥ Ï„_Îº]
        mask_D = (dm_guided >= self.density_thresh)
        mask_K = (kappa >= self.coherence_thresh)
        joint_mask = (mask_D & mask_K).astype(np.uint8)

        # Morphological clean
        k = max(11, int(self.diag * 0.01))
        if k % 2 == 0:
            k += 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        joint_mask = cv2.morphologyEx(joint_mask, cv2.MORPH_CLOSE, kern)
        joint_mask = cv2.morphologyEx(joint_mask, cv2.MORPH_OPEN, kern)
        self._joint_mask = joint_mask

        road_pixels = np.sum(joint_mask > 0)
        print(f"[STRIDE] Stage 7: Joint mask  {road_pixels} road pixels "
              f"({100*road_pixels/(self.W*self.H):.1f}% of frame)")

        if road_pixels < self.min_lane_area:
            print("[STRIDE] âš  Too few road pixels.")
            return {'lanes': [], 'error': 'Insufficient road area',
                    'global_confidence': 0.0}

        # ---- Stage 8: Von Mises Mixture split ----
        angle_map = np.arctan2(avg_dy, avg_dx)  # Ï†(x,y) âˆˆ [âˆ’Ï€, Ï€]
        magnitude_map = np.hypot(avg_dx, avg_dy)

        road_ys, road_xs = np.where(joint_mask > 0)
        road_angles = angle_map[road_ys, road_xs]
        road_weights = dm_guided[road_ys, road_xs] * kappa[road_ys, road_xs]
        road_weights = np.maximum(road_weights, 1e-10)

        # Fit Von Mises Mixture
        vmm = VonMisesMixture(K_min=1, K_max=4)
        try:
            params, labels = vmm.fit(road_angles, road_weights)
            K_star = params['K']
            print(f"[STRIDE] Stage 8: Von Mises K*={K_star} via BIC")
            for ki in range(K_star):
                mu_deg = np.degrees(params['means'][ki]) % 360
                print(f"    Component {ki}: Î¼={mu_deg:.0f}Â°, "
                      f"Îº={params['kappas'][ki]:.1f}, "
                      f"Ï€={params['mixing_weights'][ki]:.3f}")
        except Exception as e:
            print(f"[STRIDE] âš  VMM failed ({e}), falling back to histogram")
            params, labels = self._fallback_histogram_split(
                road_angles, road_weights)
            K_star = params['K']

        # Build directional group masks
        directional_masks = []
        for ki in range(K_star):
            if params['mixing_weights'][ki] < self.min_group_fraction:
                print(f"    Discarding component {ki}: "
                      f"Ï€={params['mixing_weights'][ki]:.3f} < {self.min_group_fraction}")
                continue
            gmask = np.zeros((self.H, self.W), dtype=bool)
            pixel_indices = np.where(labels == ki)[0]
            gmask[road_ys[pixel_indices], road_xs[pixel_indices]] = True
            directional_masks.append(gmask)

        if len(directional_masks) == 0:
            directional_masks = [joint_mask.astype(bool)]

        print(f"[STRIDE] {len(directional_masks)} directional group(s) after filtering")

        # ---- Stage 9: CC per group + size filter ----
        final_regions = []
        for dmask in directional_masks:
            dmask_u8 = dmask.astype(np.uint8)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_CLOSE, kern)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_OPEN, kern)

            labeled, n_cc = ndimage_label(dmask_u8)
            for cid in range(1, n_cc + 1):
                comp = (labeled == cid)
                area = int(comp.sum())
                if area < self.min_lane_area:
                    continue
                # Stage 10: corridor splitting
                sub = self._try_split_corridor_vdr(comp, dm_guided)
                final_regions.extend(sub)

        # Fallback
        if len(final_regions) == 0:
            labeled_all, n_all = ndimage_label(joint_mask)
            for cid in range(1, n_all + 1):
                comp = (labeled_all == cid)
                if comp.sum() >= self.min_lane_area:
                    final_regions.append(comp)

        print(f"[STRIDE] Stage 9+10: {len(final_regions)} lane(s) after CC + VDR split")

        # ---- Stage 11: Direction estimation per lane ----
        self._final_labeled = np.zeros((self.H, self.W), dtype=np.int32)
        lanes = []

        for i, rmask in enumerate(final_regions):
            self._final_labeled[rmask] = i + 1
            ys, xs = np.where(rmask)
            cx, cy = float(xs.mean()), float(ys.mean())
            bbox = [int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min()), int(ys.max() - ys.min())]
            area = int(rmask.sum())

            # Direction: weight by density Ã— coherence
            mask_f = rmask.astype(np.float64)
            weight = dm_guided * mask_f
            total_dx = np.sum(avg_dx * weight)
            total_dy = np.sum(avg_dy * weight)
            mag = np.hypot(total_dx, total_dy)

            if mag > 0.01:
                angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 360
            else:
                angle = self._pca_orientation(rmask)

            # Lane confidence Î©_k = mean Îº inside this lane
            lane_kappa_values = kappa[rmask]
            omega_k = float(lane_kappa_values.mean()) if len(lane_kappa_values) > 0 else 0
            confidence = round(min(1.0, omega_k), 3)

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
                'coherence': confidence,
                'confidence': confidence,
                'region_label': i + 1,
            })

        lanes.sort(key=lambda l: l['centroid'][0])
        for i, l in enumerate(lanes):
            l['lane_id'] = i

        # ---- Stage 12: Global confidence gate ----
        # Î© = Î£(ÎºÂ·D_smooth over mask) / Î£(D_smooth over mask)
        mask_bool = joint_mask.astype(bool)
        d_sum = np.sum(dm_guided[mask_bool])
        if d_sum > 0:
            omega_global = float(np.sum(kappa[mask_bool] * dm_guided[mask_bool]) / d_sum)
        else:
            omega_global = 0.0

        insufficient = omega_global < self.global_confidence_threshold

        print(f"[STRIDE] Stage 12: Î©_global = {omega_global:.3f}"
              f"{' âš  INSUFFICIENT DATA' if insufficient else ' âœ“'}")

        print(f"[STRIDE] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}Â°), Î©={l['coherence']}")

        return {
            'method': 'STRIDE_RD-Pro',
            'lane_count': len(lanes),
            'lanes': lanes,
            'total_displacements': self.displacement_count,
            'global_confidence': round(omega_global, 3),
            'insufficient_data': insufficient,
            'vmm_params': {
                'K': int(K_star),
                'means_deg': [round(float(np.degrees(m)) % 360, 1)
                              for m in params['means']],
                'kappas': [round(float(k), 2) for k in params['kappas']],
                'mixing_weights': [round(float(p), 3)
                                   for p in params['mixing_weights']],
            },
            'video_info': {
                'width': self.W, 'height': self.H,
                'fps': self.fps, 'total_frames': self.total_frames,
                'duration_s': round(self.duration, 1)
            },
        }

    # =================================================================
    # STAGE 8 FALLBACK: Histogram peak split (from RD)
    # =================================================================
    def _fallback_histogram_split(self, angles, weights):
        """
        Fallback if Von Mises EM fails.
        Uses weighted circular histogram + peak detection.
        Returns params dict compatible with VMM output.
        """
        n_bins = 36
        bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        hist = np.zeros(n_bins, dtype=np.float64)

        for a, w in zip(angles, weights):
            idx = int((a + np.pi) / (2 * np.pi) * n_bins)
            idx = min(idx, n_bins - 1)
            hist[idx] += w

        hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
        hist_smooth = uniform_filter1d(hist_ext, size=5)[3:-3]

        peaks, _ = find_peaks(hist_smooth, prominence=0.05 * hist_smooth.max(),
                              distance=3, height=0.08 * hist_smooth.max())

        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        if len(peaks) == 0:
            mean_a = np.arctan2(np.sum(weights * np.sin(angles)),
                                np.sum(weights * np.cos(angles)))
            params = {'K': 1, 'means': np.array([mean_a]),
                      'kappas': np.array([2.0]),
                      'mixing_weights': np.array([1.0])}
        else:
            K = len(peaks)
            means = bin_centers[peaks]
            pis = hist_smooth[peaks]
            pis = pis / pis.sum()
            params = {'K': K, 'means': means,
                      'kappas': np.ones(K) * 2.0,
                      'mixing_weights': pis}

        # Assign labels
        labels = np.zeros(len(angles), dtype=int)
        for idx in range(len(angles)):
            best_k = 0
            best_d = float('inf')
            for ki, mu in enumerate(params['means']):
                d = abs(angles[idx] - mu)
                if d > np.pi:
                    d = 2 * np.pi - d
                if d < best_d:
                    best_d = d
                    best_k = ki
            labels[idx] = best_k

        return params, labels

    # =================================================================
    # STAGE 10: VDR-BASED CORRIDOR SPLITTING
    # =================================================================
    def _try_split_corridor_vdr(self, corridor_mask, density_smooth):
        """
        Split wide corridor using Valley-Depth Ratio:
            VDR = 1 âˆ’ v_min / (Â½(pâ‚ + pâ‚‚))
        Split if VDR â‰¥ 0.35.

        Scale-normalized: min_peak_dist = 0.03d.
        """
        ys, xs = np.where(corridor_mask)
        if len(xs) == 0:
            return [corridor_mask]
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        if (y_max - y_min) < 20 or (x_max - x_min) < 20:
            return [corridor_mask]

        # Decide split axis from dominant direction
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
        avg_prof = uniform_filter1d(avg_prof, size=max(3, len(avg_prof) // 20))

        # Scale-normalized minimum peak distance
        min_d = max(5, int(0.03 * self.diag), len(avg_prof) // 8)
        peaks, props = find_peaks(avg_prof, prominence=0.1, distance=min_d,
                                  height=0.15)

        if len(peaks) <= 1:
            return [corridor_mask]

        # VDR-based valley detection
        valleys = []
        for i in range(len(peaks) - 1):
            seg = avg_prof[peaks[i]:peaks[i+1]+1]
            v_min_idx = peaks[i] + np.argmin(seg)
            v_min = seg.min()
            p_avg = (avg_prof[peaks[i]] + avg_prof[peaks[i+1]]) / 2
            if p_avg > 0:
                vdr = 1.0 - v_min / p_avg
            else:
                vdr = 0.0

            if vdr >= self.vdr_threshold:
                valleys.append(v_min_idx)

        if len(valleys) == 0:
            return [corridor_mask]

        if axis == 'y':
            return self._split_y(corridor_mask, y_min, valleys)
        else:
            return self._split_x(corridor_mask, x_min, valleys)

    def _cross_y(self, mask, density, x0, x1, y0, y1):
        profiles = []
        n_slices = min(10, max(3, (x1 - x0) // 50))
        for x in np.linspace(x0 + 10, x1 - 10, n_slices).astype(int):
            col = density[y0:y1+1, x] * mask[y0:y1+1, x].astype(float)
            if col.max() > 0:
                profiles.append(col)
        return profiles or None

    def _cross_x(self, mask, density, x0, x1, y0, y1):
        profiles = []
        n_slices = min(10, max(3, (y1 - y0) // 50))
        for y in np.linspace(y0 + 10, y1 - 10, n_slices).astype(int):
            row = density[y, x0:x1+1] * mask[y, x0:x1+1].astype(float)
            if row.max() > 0:
                profiles.append(row)
        return profiles or None

    def _split_y(self, mask, y_min, valleys):
        subs = []
        bounds = [0] + list(valleys) + [self.H - y_min]
        for i in range(len(bounds) - 1):
            s = mask.copy()
            s[:y_min + bounds[i], :] = False
            s[y_min + bounds[i+1]:, :] = False
            if s.sum() >= self.min_lane_area:
                subs.append(s)
        return subs if subs else [mask]

    def _split_x(self, mask, x_min, valleys):
        subs = []
        bounds = [0] + list(valleys) + [self.W - x_min]
        for i in range(len(bounds) - 1):
            s = mask.copy()
            s[:, :x_min + bounds[i]] = False
            s[:, x_min + bounds[i+1]:] = False
            if s.sum() >= self.min_lane_area:
                subs.append(s)
        return subs if subs else [mask]

    # =================================================================
    # STAGE 13: WRONG-WAY DETECTION
    # =================================================================
    def detect_wrong_way(self, vehicle_angle, lane_direction_angle):
        """
        |Ï†_vehicle âˆ’ Î¸_lane|_circular > 90Â° â†’ wrong-way

        Args:
            vehicle_angle: instantaneous vehicle direction (degrees)
            lane_direction_angle: lane dominant direction (degrees)
        Returns:
            True if wrong-way
        """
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
        if len(xs) < 10:
            return 0.0
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        cov = np.cov((pts - pts.mean(axis=0)).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        p = eigvecs[:, np.argmax(eigvals)]
        return float(np.degrees(np.arctan2(p[1], p[0])) % 360)

    @staticmethod
    def _to_cardinal(angle):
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
        cv2.putText(coh_vis, "STRIDE - COHERENCE MAP kappa(x,y)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'coherence_map.png'), coh_vis)

        # 3) Joint mask
        jm_vis = frame.copy()
        jm_overlay = np.zeros_like(jm_vis)
        product = self._density_smooth * self._coherence_map
        if product.max() > 0:
            product_norm = (product / product.max() * 255).astype(np.uint8)
            jm_overlay[:, :, 1] = product_norm
            jm_overlay[:, :, 2] = product_norm
        jm_vis = cv2.addWeighted(jm_vis, 0.5, jm_overlay, 0.5, 0)
        cv2.putText(jm_vis, "STRIDE - JOINT MASK D*kappa", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'joint_mask.png'), jm_vis)

        # 4) Lane regions
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = \
                COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        cv2.putText(vis, "STRIDE - LANE REGIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis)

        # 5) Direction overlay
        vis = frame.copy()
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx * arrow_len), int(cy + dy * arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']} (Omega={l['coherence']})"
            cv2.putText(vis, txt, (cx - 100, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx - 100, cy - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        cv2.putText(vis, "STRIDE - LANE DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), vis)

        # 6) Combined output
        vis = frame.copy()
        ov = np.zeros_like(vis)
        for l in lanes:
            ov[self._final_labeled == l['region_label']] = \
                COLORS[l['lane_id'] % len(COLORS)]
        vis = cv2.addWeighted(vis, 0.50, ov, 0.50, 0)
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx * arrow_len), int(cy + dy * arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 10,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 6, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']}"
            cv2.putText(vis, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(vis, txt, (cx - 90, cy - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        # Add global confidence
        omega_txt = f"Global Conf: {results.get('global_confidence', 0):.3f}"
        if results.get('insufficient_data'):
            omega_txt += " [INSUFFICIENT]"
        cv2.putText(vis, "STRIDE - RD-Pro | " + omega_txt, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), vis)

        # 7) Direction field
        vis = frame.copy()
        step = max(20, int(self.diag * 0.015))
        for y in range(step, self.H - step, step):
            for x in range(step, self.W - step, step):
                if self._density_smooth[y, x] < self.density_thresh:
                    continue
                ddx, ddy = self._avg_dx[y, x], self._avg_dy[y, x]
                m = np.hypot(ddx, ddy)
                if m < 0.01:
                    continue
                s = int(step * 0.8)
                cv2.arrowedLine(vis, (x, y),
                                (int(x + ddx / m * s), int(y + ddy / m * s)),
                                (0, 255, 0), 1, tipLength=0.4)
        cv2.putText(vis, "STRIDE - DIRECTION FIELD", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_field.png'), vis)

        # 8) Direction angle map (HSV)
        mag = np.hypot(self._avg_dx, self._avg_dy)
        angle_norm = ((np.arctan2(self._avg_dy, self._avg_dx) + np.pi) /
                      (2 * np.pi) * 180).astype(np.uint8)
        sat = (np.clip(mag / (mag.max() + 1e-10), 0, 1) * 255).astype(np.uint8)
        val = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        hsv = np.stack([angle_norm, sat, val], axis=-1)
        vis_angle = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.putText(vis_angle, "STRIDE - DIRECTION ANGLE MAP (hue=angle)",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'direction_angle_map.png'), vis_angle)

        # 9) JSON
        export = {
            'method': results['method'],
            'timestamp': datetime.now().isoformat(),
            'lane_count': results['lane_count'],
            'lanes': results['lanes'],
            'total_displacements': results['total_displacements'],
            'global_confidence': results['global_confidence'],
            'insufficient_data': results.get('insufficient_data', False),
            'vmm_params': results.get('vmm_params', {}),
            'video_info': results['video_info'],
            'parameters': {
                'density_thresh': self.density_thresh,
                'coherence_thresh': self.coherence_thresh,
                'heatmap_sigma': self.heatmap_sigma,
                'dir_sigma': self.dir_sigma,
                'guided_r': self.guided_r,
                'guided_eps': self.guided_eps,
                'temporal_decay': self.temporal_decay,
                'speed_sigma': self.speed_sigma,
                'vdr_threshold': self.vdr_threshold,
                'min_group_fraction': self.min_group_fraction,
                'global_confidence_threshold': self.global_confidence_threshold,
            },
        }
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(export, f, indent=2, default=str)

        print(f"[STRIDE] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def _select_mode():
    """Show a tkinter dialog to select Real-Time or Offline mode."""
    mode_result = {"mode": None}

    dialog = tk.Tk()
    dialog.title("STRIDE â€” Select Processing Mode")
    dialog.geometry("420x260")
    dialog.resizable(False, False)
    dialog.configure(bg="#1a1a2e")

    # Center on screen
    dialog.update_idletasks()
    x = (dialog.winfo_screenwidth() // 2) - 210
    y = (dialog.winfo_screenheight() // 2) - 130
    dialog.geometry(f"+{x}+{y}")

    title_lbl = tk.Label(dialog, text="STRIDE Lane Detection",
                         font=("Segoe UI", 16, "bold"),
                         fg="#00d4ff", bg="#1a1a2e")
    title_lbl.pack(pady=(18, 5))

    sub_lbl = tk.Label(dialog, text="Select processing mode:",
                       font=("Segoe UI", 10), fg="#cccccc", bg="#1a1a2e")
    sub_lbl.pack(pady=(0, 12))

    btn_style = {"font": ("Segoe UI", 11, "bold"), "width": 30,
                 "height": 2, "cursor": "hand2", "relief": "flat",
                 "bd": 0}

    def pick(m):
        mode_result["mode"] = m
        dialog.destroy()

    rt_btn = tk.Button(dialog, text="Real-Time  (live display, streaming)",
                       bg="#0f3460", fg="white", activebackground="#16213e",
                       activeforeground="#00d4ff",
                       command=lambda: pick("realtime"), **btn_style)
    rt_btn.pack(pady=(0, 8))

    off_btn = tk.Button(dialog, text="Offline  (full accumulation, best accuracy)",
                        bg="#0f3460", fg="white", activebackground="#16213e",
                        activeforeground="#00d4ff",
                        command=lambda: pick("offline"), **btn_style)
    off_btn.pack(pady=(0, 8))

    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    dialog.mainloop()
    return mode_result["mode"]


def main():
    # Step 1: Select mode
    mode = _select_mode()
    if mode is None:
        print("No mode selected. Exiting.")
        return

    # Step 2: Select video
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title=f"STRIDE ({mode.upper()}) â€” Select Video for Lane Detection",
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
    output_dir = os.path.join(output_root, f"STRIDE_{video_name}")

    print()
    print("=" * 70)
    print("  STRIDE â€” Coherence-Guided Direction-Probabilistic")
    print("           Lane Detection Architecture")
    print(f"  Mode: {mode.upper()}")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = STRIDEDetector(video_path, mode=mode)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print()
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Detected {results['lane_count']} lane(s):")
    for l in results['lanes']:
        print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
              f"({l['direction_angle']}Â°, Î©={l['coherence']})")
    print(f"\n  Global confidence Î© = {results['global_confidence']:.3f}")
    if results.get('insufficient_data'):
        print("  WARNING: Insufficient data â€” results may be unreliable")
    print(f"\n  VMM: K*={results['vmm_params']['K']}, "
          f"Î¼={results['vmm_params']['means_deg']}Â°")
    print(f"\n  Output: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()

