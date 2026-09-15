"""
MANIPRIYA3 — RD-Pro (Final Recommended Version): Coherence-Guided
              Direction-Probabilistic Lane Detection
================================================================================

The DEFINITIVE architecture. Final recommended version for publication.

EVOLUTION PATH:
    MAHA → RD → RD-Plus (MANIPRIYA2) → **RD-Pro (this)**

WHAT THIS ADDS OVER MANIPRIYA2 (RD-Plus):
    1. Von Mises Mixture Model split with BIC selection  (principled, not heuristic)
    2. Guided-filter density smoothing using κ as guide   (edge-preserving feedback)
    3. VDR corridor splitting  (sweepable, theory-backed)
    4. Global confidence gate Ω  (failure detection)

MATHEMATICAL NOVELTIES (ALL PRESENT IN THIS FILE):
    ► Coherence map κ(x,y) = |Z(x,y)| / N(x,y)  — Rayleigh statistic (Mardia & Jupp 2000)
    ► Von Mises PDF: p(φ|μ,κ) = exp(κ·cos(φ−μ)) / (2π·I₀(κ))
    ► EM for VMM: E-step responsibilities → M-step circular mean + A⁻¹(R̄) → BIC selection
    ► Guided filter: q = ā_k·I + b̄_k  (He et al. 2013) with κ as guide image
    ► VDR = 1 − v_min / ½(p₁+p₂)  — sweepable corridor split threshold
    ► Temporal decay λ^(T−t) with half-life ≈ ln2/ln(1/λ) frames
    ► Wrong-way: |φ_vehicle − θ_lane|_circ > 90°

PIPELINE (13 Stages):
    ══════════════════════════════════════════════════════
    Stage 1:  YOLOv8n detection → boxes with conf_k
    Stage 2:  Frame matching (MAHA scoring)
    Stage 3:  Conf × speed-weighted accumulation + temporal decay
       3a:    Density:   D(x,y) += λ^(T−t) · conf_k
       3b:    Direction: Z(x,y) += conf_k · tanh(speed/σ_v) · e^(iφ)
       3c:    Raw dir fields for Stage 5
    Stage 4:  Preliminary coherence κ_raw = |Z|/N
    Stage 5:  Guided-filter density smoothing (κ_raw as guide)
    Stage 6:  Final coherence map κ on smoothed fields
    Stage 7:  Joint road mask: D_smooth ≥ τ_D AND κ ≥ τ_κ
    Stage 8:  Von Mises Mixture split (BIC, K∈[1,4])
    Stage 9:  CC per group + size filter
    Stage 10: VDR corridor splitting (threshold 0.35)
    Stage 11: Direction estimation + lane confidence Ω_k = mean(κ)
    Stage 12: Global confidence gate: Ω < 0.3 → "insufficient"
    Stage 13: Wrong-way detection
    ══════════════════════════════════════════════════════

ABLATION DESIGN:
    ┌─────────────────────────────────────────────────────────────┐
    │ MANIPRIYA3 vs MANIPRIYA2: impact of VMM + guided + VDR     │
    │ MANIPRIYA2 vs RD:         impact of coherence + conf wt    │
    │ RD vs MAHA:               impact of direction-first split  │
    └─────────────────────────────────────────────────────────────┘

OUTPUT: Desktop/COME GOOD/MANIPRIYA3_{video}/
    ═ heatmap.png, coherence_map.png, joint_mask.png, lane_regions.png
    ═ direction_overlay.png, combined_output.png, direction_field.png
    ═ direction_angle_map.png, results.json

================================================================================
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as ndimage_label, uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import i0 as bessel_i0, i1 as bessel_i1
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
    score(i,j) = 0.6 · IoU(a_i, b_j) + 0.4 · max(0, 1 − ‖c_i−c_j‖/(2·size))
    Greedy assignment, threshold > 0.05.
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
            used_p.add(i); used_c.add(j)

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
        p(φ | μ, κ) = exp(κ · cos(φ − μ)) / (2π · I₀(κ))

    Mixture of K components:
        p(φ) = Σ_k π_k · VM(φ | μ_k, κ_k)

    Fitted via EM algorithm. Model selection via BIC:
        BIC = −2·logL + (3K−1)·log(N)

    Reference: Mardia & Jupp, "Directional Statistics" (2000), Ch. 9
    """

    def __init__(self, K_min=1, K_max=4, max_iter=50, tol=1e-4):
        self.K_min = K_min
        self.K_max = K_max
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, angles, weights=None):
        """
        Fit Von Mises Mixture to angles ∈ [−π, π], with optional weights.

        Returns:
            best_params: dict with 'K', 'means', 'kappas', 'mixing_weights'
            labels: array of component assignments per data point
        """
        N = len(angles)
        if N < 10:
            return self._trivial(angles), np.zeros(N, dtype=int)

        if weights is None:
            weights = np.ones(N, dtype=np.float64)
        weights = weights / weights.sum()

        best_bic = np.inf
        best_params = None
        best_labels = None

        for K in range(self.K_min, self.K_max + 1):
            params, ll = self._em_fit(angles, weights, K)
            if params is None:
                continue
            n_params = K * 3 - 1
            bic = -2.0 * ll + n_params * np.log(N)

            if bic < best_bic:
                best_bic = bic
                best_params = params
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

        # Initialize: spread means evenly + jitter
        means = np.linspace(-np.pi, np.pi, K, endpoint=False)
        means += np.random.uniform(-0.1, 0.1, K)
        kappas = np.ones(K) * 2.0
        pis = np.ones(K) / K

        prev_ll = -np.inf

        for iteration in range(self.max_iter):
            # E-step
            params = {'K': K, 'means': means.copy(), 'kappas': kappas.copy(),
                      'mixing_weights': pis.copy()}
            resp = self._responsibilities(angles, weights, params)

            # M-step
            for k in range(K):
                rk = resp[:, k] * weights
                rk_sum = rk.sum()
                if rk_sum < 1e-10:
                    continue

                # Circular mean
                S = np.sum(rk * np.sin(angles))
                C = np.sum(rk * np.cos(angles))
                means[k] = np.arctan2(S, C)

                # κ via inverse A function: A(κ) = I₁(κ)/I₀(κ)
                R_bar = np.sqrt(S**2 + C**2) / rk_sum
                kappas[k] = self._inv_A(R_bar)

                # Mixing weight
                pis[k] = rk_sum

            pis_sum = pis.sum()
            if pis_sum > 0:
                pis = pis / pis_sum
            else:
                return None, -np.inf

            ll = self._log_likelihood(angles, weights, params)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        final_params = {'K': K, 'means': means, 'kappas': kappas,
                        'mixing_weights': pis}
        final_ll = self._log_likelihood(angles, weights, final_params)
        return final_params, final_ll

    def _responsibilities(self, angles, weights, params):
        """Posterior responsibilities r_{ik} = p(z_i=k | φ_i)."""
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
        """Von Mises PDF: exp(κ·cos(φ−μ)) / (2π·I₀(κ))"""
        kappa = max(kappa, 1e-6)
        return np.exp(kappa * np.cos(angles - mu)) / (2 * np.pi * bessel_i0(kappa))

    @staticmethod
    def _inv_A(R_bar):
        """
        Inverse of A(κ) = I₁(κ)/I₀(κ).

        Approximation:
            R̄ < 0.53:   κ ≈ 2R̄ + R̄³ + (5/6)R̄⁵
            R̄ < 0.85:   κ ≈ R̄(2−R̄²)/(1−R̄²)
            R̄ ≥ 0.85:   κ ≈ 1/(2d − d² − d³), d = 1−R̄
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
        kappa = 2.0 * R_bar + R_bar**3
        return {'K': 1, 'means': np.array([mu]),
                'kappas': np.array([kappa]),
                'mixing_weights': np.array([1.0])}


# =============================================================================
# GUIDED FILTER (Stage 5 — He et al. 2013)
# =============================================================================
def guided_filter(I, p, r, eps):
    """
    Fast guided filter.
        I:   guide image (κ — coherence map)
        p:   input image (density map D)
        r:   window radius
        eps: regularization ε

    Output:  q = ā_k · I + b̄_k  (local linear model)

    Key insight: κ as guide means smoothing RESPECTS direction boundaries.
    Density is smoothed only within coherent regions.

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
# MANIPRIYA3 — RD-Pro DETECTOR (FINAL VERSION)
# =============================================================================
class MANIPRIYA3Detector:
    """
    RD-Pro: Coherence-Guided Direction-Probabilistic Lane Detection.
    The FINAL recommended architecture for publication.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck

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

        print(f"[MANIPRIYA3] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
              f"{self.total_frames} frames, {self.duration:.1f}s")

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

        print(f"[MANIPRIYA3] Loading YOLO: {model_path}")
        self.model = YOLO(model_path)

        # ---- Accumulation maps ----
        self.density_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_Z_real = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_Z_imag = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_N = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_x_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_y_map = np.zeros((self.H, self.W), dtype=np.float64)
        self.dir_count_map = np.zeros((self.H, self.W), dtype=np.float64)

        # Auto frame skip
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

        # ---- Parameters ----
        self.heatmap_sigma = max(8, int(self.diag * 0.015))
        self.dir_sigma = max(6, int(self.diag * 0.012))
        self.min_lane_area = int(self.W * self.H * 0.006)
        self.density_thresh = 0.06 if self.duration < 60 else 0.10
        self.coherence_thresh = 0.35
        self.speed_sigma = 5.0         # σ_v for tanh
        self.temporal_decay = 0.995    # λ per frame
        self.vdr_threshold = 0.35      # Valley-Depth Ratio
        self.min_group_fraction = 0.05 # discard VMM groups below 5%
        self.global_confidence_threshold = 0.3  # Ω gate
        self.guided_r = max(8, int(self.diag * 0.008))
        self.guided_eps = 0.01

        self.wrong_way_events = []

        print(f"[MANIPRIYA3] frame_skip={self.frame_skip}, "
              f"σ_heat={self.heatmap_sigma}, σ_dir={self.dir_sigma}, "
              f"guided_r={self.guided_r}, τ_D={self.density_thresh}, "
              f"τ_κ={self.coherence_thresh}, VDR={self.vdr_threshold}")

    # =================================================================
    # STAGE 1: YOLO DETECTION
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
        """D *= λ.  Half-life ≈ ln2/ln(1/λ) frames.  At λ=0.995: ~138 frames."""
        lam = self.temporal_decay
        self.density_map *= lam
        self.dir_Z_real *= lam
        self.dir_Z_imag *= lam
        self.dir_N *= lam
        self.dir_x_map *= lam
        self.dir_y_map *= lam
        self.dir_count_map *= lam

    # =================================================================
    # STAGE 3a: CONFIDENCE-WEIGHTED DENSITY
    # =================================================================
    def _paint_density(self, boxes):
        for (x1, y1, x2, y2, conf) in boxes:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(self.W, int(x2)), min(self.H, int(y2))
            if ix2 > ix1 and iy2 > iy1:
                self.density_map[iy1:iy2, ix1:ix2] += conf

    # =================================================================
    # STAGE 3b: CONF × SPEED-WEIGHTED DIRECTION FIELD
    # =================================================================
    def _paint_direction(self, matches):
        """
        w = conf_k · tanh(speed / σ_v)
        Z(x,y) += w · e^(iφ)
        N(x,y) += w
        dir_x(x,y) += w · n̂_x
        """
        for prev, curr in matches:
            cx_p = (prev[0] + prev[2]) / 2
            cy_p = (prev[1] + prev[3]) / 2
            cx_c = (curr[0] + curr[2]) / 2
            cy_c = (curr[1] + curr[3]) / 2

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
    # MAIN PROCESSING LOOP
    # =================================================================
    def process(self):
        print(f"[MANIPRIYA3] Processing...")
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
                print(f"[MANIPRIYA3] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")

        self.cap.release()
        print(f"[MANIPRIYA3] Finished. {self.displacement_count} displacements.")
        return self._extract_lanes()

    # =================================================================
    # LANE EXTRACTION (Stages 4–12)
    # =================================================================
    def _extract_lanes(self):
        if self.density_map.max() == 0:
            return {'lanes': [], 'error': 'No detections',
                    'global_confidence': 0.0}

        # ---- Stage 4: Preliminary coherence κ_raw ----
        Z_mag = np.hypot(self.dir_Z_real, self.dir_Z_imag)
        N_safe = np.maximum(self.dir_N, 1e-10)
        kappa_raw = Z_mag / N_safe
        kappa_raw = np.clip(kappa_raw, 0, 1)
        print(f"[MANIPRIYA3] Stage 4: κ_raw mean={kappa_raw[kappa_raw>0].mean():.3f}")

        # ---- Stage 5: Guided-filter density smoothing ----
        dm = self.density_map / max(self.density_map.max(), 1e-10)

        dm_guided = guided_filter(
            kappa_raw.astype(np.float64),
            dm.astype(np.float64),
            r=self.guided_r,
            eps=self.guided_eps)
        dm_guided = np.clip(dm_guided, 0, None)
        if dm_guided.max() > 0:
            dm_guided /= dm_guided.max()
        self._density_smooth = dm_guided

        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        avg_dx = gaussian_filter(avg_dx, sigma=self.dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=self.dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        print(f"[MANIPRIYA3] Stage 5: Guided filter r={self.guided_r}, ε={self.guided_eps}")

        # ---- Stage 6: Final coherence map ----
        Z_r_smooth = gaussian_filter(self.dir_Z_real, sigma=self.dir_sigma)
        Z_i_smooth = gaussian_filter(self.dir_Z_imag, sigma=self.dir_sigma)
        N_smooth = gaussian_filter(self.dir_N, sigma=self.dir_sigma)
        N_smooth_safe = np.maximum(N_smooth, 1e-10)
        kappa = np.hypot(Z_r_smooth, Z_i_smooth) / N_smooth_safe
        kappa = np.clip(kappa, 0, 1)
        self._coherence_map = kappa
        print(f"[MANIPRIYA3] Stage 6: κ_final mean={kappa[kappa>0].mean():.3f}")

        # ---- Stage 7: Joint road mask ----
        mask_D = (dm_guided >= self.density_thresh)
        mask_K = (kappa >= self.coherence_thresh)
        joint_mask = (mask_D & mask_K).astype(np.uint8)

        k = max(11, int(self.diag * 0.01))
        if k % 2 == 0: k += 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        joint_mask = cv2.morphologyEx(joint_mask, cv2.MORPH_CLOSE, kern)
        joint_mask = cv2.morphologyEx(joint_mask, cv2.MORPH_OPEN, kern)
        self._joint_mask = joint_mask

        road_pixels = np.sum(joint_mask > 0)
        print(f"[MANIPRIYA3] Stage 7: Joint mask {road_pixels} road pixels "
              f"({100*road_pixels/(self.W*self.H):.1f}%)")

        if road_pixels < self.min_lane_area:
            return {'lanes': [], 'error': 'Insufficient road area',
                    'global_confidence': 0.0}

        # ---- Stage 8: Von Mises Mixture split ----
        angle_map = np.arctan2(avg_dy, avg_dx)
        road_ys, road_xs = np.where(joint_mask > 0)
        road_angles = angle_map[road_ys, road_xs]
        road_weights = dm_guided[road_ys, road_xs] * kappa[road_ys, road_xs]
        road_weights = np.maximum(road_weights, 1e-10)

        vmm = VonMisesMixture(K_min=1, K_max=4)
        try:
            params, labels = vmm.fit(road_angles, road_weights)
            K_star = params['K']
            print(f"[MANIPRIYA3] Stage 8: Von Mises K*={K_star} via BIC")
            for ki in range(K_star):
                mu_deg = np.degrees(params['means'][ki]) % 360
                print(f"    Component {ki}: μ={mu_deg:.0f}°, "
                      f"κ={params['kappas'][ki]:.1f}, "
                      f"π={params['mixing_weights'][ki]:.3f}")
        except Exception as e:
            print(f"[MANIPRIYA3] ⚠ VMM failed ({e}), falling back to histogram")
            params, labels = self._fallback_histogram_split(
                road_angles, road_weights)
            K_star = params['K']

        # Build directional group masks
        directional_masks = []
        for ki in range(K_star):
            if params['mixing_weights'][ki] < self.min_group_fraction:
                print(f"    Discarding component {ki}: "
                      f"π={params['mixing_weights'][ki]:.3f} < {self.min_group_fraction}")
                continue
            gmask = np.zeros((self.H, self.W), dtype=bool)
            pixel_indices = np.where(labels == ki)[0]
            gmask[road_ys[pixel_indices], road_xs[pixel_indices]] = True
            directional_masks.append(gmask)

        if len(directional_masks) == 0:
            directional_masks = [joint_mask.astype(bool)]

        print(f"[MANIPRIYA3] {len(directional_masks)} directional group(s)")

        # ---- Stage 9: CC per group + size filter ----
        final_regions = []
        for dmask in directional_masks:
            dmask_u8 = dmask.astype(np.uint8)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_CLOSE, kern)
            dmask_u8 = cv2.morphologyEx(dmask_u8, cv2.MORPH_OPEN, kern)
            labeled, n_cc = ndimage_label(dmask_u8)
            for cid in range(1, n_cc + 1):
                comp = (labeled == cid)
                if comp.sum() < self.min_lane_area:
                    continue
                # Stage 10: VDR corridor splitting
                sub = self._try_split_corridor_vdr(comp, dm_guided)
                final_regions.extend(sub)

        # Fallback
        if len(final_regions) == 0:
            labeled_all, n_all = ndimage_label(joint_mask)
            for cid in range(1, n_all + 1):
                comp = (labeled_all == cid)
                if comp.sum() >= self.min_lane_area:
                    final_regions.append(comp)

        print(f"[MANIPRIYA3] Stage 9+10: {len(final_regions)} lane(s)")

        # ---- Stage 11: Direction estimation per lane ----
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
            weight = dm_guided * mask_f
            total_dx = np.sum(avg_dx * weight)
            total_dy = np.sum(avg_dy * weight)
            mag = np.hypot(total_dx, total_dy)

            if mag > 0.01:
                angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 360
            else:
                angle = self._pca_orientation(rmask)

            # Lane confidence Ω_k = mean κ inside lane
            omega_k = float(kappa[rmask].mean())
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
        mask_bool = joint_mask.astype(bool)
        d_sum = np.sum(dm_guided[mask_bool])
        if d_sum > 0:
            omega_global = float(np.sum(kappa[mask_bool] * dm_guided[mask_bool]) / d_sum)
        else:
            omega_global = 0.0
        insufficient = omega_global < self.global_confidence_threshold

        print(f"[MANIPRIYA3] Stage 12: Ω_global = {omega_global:.3f}"
              f"{' ⚠ INSUFFICIENT' if insufficient else ' ✓'}")
        print(f"[MANIPRIYA3] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}°, Ω={l['coherence']})")

        return {
            'method': 'MANIPRIYA3_RD-Pro_Final',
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
    # STAGE 8 FALLBACK: Histogram peak split
    # =================================================================
    def _fallback_histogram_split(self, angles, weights):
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

        labels = np.zeros(len(angles), dtype=int)
        for idx in range(len(angles)):
            best_k, best_d = 0, float('inf')
            for ki, mu in enumerate(params['means']):
                d = abs(angles[idx] - mu)
                if d > np.pi: d = 2*np.pi - d
                if d < best_d: best_d = d; best_k = ki
            labels[idx] = best_k
        return params, labels

    # =================================================================
    # STAGE 10: VDR-BASED CORRIDOR SPLITTING
    # =================================================================
    def _try_split_corridor_vdr(self, corridor_mask, density_smooth):
        """
        VDR = 1 − v_min / ½(p₁+p₂)
        Split if VDR ≥ 0.35.
        min_peak_dist = 0.03d (scale-normalized).
        """
        ys, xs = np.where(corridor_mask)
        if len(xs) == 0: return [corridor_mask]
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
        if avg_prof.max() == 0: return [corridor_mask]
        avg_prof = avg_prof / avg_prof.max()
        avg_prof = uniform_filter1d(avg_prof, size=max(3, len(avg_prof)//20))

        min_d = max(5, int(0.03 * self.diag), len(avg_prof) // 8)
        peaks, _ = find_peaks(avg_prof, prominence=0.1, distance=min_d,
                              height=0.15)
        if len(peaks) <= 1: return [corridor_mask]

        # VDR-based valley detection
        valleys = []
        for i in range(len(peaks) - 1):
            seg = avg_prof[peaks[i]:peaks[i+1]+1]
            v_min_idx = peaks[i] + np.argmin(seg)
            v_min = seg.min()
            p_avg = (avg_prof[peaks[i]] + avg_prof[peaks[i+1]]) / 2
            vdr = 1.0 - v_min / p_avg if p_avg > 0 else 0.0
            if vdr >= self.vdr_threshold:
                valleys.append(v_min_idx)

        if len(valleys) == 0: return [corridor_mask]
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
    # STAGE 13: WRONG-WAY DETECTION
    # =================================================================
    @staticmethod
    def detect_wrong_way(vehicle_angle, lane_direction_angle):
        diff = abs(vehicle_angle - lane_direction_angle)
        if diff > 180: diff = 360 - diff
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
        if 315 <= angle or angle < 45:   return "RIGHT"
        elif 45 <= angle < 135:          return "DOWN"
        elif 135 <= angle < 225:         return "LEFT"
        else:                            return "UP"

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
        cv2.putText(coh_vis, "MANIPRIYA3 - COHERENCE MAP kappa(x,y)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'coherence_map.png'), coh_vis)

        # 3) Joint mask
        jm_vis = frame.copy()
        jm_overlay = np.zeros_like(jm_vis)
        product = self._density_smooth * self._coherence_map
        if product.max() > 0:
            pn = (product / product.max() * 255).astype(np.uint8)
            jm_overlay[:, :, 1] = pn
            jm_overlay[:, :, 2] = pn
        jm_vis = cv2.addWeighted(jm_vis, 0.5, jm_overlay, 0.5, 0)
        cv2.putText(jm_vis, "MANIPRIYA3 - JOINT MASK D*kappa", (10, 40),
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
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis, f"Lane {l['lane_id']}", (cx-50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        cv2.putText(vis, "MANIPRIYA3 - LANE REGIONS (RD-Pro Final)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis)

        # 5) Direction overlay
        vis = frame.copy()
        for l in lanes:
            cx, cy = int(l['centroid'][0]), int(l['centroid'][1])
            dx, dy = l['direction_vector']
            ex, ey = int(cx + dx*arrow_len), int(cy + dy*arrow_len)
            c = COLORS[l['lane_id'] % len(COLORS)]
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255,255,255), 8,
                            tipLength=0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), c, 5, tipLength=0.25)
            txt = f"Lane {l['lane_id']}: {l['cardinal_direction']} (Omega={l['coherence']})"
            cv2.putText(vis, txt, (cx-100, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(vis, txt, (cx-100, cy-30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        cv2.putText(vis, "MANIPRIYA3 - LANE DIRECTIONS", (10, 40),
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
        omega_txt = f"Global Conf: {results.get('global_confidence', 0):.3f}"
        if results.get('insufficient_data'):
            omega_txt += " [INSUFFICIENT]"
        cv2.putText(vis, "MANIPRIYA3 RD-Pro FINAL | " + omega_txt, (10, 40),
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
                if m < 0.01: continue
                s = int(step * 0.8)
                cv2.arrowedLine(vis, (x, y),
                                (int(x + ddx/m*s), int(y + ddy/m*s)),
                                (0, 255, 0), 1, tipLength=0.4)
        cv2.putText(vis, "MANIPRIYA3 - DIRECTION FIELD", (10, 40),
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
        cv2.putText(vis_angle, "MANIPRIYA3 - DIRECTION ANGLE MAP", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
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

        print(f"[MANIPRIYA3] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="MANIPRIYA3 (RD-Pro FINAL) — Select Video",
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
    output_dir = os.path.join(output_root, f"MANIPRIYA3_{video_name}")

    print()
    print("=" * 70)
    print("  MANIPRIYA3 — RD-Pro (FINAL RECOMMENDED VERSION)")
    print("  Coherence-Guided Direction-Probabilistic Lane Detection")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = MANIPRIYA3Detector(video_path)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print()
    print("=" * 70)
    print("  RESULTS — RD-Pro FINAL")
    print("=" * 70)
    print(f"  Detected {results['lane_count']} lane(s):")
    for l in results['lanes']:
        print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
              f"({l['direction_angle']}°, Ω={l['coherence']})")
    print(f"\n  Global confidence Ω = {results['global_confidence']:.3f}")
    if results.get('insufficient_data'):
        print("  ⚠  WARNING: Insufficient data — results may be unreliable")
    print(f"\n  VMM: K*={results['vmm_params']['K']}, "
          f"μ={results['vmm_params']['means_deg']}°")
    print(f"\n  Output: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
