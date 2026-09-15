"""
ANGELA — VMM-Guided Lane Separation for Divided Highways
================================================================================

Fixes the critical failure of MANIPRIYA/MAHA/RD on divided highways with
U-turns and median barriers: opposite-direction lanes merge into one because
the density map is spatially continuous across the median.

DIAGNOSIS OF THE PROBLEM:
    In MANIPRIYA, the pipeline is:
        density → guided-filter → joint mask → VMM split → CC → lanes

    Even though VMM correctly identifies 2 direction components, the CC
    (connected-component) step still merges them because:
        ① Gaussian smoothing bleeds density across the median
        ② The density map has NO gap at the physical barrier
        ③ Near curves/U-turns, directions gradually transition,
           so there's no hard edge for VMM or local methods to cut

    Result: 1 giant lane instead of 2 separate lanes with
            an averaged (wrong) direction.

    WHY LOCAL METHODS FAIL (DGB / DACC v1):
        On a curved divided highway the direction field changes SMOOTHLY
        from → to ↗ to ↑ across the road.  The angular gradient between
        any two neighboring pixels never exceeds 60° — so DGB finds NO
        barrier.  Similarly DACC's BFS gate never triggers because each
        neighbor is always within 75° of the previous pixel.

        The opposite directions are only visible GLOBALLY — the far-left
        pixels go ← while the far-right go → but they are connected by
        a continuous chain of small angular steps.

ANGELA'S SOLUTION — VMM-Guided Connected Components (VMM-CC):
    ┌─────────────────────────────────────────────────────────────┐
    │  Stage 8b:  VMM-CC — Global Cluster-Aware Connectivity     │
    │                                                            │
    │  After VMM assigns each road pixel to cluster k ∈ {0..K-1} │
    │  using GLOBAL direction statistics:                        │
    │                                                            │
    │    ❶ Build cluster_label_map[y,x] = k for each road pixel  │
    │    ❷ For each cluster k, extract binary mask               │
    │    ❸ Run standard CC on each cluster mask SEPARATELY       │
    │    ❹ Two pixels can ONLY merge if same VMM cluster         │
    │                                                            │
    │  This defeats smooth transitions because VMM's EM uses     │
    │  the ENTIRE direction distribution — it sees that there    │
    │  are two peaks at ~0° and ~180° even though the field      │
    │  transitions smoothly in pixel space.                      │
    │                                                            │
    │  KEY INSIGHT:  Separation is driven by GLOBAL circular     │
    │  clustering (Von Mises BIC), not LOCAL gradient.           │
    └─────────────────────────────────────────────────────────────┘

    Additionally, when VMM finds K=1 (single direction), ANGELA falls
    back to VDR corridor splitting to handle parallel same-direction
    lanes, exactly like MANIPRIYA.

EVOLUTION:
    MAHA → RD → MANIPRIYA → **ANGELA**
                (VMM fails     (VMM-CC: cluster-
                 on U-turns)    guided separation)

PIPELINE (14 Stages):
    ══════════════════════════════════════════════════════
    Stage 1:   YOLOv8n detection
    Stage 2:   Frame matching (MAHA scoring)
    Stage 3:   Conf × speed-weighted accumulation + temporal decay
    Stage 4:   Preliminary coherence κ_raw
    Stage 5:   Guided-filter density smoothing
    Stage 6:   Final coherence map κ
    Stage 7:   Joint road mask (D ≥ τ_D AND κ ≥ τ_κ)
    Stage 8a:  Von Mises Mixture Model — GLOBAL cluster assignment
  ► Stage 8b:  VMM-CC — cluster-aware connected components  ← KEY
               CC runs WITHIN each VMM cluster separately.
               Pixels of different clusters NEVER merge.
    Stage 9:   Size filter
    Stage 10:  VDR corridor splitting
    Stage 11:  Direction estimation + lane coherence
    Stage 12:  Global confidence gate
    Stage 13:  Wrong-way detection
    ══════════════════════════════════════════════════════

OUTPUT: Desktop/COME GOOD/ANGELA_{video}/
    ═ heatmap.png, coherence_map.png, joint_mask.png
    ═ vmm_cluster_map.png (NEW — shows VMM cluster assignments)
    ═ lane_regions.png, direction_overlay.png
    ═ combined_output.png, direction_field.png, direction_angle_map.png
    ═ results.json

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
# FRAME MATCHER (from MAHA — unchanged)
# =============================================================================
class FrameMatcher:
    """
    score(i,j) = 0.6·IoU + 0.4·max(0, 1 − ‖c_i−c_j‖/(2·size))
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
                ds = max(0, 1.0 - np.hypot(ca[0]-cb[0], ca[1]-cb[1]) / (sz*2))
                score[i, j] = iou * 0.6 + ds * 0.4
        matches, used_p, used_c = [], set(), set()
        pairs = sorted(
            [(score[i, j], i, j) for i in range(n) for j in range(m)
             if score[i, j] > 0.05], reverse=True)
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
        inter = max(0, xb-xa) * max(0, yb-ya)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / union if union > 0 else 0


# =============================================================================
# VON MISES MIXTURE MODEL (from MANIPRIYA — unchanged)
# =============================================================================
class VonMisesMixture:
    """
    Von Mises Mixture Model for circular data.
    p(φ | μ, κ) = exp(κ·cos(φ−μ)) / (2π·I₀(κ))
    Fitted via EM, model selection via BIC.
    """
    def __init__(self, K_min=1, K_max=4, max_iter=50, tol=1e-4):
        self.K_min = K_min
        self.K_max = K_max
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, angles, weights=None):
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
        N = len(angles)
        if K > N:
            return None, -np.inf
        means = np.linspace(-np.pi, np.pi, K, endpoint=False)
        means += np.random.uniform(-0.1, 0.1, K)
        kappas = np.ones(K) * 2.0
        pis = np.ones(K) / K
        prev_ll = -np.inf

        for iteration in range(self.max_iter):
            params = {'K': K, 'means': means.copy(), 'kappas': kappas.copy(),
                      'mixing_weights': pis.copy()}
            resp = self._responsibilities(angles, weights, params)
            for k in range(K):
                rk = resp[:, k] * weights
                rk_sum = rk.sum()
                if rk_sum < 1e-10:
                    continue
                S = np.sum(rk * np.sin(angles))
                C = np.sum(rk * np.cos(angles))
                means[k] = np.arctan2(S, C)
                R_bar = np.sqrt(S**2 + C**2) / rk_sum
                kappas[k] = self._inv_A(R_bar)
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
        K = params['K']
        N = len(angles)
        resp = np.zeros((N, K), dtype=np.float64)
        for k in range(K):
            resp[:, k] = params['mixing_weights'][k] * self._vm_pdf(
                angles, params['means'][k], params['kappas'][k])
        row_sums = resp.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-300)
        return resp / row_sums

    def _log_likelihood(self, angles, weights, params):
        K = params['K']
        p = np.zeros(len(angles), dtype=np.float64)
        for k in range(K):
            p += params['mixing_weights'][k] * self._vm_pdf(
                angles, params['means'][k], params['kappas'][k])
        p = np.maximum(p, 1e-300)
        return np.sum(weights * np.log(p))

    @staticmethod
    def _vm_pdf(angles, mu, kappa):
        kappa = max(kappa, 1e-6)
        return np.exp(kappa * np.cos(angles - mu)) / (2 * np.pi * bessel_i0(kappa))

    @staticmethod
    def _inv_A(R_bar):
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
        S = np.sum(np.sin(angles))
        C = np.sum(np.cos(angles))
        mu = np.arctan2(S, C)
        R_bar = np.sqrt(S**2 + C**2) / max(len(angles), 1)
        kappa = 2.0 * R_bar + R_bar**3
        return {'K': 1, 'means': np.array([mu]),
                'kappas': np.array([kappa]),
                'mixing_weights': np.array([1.0])}


# =============================================================================
# GUIDED FILTER (from MANIPRIYA — unchanged)
# =============================================================================
def guided_filter(I, p, r, eps):
    """He et al. 2013.  I=guide(κ), p=input(D), r=radius, eps=regularization."""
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
    return mean_a * I + mean_b


# =============================================================================
# ★ VMM-GUIDED CONNECTED COMPONENTS (VMM-CC) — Stage 8b
# =============================================================================
def vmm_guided_cc(joint_mask, cluster_label_map, K, min_area=100,
                  morph_kernel=None):
    """
    VMM-Guided Connected Components (VMM-CC).

    KEY INSIGHT: The two opposite-direction lanes touch spatially
    (rightmost of left lane ↔ leftmost of right lane).  Standard CC
    would merge them into one blob.  But VMM globally assigns them to
    different direction clusters.

    CRITICAL DESIGN:
        ❶  VMM has assigned each road pixel to cluster k ∈ {0..K-1}
        ❷  For each cluster k:
              • Extract mask_k = (cluster_label_map == k) & joint_mask
              • Apply MORPH_CLOSE + MORPH_OPEN **within this mask only**
                → fills internal gaps within the lane
                → CANNOT bridge to pixels of a different cluster
              • Run standard 8-connected CC on the cleaned mask_k
        ❸  Collect all CCs from all clusters
        ❹  Two pixels from different VMM clusters can NEVER merge,
           regardless of spatial adjacency

    WHY THIS WORKS:
        The user's bug: "the rightmost of the left lane and the leftmost
        of the right lane are getting merged because too close and due to
        the curve it thinks they are the same lane."

        VMM sees the GLOBAL direction distribution and assigns the →
        pixels to cluster 0 and the ← pixels to cluster 1.  Even though
        they touch spatially, this function runs CC within each cluster
        separately, so they NEVER merge.

    Args:
        joint_mask:        binary road mask (uint8, 0/1)
        cluster_label_map: VMM cluster ID per pixel (int, 0..K-1, -1=none)
        K:                 number of VMM clusters
        min_area:          minimum component size in pixels
        morph_kernel:      structuring element for per-cluster morphology
                           (CLOSE+OPEN applied within each cluster)

    Returns:
        regions:   list of boolean masks, one per valid component
        n_regions: number of components found
    """
    regions = []
    cluster_ids = []  # track which VMM cluster each region belongs to
    for k in range(K):
        # Binary mask for this cluster only — no other cluster's pixels
        cluster_mask = ((cluster_label_map == k) & (joint_mask > 0)).astype(np.uint8)
        if cluster_mask.sum() < min_area:
            continue

        # ★ Per-cluster morphology: fills gaps within this lane
        # Use AGGRESSIVE closing to bridge gaps from poles, vehicles, etc.
        # This CANNOT bridge to another cluster's pixels because we only
        # operate on this cluster's mask.
        if morph_kernel is not None:
            # Use a larger kernel for closing to aggressively bridge gaps
            k_h, k_w = morph_kernel.shape[:2]
            big_k = max(k_h * 2 + 1, 21)  # at least 2x the original
            if big_k % 2 == 0: big_k += 1
            kern_aggressive = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (big_k, big_k))
            cluster_mask = cv2.morphologyEx(cluster_mask, cv2.MORPH_CLOSE,
                                            kern_aggressive)
            # Lighter open to remove small noise but not break the lane
            cluster_mask = cv2.morphologyEx(cluster_mask, cv2.MORPH_OPEN,
                                            morph_kernel)

        # CC within this cluster — keep each spatially-disconnected
        # component as its OWN region.  Two CCs of the same VMM cluster
        # that are separated by a *different* cluster in between are
        # clearly different lanes, not gaps from poles/occlusion.
        labeled, n_cc = ndimage_label(cluster_mask)

        n_added = 0
        for cid in range(1, n_cc + 1):
            comp = (labeled == cid)
            if comp.sum() >= min_area:
                regions.append(comp)
                cluster_ids.append(k)
                n_added += 1

        print(f"[ANGELA]   VMM-CC cluster {k}: {cluster_mask.sum()} px, "
              f"{n_cc} CC(s), {n_added} valid region(s)")

    return regions, len(regions), cluster_ids


# =============================================================================
# ★ PERPENDICULAR DIRECTION GRADIENT — detect lane boundaries across road width
# =============================================================================
def perpendicular_direction_split(region_mask, angle_map, min_area=100,
                                  n_slices=30, abruptness_thresh_deg=35.0,
                                  decay_sigma=2.5):
    """
    Detect lane boundaries by scanning across the road WIDTH (perpendicular
    to dominant flow) and finding where direction changes ABRUPTLY.

    KEY INSIGHT:
        "If along the width the direction vector changes smoothly, that's
         the same lane — even if total change is large (→ → ↗ → ↑).
         But if it ABRUPTLY changes (↑ suddenly → →), THAT is a boundary."

        "Not the closest one immediately — the pattern/trend with nearby
         ones weighted more."

    ALGORITHM:
        For each potential split point between bins:
          • LEFT side: weighted circular mean of bins to the left,
            exponential decay (nearby bins = MUCH higher weight).
          • RIGHT side: same for bins to the right.
          • "Abruptness" = angular diff between left-mean and right-mean.
        The split point with maximum abruptness = lane boundary.

    Args:
        region_mask:   boolean mask (H, W) for this region
        angle_map:     direction angle per pixel (radians, H, W)
        min_area:      minimum area for a valid sub-region
        n_slices:      number of bins along perpendicular axis
        abruptness_thresh_deg:  min abruptness to declare boundary
        decay_sigma:   exponential decay width in bins (smaller = more local)

    Returns:
        sub_regions:  list of boolean masks (1 if no split, ≥2 if split)
    """
    ys, xs = np.where(region_mask)
    if len(ys) < 2 * min_area:
        return [region_mask]

    angles = angle_map[ys, xs]

    # Dominant flow direction (circular mean)
    mu = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))

    # Perpendicular axis (across road width)
    perp_angle = mu + np.pi / 2

    # Project pixel positions onto the perpendicular axis
    perp_proj = xs.astype(np.float64) * np.cos(perp_angle) + \
                ys.astype(np.float64) * np.sin(perp_angle)

    p_min, p_max = perp_proj.min(), perp_proj.max()
    if (p_max - p_min) < 5:
        return [region_mask]

    # Bin the pixels along the perpendicular axis
    n_bins = min(n_slices, max(6, int((p_max - p_min) / 8)))
    bin_edges = np.linspace(p_min, p_max, n_bins + 1)
    bin_indices = np.digitize(perp_proj, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    # Compute mean direction VECTOR per bin (circular mean via cos/sin)
    bin_cos = np.full(n_bins, np.nan)
    bin_sin = np.full(n_bins, np.nan)
    bin_counts = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        mask_b = bin_indices == b
        if mask_b.sum() < 5:
            continue
        a_b = angles[mask_b]
        bin_cos[b] = np.mean(np.cos(a_b))
        bin_sin[b] = np.mean(np.sin(a_b))
        bin_counts[b] = mask_b.sum()

    # Fill gaps via nearest valid neighbour
    valid_bins = ~np.isnan(bin_cos)
    if valid_bins.sum() < 2:
        return [region_mask]

    valid_idx = np.where(valid_bins)[0]
    for b in range(n_bins):
        if np.isnan(bin_cos[b]):
            nearest = valid_idx[np.argmin(np.abs(valid_idx - b))]
            bin_cos[b] = bin_cos[nearest]
            bin_sin[b] = bin_sin[nearest]

    # --- Scan for abrupt direction change ---
    # At each potential split point, compute weighted mean direction
    # on LEFT vs RIGHT side (exponential decay from split point)
    best_abruptness = 0.0
    best_split = -1

    for sp in range(1, n_bins):
        # LEFT: bins 0..sp-1, exponential decay from split
        left_bins = np.arange(sp)
        left_dists = (sp - 1) - left_bins
        left_w = np.exp(-left_dists / decay_sigma)
        left_w *= np.maximum(bin_counts[left_bins], 1)

        # RIGHT: bins sp..n_bins-1
        right_bins = np.arange(sp, n_bins)
        right_dists = right_bins - sp
        right_w = np.exp(-right_dists / decay_sigma)
        right_w *= np.maximum(bin_counts[right_bins], 1)

        if left_w.sum() < 1e-10 or right_w.sum() < 1e-10:
            continue

        # Weighted circular means
        lw = left_w / left_w.sum()
        l_cos = np.sum(lw * bin_cos[left_bins])
        l_sin = np.sum(lw * bin_sin[left_bins])

        rw = right_w / right_w.sum()
        r_cos = np.sum(rw * bin_cos[right_bins])
        r_sin = np.sum(rw * bin_sin[right_bins])

        # Angular difference
        l_angle = np.arctan2(l_sin, l_cos)
        r_angle = np.arctan2(r_sin, r_cos)
        diff = abs(l_angle - r_angle)
        if diff > np.pi:
            diff = 2 * np.pi - diff

        if diff > best_abruptness:
            best_abruptness = diff
            best_split = sp

    best_deg = np.degrees(best_abruptness)

    if best_deg < abruptness_thresh_deg or best_split < 0:
        return [region_mask]

    # Split at the boundary with maximum abruptness
    split_val = bin_edges[best_split]

    print(f"[ANGELA]   ⊥-gradient split: abruptness={best_deg:.0f}° "
          f"at bin {best_split}/{n_bins} → SPLITTING")

    H, W = region_mask.shape
    left_mask = np.zeros((H, W), dtype=bool)
    right_mask = np.zeros((H, W), dtype=bool)

    left_sel = perp_proj <= split_val
    right_sel = perp_proj > split_val

    left_mask[ys[left_sel], xs[left_sel]] = True
    right_mask[ys[right_sel], xs[right_sel]] = True

    results = []
    for m in [left_mask, right_mask]:
        if m.sum() >= min_area:
            # Recursively check each half for more splits (multi-lane)
            sub = perpendicular_direction_split(
                m, angle_map, min_area=min_area,
                n_slices=n_slices,
                abruptness_thresh_deg=abruptness_thresh_deg,
                decay_sigma=decay_sigma)
            results.extend(sub)

    if len(results) == 0:
        return [region_mask]

    return results


# =============================================================================
# ★ CIRCULAR HISTOGRAM GAP DETECTION — Primary K=1 fix
# =============================================================================
def circular_gap_split(angles, weights=None, min_gap_deg=30.0, n_bins=72):
    """
    Detect if the angle distribution has a clear GAP — a wide range of
    angles with almost no pixels.  If found, HARD-assign every pixel to
    one of 2 groups.  No pixel gets an intermediate/average label.

    HOW IT WORKS (simple terms):
        1. Build a histogram of all road pixel angles (like a pie chart
           around 360°).
        2. Look for a big empty slice — angles nobody is driving at.
        3. If found, everything on the LEFT side of the gap = Group 0,
           everything on the RIGHT side = Group 1.
        4. Every single pixel is assigned.  No "in-between" group.

    WHY THIS IS BETTER THAN VMM BIC:
        VMM asks: "Does a 2-component model fit STATISTICALLY better?"
        On curved roads with smooth transitions, BIC says "no".

        Gap detection asks: "Is there an EMPTY zone between two peaks?"
        This is a much more direct question and harder to fool.

    Args:
        angles:      array of angles in radians (one per road pixel)
        weights:     optional density weight per pixel
        min_gap_deg: minimum gap width to declare two groups (degrees)
        n_bins:      histogram resolution (72 bins = 5° each)

    Returns:
        labels:       array of 0/1 per pixel, or None if no gap found
        gap_center:   center angle of the gap (radians), or None
        group_means:  (μ₀, μ₁) in radians, or None
    """
    if len(angles) < 20:
        return None, None, None

    if weights is None:
        weights = np.ones(len(angles))

    # Build circular histogram
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]

    # Weighted histogram
    hist = np.zeros(n_bins)
    bin_idx = np.digitize(angles, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    for i in range(len(angles)):
        hist[bin_idx[i]] += weights[i]

    # Normalize so peak = 1.0
    hist_max = hist.max()
    if hist_max <= 0:
        return None, None, None
    hist_norm = hist / hist_max

    # Find consecutive runs of "empty" bins (< 10% of peak)
    empty_thresh = 0.10
    is_empty = hist_norm < empty_thresh

    # Scan circularly for the widest consecutive gap
    # Duplicate array for wrap-around
    doubled = np.concatenate([is_empty, is_empty])
    best_gap_start = -1
    best_gap_len = 0
    current_start = -1
    current_len = 0

    for i in range(len(doubled)):
        if doubled[i]:
            if current_len == 0:
                current_start = i
            current_len += 1
        else:
            if current_len > best_gap_len:
                best_gap_len = current_len
                best_gap_start = current_start
            current_len = 0
    if current_len > best_gap_len:
        best_gap_len = current_len
        best_gap_start = current_start

    # Cap at n_bins (circular — can't have gap bigger than full circle)
    if best_gap_len > n_bins:
        best_gap_len = n_bins

    gap_width_deg = best_gap_len * np.degrees(bin_width)

    if gap_width_deg < min_gap_deg:
        return None, None, None

    # Gap center in angle space
    gap_start_bin = best_gap_start % n_bins
    gap_center_angle = bin_centers[gap_start_bin] + best_gap_len * bin_width / 2
    # Wrap to [-π, π]
    gap_center_angle = (gap_center_angle + np.pi) % (2 * np.pi) - np.pi

    # Hard-assign: measure signed angular distance from gap center
    # Positive side → group 1, negative side → group 0
    diff = angles - gap_center_angle
    diff = (diff + np.pi) % (2 * np.pi) - np.pi  # wrap to [-π, π]
    labels = (diff > 0).astype(int)

    # Validate both groups have enough pixels and different directions
    n0 = np.sum(labels == 0)
    n1 = np.sum(labels == 1)
    if n0 < 5 or n1 < 5:
        return None, None, None

    a0, a1 = angles[labels == 0], angles[labels == 1]
    mu0 = np.arctan2(np.mean(np.sin(a0)), np.mean(np.cos(a0)))
    mu1 = np.arctan2(np.mean(np.sin(a1)), np.mean(np.cos(a1)))

    ang_diff = abs(mu0 - mu1)
    if ang_diff > np.pi:
        ang_diff = 2 * np.pi - ang_diff
    if ang_diff < np.radians(25):
        return None, None, None

    print(f"[ANGELA] ★ Gap detection: gap={gap_width_deg:.0f}° "
          f"(need ≥{min_gap_deg:.0f}°)")
    print(f"         Group 0: {n0} px, μ={np.degrees(mu0) % 360:.0f}°")
    print(f"         Group 1: {n1} px, μ={np.degrees(mu1) % 360:.0f}°")
    print(f"         Δθ={np.degrees(ang_diff):.0f}° → SPLITTING")

    return labels, gap_center_angle, (mu0, mu1)


# =============================================================================
# ★ SPATIAL-DIRECTION HYBRID SPLIT — Fallback when VMM gives K=1
# =============================================================================
def spatial_direction_split(joint_mask, angle_map, density_map, min_area=100):
    """
    When VMM selects K=1 (single cluster) but the road clearly has two
    opposite-direction lanes, this function splits them using BOTH spatial
    position and direction angle.

    WHY VMM FAILS ON CURVES:
        On a curved divided highway, direction transitions smoothly from
        → to ↗ to ↑.  The Von Mises distribution for K=1 has a wide κ
        that "covers" all these angles, and BIC says K=1 is good enough.

    SOLUTION:
        1. For each road pixel, compute feature = (x_norm, y_norm, cos(θ), sin(θ))
           — spatial position AND direction in a joint space
        2. Compute the principal axis of this 4D cloud via PCA
        3. Project onto principal axis and split at median
        4. This works because the two lanes differ in BOTH position AND
           direction — even if neither alone is enough to separate them,
           the combination is.

    Returns:
        cluster_labels: array of 0/1 for each road pixel
        K: 2 if split succeeded, 1 if not enough data
    """
    road_ys, road_xs = np.where(joint_mask > 0)
    if len(road_ys) < 2 * min_area:
        return np.zeros(len(road_ys), dtype=int), 1

    H, W = joint_mask.shape
    diag = np.sqrt(H**2 + W**2)

    # Normalize spatial coords to [0, 1]
    x_norm = road_xs.astype(np.float64) / max(W, 1)
    y_norm = road_ys.astype(np.float64) / max(H, 1)

    # Direction components (unit circle)
    angles = angle_map[road_ys, road_xs]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Weight spatial features more on divided highways (lanes are spatially
    # separated), but include direction to disambiguate overlapping areas
    # Spatial weight vs direction weight
    spatial_w = 1.5
    dir_w = 1.0

    features = np.column_stack([
        x_norm * spatial_w,
        y_norm * spatial_w,
        cos_a * dir_w,
        sin_a * dir_w,
    ])

    # PCA: find principal axis of the 4D cloud
    feat_centered = features - features.mean(axis=0)
    try:
        cov = np.cov(feat_centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        pc1 = eigvecs[:, np.argmax(eigvals)]  # principal component
    except Exception:
        return np.zeros(len(road_ys), dtype=int), 1

    # Project onto principal axis
    projections = feat_centered @ pc1

    # Split at median — gives roughly equal-sized groups
    median_val = np.median(projections)
    labels = (projections > median_val).astype(int)

    # Validate: both groups must have enough area AND different directions
    n0, n1 = np.sum(labels == 0), np.sum(labels == 1)
    if n0 < min_area or n1 < min_area:
        return np.zeros(len(road_ys), dtype=int), 1

    # Check that the two groups have meaningfully different mean directions
    a0 = angles[labels == 0]
    a1 = angles[labels == 1]
    mu0 = np.arctan2(np.mean(np.sin(a0)), np.mean(np.cos(a0)))
    mu1 = np.arctan2(np.mean(np.sin(a1)), np.mean(np.cos(a1)))
    angular_diff = abs(mu0 - mu1)
    if angular_diff > np.pi:
        angular_diff = 2 * np.pi - angular_diff

    # If groups differ by less than 30°, the split isn't meaningful
    if angular_diff < np.radians(30):
        print(f"[ANGELA]   Spatial-direction split: Δθ={np.degrees(angular_diff):.0f}° < 30° → NOT splitting")
        return np.zeros(len(road_ys), dtype=int), 1

    print(f"[ANGELA]   Spatial-direction split: group0={n0}px μ={np.degrees(mu0):.0f}°, "
          f"group1={n1}px μ={np.degrees(mu1):.0f}°, Δθ={np.degrees(angular_diff):.0f}°")
    return labels, 2


# =============================================================================
# ANGELA DETECTOR
# =============================================================================
class ANGELADetector:
    """
    ANGELA: VMM-Guided Lane Separation for Divided Highways.

    Inherits the full MANIPRIYA pipeline (13 stages) and replaces
    the CC step with VMM-Guided Connected Components (VMM-CC):

        Stage 8b:  VMM-CC — run CC within each VMM cluster separately
                   so pixels with different global direction assignments
                   can NEVER merge, even on curved roads.

    This solves the merged-lane problem on divided highways where
    local methods (DGB/DACC) fail because directions transition
    smoothly across the curve.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}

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

        print(f"[ANGELA] Video: {self.W}x{self.H}, {self.fps:.0f}fps, "
              f"{self.total_frames} frames, {self.duration:.1f}s")

        # Load YOLO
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

        print(f"[ANGELA] Loading YOLO: {model_path}")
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

        # ---- Parameters (same as MANIPRIYA) ----
        self.heatmap_sigma = max(8, int(self.diag * 0.015))
        self.dir_sigma = max(6, int(self.diag * 0.012))
        self.min_lane_area = int(self.W * self.H * 0.006)
        self.density_thresh = 0.06 if self.duration < 60 else 0.10
        self.coherence_thresh = 0.35
        self.speed_sigma = 5.0
        self.temporal_decay = 0.995
        self.vdr_threshold = 0.35
        self.min_group_fraction = 0.05
        self.global_confidence_threshold = 0.3
        self.guided_r = max(8, int(self.diag * 0.008))
        self.guided_eps = 0.01

        self.wrong_way_events = []

        print(f"[ANGELA] frame_skip={self.frame_skip}, "
              f"σ_heat={self.heatmap_sigma}, σ_dir={self.dir_sigma}, "
              f"guided_r={self.guided_r}, τ_D={self.density_thresh}, "
              f"τ_κ={self.coherence_thresh}")
        print(f"[ANGELA] ★ VMM-CC: cluster-guided separation (global, not local)")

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
    # STAGE 3b: CONF × SPEED-WEIGHTED DIRECTION
    # =================================================================
    def _paint_direction(self, matches):
        for prev, curr in matches:
            cx_p = (prev[0]+prev[2])/2; cy_p = (prev[1]+prev[3])/2
            cx_c = (curr[0]+curr[2])/2; cy_c = (curr[1]+curr[3])/2
            dx, dy = cx_c - cx_p, cy_c - cy_p
            speed = np.hypot(dx, dy)
            if speed < 1.0:
                continue
            conf_k = (prev[4] + curr[4]) / 2.0
            speed_w = np.tanh(speed / self.speed_sigma)
            w = conf_k * speed_w
            nx, ny = dx/speed, dy/speed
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
        print(f"[ANGELA] Processing...")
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
                print(f"[ANGELA] Frame {frame_idx}/{self.total_frames}, "
                      f"displacements: {self.displacement_count}")
        self.cap.release()
        print(f"[ANGELA] Finished. {self.displacement_count} displacements.")
        return self._extract_lanes()

    # =================================================================
    # LANE EXTRACTION (Stages 4–12, with 7.5 and 8.5 added)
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
        print(f"[ANGELA] Stage 4: κ_raw mean={kappa_raw[kappa_raw>0].mean():.3f}")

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

        # Smooth direction field
        safe_count = np.maximum(self.dir_count_map, 1.0)
        avg_dx = self.dir_x_map / safe_count
        avg_dy = self.dir_y_map / safe_count
        avg_dx = gaussian_filter(avg_dx, sigma=self.dir_sigma)
        avg_dy = gaussian_filter(avg_dy, sigma=self.dir_sigma)
        self._avg_dx = avg_dx
        self._avg_dy = avg_dy

        print(f"[ANGELA] Stage 5: Guided filter r={self.guided_r}")

        # ---- Stage 6: Final coherence map ----
        Z_r_smooth = gaussian_filter(self.dir_Z_real, sigma=self.dir_sigma)
        Z_i_smooth = gaussian_filter(self.dir_Z_imag, sigma=self.dir_sigma)
        N_smooth = gaussian_filter(self.dir_N, sigma=self.dir_sigma)
        N_smooth_safe = np.maximum(N_smooth, 1e-10)
        kappa = np.hypot(Z_r_smooth, Z_i_smooth) / N_smooth_safe
        kappa = np.clip(kappa, 0, 1)
        self._coherence_map = kappa
        print(f"[ANGELA] Stage 6: κ_final mean={kappa[kappa>0].mean():.3f}")

        # ---- Stage 7: Joint road mask ----
        # ★ ANGELA KEY CHANGE: NO morphological CLOSE here!
        # In MANIPRIYA, a large MORPH_CLOSE bridges the gap between two
        # spatially adjacent lanes (rightmost of left lane + leftmost of
        # right lane) BEFORE VMM runs — so VMM sees them as connected.
        # ANGELA: only small OPEN to remove noise, NO CLOSE.
        # Per-cluster morphology happens AFTER VMM-CC (Stage 8b).
        mask_D = (dm_guided >= self.density_thresh)
        mask_K = (kappa >= self.coherence_thresh)
        joint_mask = (mask_D & mask_K).astype(np.uint8)

        # Small kernel: noise removal only (no bridging)
        k_small = max(5, int(self.diag * 0.004))
        if k_small % 2 == 0: k_small += 1
        kern_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
        joint_mask = cv2.morphologyEx(joint_mask, cv2.MORPH_OPEN, kern_small)
        self._joint_mask = joint_mask

        # Larger kernel saved for per-cluster morphology in Stage 8b
        k_big = max(11, int(self.diag * 0.01))
        if k_big % 2 == 0: k_big += 1
        kern_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_big, k_big))

        road_pixels = np.sum(joint_mask > 0)
        print(f"[ANGELA] Stage 7: Joint mask {road_pixels} pixels "
              f"({100*road_pixels/(self.W*self.H):.1f}%)")

        if road_pixels < self.min_lane_area:
            return {'lanes': [], 'error': 'Insufficient road area',
                    'global_confidence': 0.0}

        # ════════════════════════════════════════════════════════════
        # ★ STAGE 8a: VON MISES MIXTURE — GLOBAL CLUSTER ASSIGNMENT
        # ════════════════════════════════════════════════════════════
        angle_map = np.arctan2(avg_dy, avg_dx)
        magnitude_map = np.hypot(avg_dx, avg_dy)
        self._angle_map = angle_map
        self._density_smooth = dm_guided  # guided density (no local cut needed)

        road_ys, road_xs = np.where(joint_mask > 0)

        if len(road_ys) < self.min_lane_area:
            return {'lanes': [], 'error': 'Insufficient road area',
                    'global_confidence': 0.0}

        road_angles = angle_map[road_ys, road_xs]
        road_weights = dm_guided[road_ys, road_xs] * kappa[road_ys, road_xs]
        road_weights = np.maximum(road_weights, 1e-10)

        vmm = VonMisesMixture(K_min=1, K_max=4)
        try:
            params, labels = vmm.fit(road_angles, road_weights)
            K_star = params['K']
            print(f"[ANGELA] Stage 8a: Von Mises K*={K_star} via BIC")
            for ki in range(K_star):
                mu_deg = np.degrees(params['means'][ki]) % 360
                print(f"    Component {ki}: μ={mu_deg:.0f}°, "
                      f"κ={params['kappas'][ki]:.1f}, "
                      f"π={params['mixing_weights'][ki]:.3f}")
        except Exception as e:
            print(f"[ANGELA] ⚠ VMM failed ({e}), falling back to histogram")
            params, labels = self._fallback_histogram_split(
                road_angles, road_weights)
            K_star = params['K']

        # ════════════════════════════════════════════════════════════
        # ★ ANGELA SAFETY NET: Fix K=1 using GAP DETECTION (primary)
        # ════════════════════════════════════════════════════════════
        # On curved divided highways, VMM often picks K=1 because the
        # direction transitions smoothly (→ to ↗ to ↑).  But the road
        # genuinely has 2 opposite-direction lanes.
        #
        # NEW PRIMARY METHOD: Circular Histogram Gap Detection
        #   Look at the histogram of ALL road angles.  If there's a
        #   big EMPTY zone (angles no vehicle drives at), that proves
        #   there are 2 groups.  Hard-assign every pixel to one group
        #   or the other — NO intermediate pixels, NO random fragments.
        #
        # FALLBACK 1: Force VMM with K_min=2
        # FALLBACK 2: Spatial-direction hybrid split (PCA)
        # ════════════════════════════════════════════════════════════
        if K_star == 1:
            print(f"[ANGELA] ★ K=1 detected — running gap detection...")

            # PRIMARY: Circular histogram gap detection
            gap_labels, gap_center, gap_means = circular_gap_split(
                road_angles, road_weights, min_gap_deg=30.0)

            if gap_labels is not None:
                # Gap found! Hard-assign all pixels to 2 groups
                labels = gap_labels
                K_star = 2
                # Build synthetic VMM params from the 2 groups
                means_list = []
                kappas_list = []
                pis_list = []
                for ki in range(2):
                    ang_k = road_angles[gap_labels == ki]
                    w_k = road_weights[gap_labels == ki]
                    mu_k = np.arctan2(
                        np.sum(w_k * np.sin(ang_k)),
                        np.sum(w_k * np.cos(ang_k)))
                    R_k = np.hypot(
                        np.mean(np.cos(ang_k)),
                        np.mean(np.sin(ang_k)))
                    kappa_k = 2.0 * R_k + R_k**3
                    means_list.append(mu_k)
                    kappas_list.append(kappa_k)
                    pis_list.append(np.sum(gap_labels == ki) / len(gap_labels))
                params = {
                    'K': 2,
                    'means': np.array(means_list),
                    'kappas': np.array(kappas_list),
                    'mixing_weights': np.array(pis_list),
                }
                print(f"[ANGELA] ★ Gap detection → K=2 (hard assignment, "
                      f"no intermediate pixels)")
            else:
                print(f"[ANGELA] ★ No clear gap found, trying fallbacks...")

                # FALLBACK 1: Check circular std → force VMM K_min=2
                circ_cos = np.mean(np.cos(road_angles))
                circ_sin = np.mean(np.sin(road_angles))
                R_bar_all = np.hypot(circ_cos, circ_sin)
                circ_std_all = np.degrees(np.sqrt(
                    -2.0 * np.log(max(R_bar_all, 1e-10))))
                print(f"[ANGELA] ★ σ_circ={circ_std_all:.1f}°")

                if circ_std_all > 35.0:
                    vmm_forced = VonMisesMixture(K_min=2, K_max=4)
                    try:
                        params_f, labels_f = vmm_forced.fit(
                            road_angles, road_weights)
                        K_forced = params_f['K']
                        if K_forced >= 2:
                            mu0 = params_f['means'][0]
                            mu1 = params_f['means'][1]
                            ang_diff = abs(mu0 - mu1)
                            if ang_diff > np.pi:
                                ang_diff = 2 * np.pi - ang_diff
                            if ang_diff > np.radians(30):
                                print(f"[ANGELA] ★ Forced K={K_forced} "
                                      f"Δθ={np.degrees(ang_diff):.0f}°")
                                params = params_f
                                labels = labels_f
                                K_star = K_forced
                    except Exception as e:
                        print(f"[ANGELA] ★ Forced VMM failed: {e}")

                # FALLBACK 2: Spatial-direction hybrid split
                if K_star == 1 and circ_std_all > 30.0:
                    print(f"[ANGELA] ★ Fallback 2: spatial-direction "
                          f"hybrid split...")
                    sd_labels, sd_K = spatial_direction_split(
                        joint_mask, angle_map, dm_guided,
                        min_area=self.min_lane_area)
                    if sd_K >= 2:
                        print(f"[ANGELA] ★ Spatial-direction split → "
                              f"K={sd_K}")
                        labels = sd_labels
                        K_star = sd_K
                        means_list = []
                        kappas_list = []
                        pis_list = []
                        for ki in range(sd_K):
                            ang_k = road_angles[sd_labels == ki]
                            mu_k = np.arctan2(
                                np.mean(np.sin(ang_k)),
                                np.mean(np.cos(ang_k)))
                            R_k = np.hypot(
                                np.mean(np.cos(ang_k)),
                                np.mean(np.sin(ang_k)))
                            kappa_k = 2.0 * R_k + R_k**3
                            means_list.append(mu_k)
                            kappas_list.append(kappa_k)
                            pis_list.append(
                                np.sum(sd_labels == ki) / len(sd_labels))
                        params = {
                            'K': sd_K,
                            'means': np.array(means_list),
                            'kappas': np.array(kappas_list),
                            'mixing_weights': np.array(pis_list),
                        }
                    else:
                        print(f"[ANGELA] ★ Spatial-direction split "
                              f"could not find 2 groups")

        # Build cluster label map: each road pixel → VMM cluster ID
        cluster_label_map = np.full((self.H, self.W), -1, dtype=np.int32)
        cluster_label_map[road_ys, road_xs] = labels
        self._cluster_label_map = cluster_label_map

        # Log cluster pixel counts
        for ki in range(K_star):
            n_pix = int(np.sum(labels == ki))
            frac = n_pix / len(labels) * 100
            print(f"    Cluster {ki}: {n_pix} pixels ({frac:.1f}%)")

        # ════════════════════════════════════════════════════════════
        # ★ STAGE 8b: VMM-GUIDED CONNECTED COMPONENTS (VMM-CC)
        # ════════════════════════════════════════════════════════════
        # KEY INSIGHT: The two lanes touch spatially (rightmost of left
        # lane + leftmost of right lane). Standard CC or CLOSE will
        # merge them. VMM knows globally that they are different
        # directions. So we:
        #   ❶ Apply MORPH_CLOSE within each VMM cluster mask ONLY
        #      (closing fills gaps within a lane, but CANNOT bridge
        #       to pixels of a different VMM cluster)
        #   ❷ Run CC within each closed cluster mask
        #   ❸ Two pixels of different VMM clusters can NEVER merge

        raw_regions, n_raw, region_cluster_ids = vmm_guided_cc(
            joint_mask, cluster_label_map, K_star,
            min_area=self.min_lane_area,
            morph_kernel=kern_big)  # per-cluster morphology inside

        print(f"[ANGELA] ★ Stage 8b: VMM-CC found {n_raw} region(s) "
              f"across {K_star} cluster(s) (separate CCs kept as own lanes)")

        # Post-CC: ★ PERPENDICULAR DIRECTION GRADIENT SPLIT
        # For each region, scan across the road width (perpendicular to
        # dominant flow). If direction changes ABRUPTLY → lane boundary.
        # This catches cases where VMM puts two opposite-direction
        # fragments into the same cluster (on curves).
        perp_split_regions = []
        for idx, region_mask in enumerate(raw_regions):
            region_bool = region_mask.astype(bool) if not region_mask.dtype == bool else region_mask
            if region_bool.sum() < self.min_lane_area:
                continue
            sub = perpendicular_direction_split(
                region_bool, angle_map,
                min_area=self.min_lane_area,
                n_slices=30, abruptness_thresh_deg=35.0,
                decay_sigma=2.5)
            if len(sub) > 1:
                print(f"[ANGELA]   Region {idx}: ⊥-gradient split into "
                      f"{len(sub)} sub-regions")
            perp_split_regions.extend(sub)

        # Post-CC: VDR corridor splitting ONLY if a single cluster
        # contains parallel same-direction sub-lanes (rare).
        # We do NOT VDR-split across clusters — that's VMM's job.
        final_regions = []
        for idx, region_mask in enumerate(perp_split_regions):
            region_bool = region_mask.astype(bool) if not region_mask.dtype == bool else region_mask
            if region_bool.sum() < self.min_lane_area:
                continue
            # Only attempt VDR split if the region is very large
            # (covers >40% of total road area) AND has density valleys
            # — this handles genuine parallel same-direction lanes
            region_fraction = region_bool.sum() / max(road_pixels, 1)
            if region_fraction > 0.40:
                sub = self._try_split_corridor_vdr(region_bool, dm_guided)
                if len(sub) > 1:
                    print(f"[ANGELA]   Cluster region {idx}: VDR split into "
                          f"{len(sub)} sub-lanes (parallel same-direction)")
                final_regions.extend(sub)
            else:
                final_regions.append(region_bool)

        # Fallback: if VMM-CC yields nothing, try standard CC
        if len(final_regions) == 0:
            print("[ANGELA] ⚠ VMM-CC yielded 0 regions, falling back to standard CC")
            labeled_all, n_all = ndimage_label(joint_mask)
            for cid in range(1, n_all + 1):
                comp = (labeled_all == cid)
                if comp.sum() >= self.min_lane_area:
                    final_regions.append(comp)

        print(f"[ANGELA] Stage 9+10: {len(final_regions)} lane(s) total")

        # ---- Stage 11: Direction estimation ----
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

        print(f"[ANGELA] Stage 12: Ω_global = {omega_global:.3f}"
              f"{' ⚠ INSUFFICIENT' if insufficient else ' ✓'}")
        print(f"[ANGELA] Final: {len(lanes)} lane(s)")
        for l in lanes:
            print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
                  f"({l['direction_angle']}°, Ω={l['coherence']})")

        return {
            'method': 'ANGELA_VMM-CC',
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
            'vmm_cc_stats': {
                'raw_regions': n_raw,
                'final_lanes': len(final_regions),
                'K_star': int(K_star),
            },
            'video_info': {
                'width': self.W, 'height': self.H,
                'fps': self.fps, 'total_frames': self.total_frames,
                'duration_s': round(self.duration, 1)
            },
        }

    # =================================================================
    # STAGE 8 FALLBACK: Histogram split
    # =================================================================
    def _fallback_histogram_split(self, angles, weights):
        n_bins = 36
        bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        hist = np.zeros(n_bins, dtype=np.float64)
        for a, w in zip(angles, weights):
            idx = int((a + np.pi) / (2*np.pi) * n_bins)
            idx = min(idx, n_bins - 1)
            hist[idx] += w
        hist_ext = np.concatenate([hist[-3:], hist, hist[:3]])
        hist_smooth = uniform_filter1d(hist_ext, size=5)[3:-3]
        peaks, _ = find_peaks(hist_smooth, prominence=0.05*hist_smooth.max(),
                              distance=3, height=0.08*hist_smooth.max())
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        if len(peaks) == 0:
            mean_a = np.arctan2(np.sum(weights*np.sin(angles)),
                                np.sum(weights*np.cos(angles)))
            params = {'K': 1, 'means': np.array([mean_a]),
                      'kappas': np.array([2.0]),
                      'mixing_weights': np.array([1.0])}
        else:
            K = len(peaks)
            means = bin_centers[peaks]
            pis = hist_smooth[peaks]; pis = pis / pis.sum()
            params = {'K': K, 'means': means,
                      'kappas': np.ones(K)*2.0,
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
    # STAGE 10: VDR CORRIDOR SPLITTING
    # =================================================================
    def _try_split_corridor_vdr(self, corridor_mask, density_smooth):
        ys, xs = np.where(corridor_mask)
        if len(xs) == 0: return [corridor_mask]
        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()
        if (y_max-y_min) < 20 or (x_max-x_min) < 20:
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
        min_d = max(5, int(0.03*self.diag), len(avg_prof)//8)
        peaks, _ = find_peaks(avg_prof, prominence=0.1, distance=min_d,
                              height=0.15)
        if len(peaks) <= 1: return [corridor_mask]
        valleys = []
        for i in range(len(peaks)-1):
            seg = avg_prof[peaks[i]:peaks[i+1]+1]
            v_min_idx = peaks[i] + np.argmin(seg)
            v_min = seg.min()
            p_avg = (avg_prof[peaks[i]] + avg_prof[peaks[i+1]]) / 2
            vdr = 1.0 - v_min/p_avg if p_avg > 0 else 0.0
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
    # STAGE 13: WRONG-WAY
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
        cv2.putText(coh_vis, "ANGELA - COHERENCE MAP kappa", (10, 40),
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
        cv2.putText(jm_vis, "ANGELA - JOINT MASK D*kappa", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'joint_mask.png'), jm_vis)

        # ★ 4) VMM CLUSTER MAP — shows how VMM assigns pixels to clusters
        CLUSTER_COLORS = [
            (0, 255, 0), (0, 100, 255), (255, 0, 255), (255, 255, 0),
            (0, 255, 255), (255, 128, 0), (128, 0, 255), (255, 0, 128)]
        clmap = self._cluster_label_map
        K_vis = int(clmap.max()) + 1
        cl_vis = frame.copy()
        cl_overlay = np.zeros_like(cl_vis)
        for k in range(K_vis):
            mask_k = (clmap == k)
            c = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
            cl_overlay[mask_k] = c
        cl_vis = cv2.addWeighted(cl_vis, 0.45, cl_overlay, 0.55, 0)
        # Label each cluster with its VMM direction
        vmm_p = results.get('vmm_params', {})
        means_deg = vmm_p.get('means_deg', [])
        for k in range(min(K_vis, len(means_deg))):
            ys_k, xs_k = np.where(clmap == k)
            if len(xs_k) > 0:
                cx_k, cy_k = int(xs_k.mean()), int(ys_k.mean())
                c = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
                txt = f"Cluster {k}: {means_deg[k]:.0f} deg"
                cv2.putText(cl_vis, txt, (cx_k - 80, cy_k),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 4)
                cv2.putText(cl_vis, txt, (cx_k - 80, cy_k),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        cv2.putText(cl_vis, f"ANGELA - VMM CLUSTERS (K={K_vis})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'vmm_cluster_map.png'), cl_vis)

        # 6) Lane regions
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
        cv2.putText(vis, "ANGELA - LANE REGIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'lane_regions.png'), vis)

        # 7) Direction overlay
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
        cv2.putText(vis, "ANGELA - LANE DIRECTIONS", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_overlay.png'), vis)

        # 8) Combined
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
        omega_txt = f"Omega={results.get('global_confidence', 0):.3f}"
        if results.get('insufficient_data'):
            omega_txt += " [INSUFFICIENT]"
        cv2.putText(vis, f"ANGELA VMM-CC | {omega_txt}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'combined_output.png'), vis)

        # 9) Direction field — color arrows by VMM cluster
        vis = frame.copy()
        step = max(20, int(self.diag * 0.015))
        clmap = self._cluster_label_map
        for y in range(step, self.H - step, step):
            for x in range(step, self.W - step, step):
                if self._density_smooth[y, x] < self.density_thresh:
                    continue
                ddx, ddy = self._avg_dx[y, x], self._avg_dy[y, x]
                m = np.hypot(ddx, ddy)
                if m < 0.01: continue
                s = int(step * 0.8)
                # Color by VMM cluster assignment
                k = clmap[y, x]
                if k >= 0:
                    color = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
                else:
                    color = (128, 128, 128)  # gray for unassigned
                cv2.arrowedLine(vis, (x, y),
                                (int(x + ddx/m*s), int(y + ddy/m*s)),
                                color, 2, tipLength=0.4)
        cv2.putText(vis, f"ANGELA - DIRECTION FIELD (colored by VMM cluster, K={K_vis})",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.imwrite(os.path.join(output_dir, 'direction_field.png'), vis)

        # 10) Direction angle map (HSV)
        mag = np.hypot(self._avg_dx, self._avg_dy)
        angle_norm = ((np.arctan2(self._avg_dy, self._avg_dx) + np.pi) /
                      (2 * np.pi) * 180).astype(np.uint8)
        sat = (np.clip(mag / (mag.max() + 1e-10), 0, 1) * 255).astype(np.uint8)
        val = (np.clip(self._density_smooth, 0, 1) * 255).astype(np.uint8)
        hsv = np.stack([angle_norm, sat, val], axis=-1)
        vis_angle = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.putText(vis_angle, "ANGELA - DIRECTION ANGLE MAP", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(output_dir, 'direction_angle_map.png'), vis_angle)

        # 11) JSON
        export = {
            'method': results['method'],
            'timestamp': datetime.now().isoformat(),
            'lane_count': results['lane_count'],
            'lanes': results['lanes'],
            'total_displacements': results['total_displacements'],
            'global_confidence': results['global_confidence'],
            'insufficient_data': results.get('insufficient_data', False),
            'vmm_params': results.get('vmm_params', {}),
            'dgb_stats': results.get('dgb_stats', {}),
            'dacc_stats': results.get('dacc_stats', {}),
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
            },
        }
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(export, f, indent=2, default=str)

        print(f"[ANGELA] All outputs saved to: {output_dir}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    root = tk.Tk()
    root.withdraw()
    video_path = filedialog.askopenfilename(
        title="ANGELA (VMM-CC) — Select Video for Lane Detection",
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
    output_dir = os.path.join(output_root, f"ANGELA_{video_name}")

    print()
    print("=" * 70)
    print("  ANGELA — VMM-Guided Lane Separation")
    print("  Fixes merged-lane problem on divided highways & U-turns")
    print("  Uses GLOBAL VMM clusters (not local gradient)")
    print("=" * 70)
    print(f"  Video:  {video_path}")
    print(f"  Output: {output_dir}")
    print("=" * 70)
    print()

    detector = ANGELADetector(video_path)
    results = detector.process()
    detector.generate_outputs(output_dir, results)

    print()
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Detected {results['lane_count']} lane(s):")
    for l in results['lanes']:
        print(f"    Lane {l['lane_id']}: {l['cardinal_direction']} "
              f"({l['direction_angle']}°, Ω={l['coherence']})")
    print(f"\n  Global confidence Ω = {results['global_confidence']:.3f}")
    if results.get('insufficient_data'):
        print("  ⚠  WARNING: Insufficient data")
    vmm_cc = results.get('vmm_cc_stats', {})
    print(f"\n  VMM-CC: K*={results['vmm_params']['K']}, "
          f"raw_regions={vmm_cc.get('raw_regions', '?')}, "
          f"final_lanes={vmm_cc.get('final_lanes', '?')}")
    print(f"  VMM means: {results['vmm_params']['means_deg']}°")
    print(f"\n  Output: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
