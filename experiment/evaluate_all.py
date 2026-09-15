"""
evaluate_all.py - Run 6 lane detection architectures on DETRAC
image sequences and compare against LabelMe ground truth annotations.

ARCHITECTURES:
    1. ANGELA      (VMM-CC, latest)
    2. STRIDE      (RD-Pro, best YOLO-based - PROPOSED)
    3. MAHA        (density + direction field)
    4. RD          (direction-first split)
    5. VSTC_2015   (trajectory vector clustering)
    6. RSmap_2013  (road score map + active contours)

GROUND TRUTH (ground_truth/<SCENE>.json - LabelMe format):
    - "lane N"             -> polygon defining lane region
    - "direction vector N" -> undirected LINE (two endpoints, no arrow)
      We try BOTH orientations and pick the one with LEAST error.

OUTPUT STRUCTURE:
    results/
        MVI_39051/                      <- per-scene folder
            ANGELA/                     <- per-architecture
                (all model visual outputs)
                results.json            <- raw model output
                evaluation.json         <- accuracy vs GT
                comparison.png          <- GT vs predicted overlay
            STRIDE/
            MAHA/
            RD/
            VSTC_2015/
            RSmap_2013/
            overall_results.json        <- summary of ALL archs

USAGE:
    python evaluate_all.py                     # all archs
    python evaluate_all.py --arch STRIDE       # one arch only
"""

import cv2
import numpy as np
import json
import os
import sys
import glob
import math
import argparse
import tempfile
import traceback
from datetime import datetime
from scipy.optimize import linear_sum_assignment

# ============================================================================
# PATHS
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DETRAC_ROOT = os.environ.get(
    "STRIDE_DETRAC_ROOT",
    os.path.join(SCRIPT_DIR, "..", "data", "UA-DETRAC", "DETRAC-Images"),
)
GT_DIR = os.path.join(SCRIPT_DIR, "ground_truth")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
ARCH_DIR = os.path.join(SCRIPT_DIR, "architectures")

sys.path.insert(0, ARCH_DIR)
sys.path.insert(0, SCRIPT_DIR)


# ============================================================================
# FRAMES → VIDEO
# ============================================================================
def frames_to_video(frames_dir, output_path, fps=25.0):
    """Convert directory of img00001.jpg ... to a .mp4 video."""
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "img*.jpg")))
    if not frame_files:
        frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        raise FileNotFoundError(f"No images in {frames_dir}")

    sample = cv2.imread(frame_files[0])
    H, W = sample.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video writer: {output_path}")

    print(f"  Converting {len(frame_files)} frames ({W}x{H}) → video...")
    for i, fp in enumerate(frame_files):
        frame = cv2.imread(fp)
        if frame is not None:
            writer.write(frame)
    writer.release()
    print(f"  Video ready: {len(frame_files)} frames @ {fps}fps")
    return output_path


# ============================================================================
# LOAD GROUND TRUTH
# ============================================================================
def load_ground_truth(json_path):
    """Parse LabelMe JSON → lanes (polygons) + directions (undirected lines)."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    lanes = {}       # {lane_id: np.array of polygon vertices}
    directions = {}  # {dir_id: (pt_A, pt_B)}

    for shape in data.get('shapes', []):
        label = shape['label'].strip().lower()
        points = shape['points']

        if label.startswith('lane'):
            try:
                lid = int(label.replace('lane', '').strip())
                if lid in lanes:
                    replacement = max(lanes) + 1
                    while replacement in lanes:
                        replacement += 1
                    print(
                        f"  Duplicate lane label {lid}; preserving polygon "
                        f"as lane {replacement}"
                    )
                    lid = replacement
                lanes[lid] = np.array(points, dtype=np.float64)
            except ValueError:
                pass

        elif 'direction' in label and 'vector' in label:
            try:
                did = int(''.join(filter(str.isdigit, label)))
                if len(points) >= 2:
                    directions[did] = (
                        np.array(points[0], dtype=np.float64),
                        np.array(points[1], dtype=np.float64),
                    )
            except ValueError:
                pass

    print(f"  GT loaded: {len(lanes)} lane(s), {len(directions)} direction(s)")
    for did, (a, b) in directions.items():
        ang1 = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0])) % 360
        ang2 = (ang1 + 180) % 360
        print(f"    dir {did}: ({a[0]:.0f},{a[1]:.0f})↔({b[0]:.0f},{b[1]:.0f})  "
              f"[{ang1:.1f}° or {ang2:.1f}°]")

    directed_angles = {}
    scene = os.path.splitext(os.path.basename(json_path))[0]
    derived_path = os.path.join(
        SCRIPT_DIR, "derived_directions", f"{scene}.json"
    )
    if os.path.isfile(derived_path):
        try:
            with open(derived_path, "r", encoding="utf-8") as handle:
                derived = json.load(handle)
            for lane_id, lane in derived.get("lanes", {}).items():
                angle = lane.get("angle_deg")
                support = int(lane.get("track_segments", 0) or 0)
                resultant = float(lane.get("resultant_length", 0.0) or 0.0)
                if angle is not None and support >= 3 and resultant >= 0.80:
                    directed_angles[int(lane_id)] = float(angle)
            print(
                "  Official-track directed GT: "
                f"{len(directed_angles)} high-confidence lane(s)"
            )
        except (OSError, ValueError, TypeError) as error:
            print(f"  Ignoring invalid directed GT sidecar: {error}")

    return {
        'lanes': lanes,
        'directions': directions,
        'directed_angles': directed_angles,
        'directed_direction_source': (
            "official UA-DETRAC track bottom-centre motion"
            if directed_angles else None
        ),
        'image_height': data.get('imageHeight', 0),
        'image_width': data.get('imageWidth', 0),
    }


# ============================================================================
# GEOMETRY HELPERS
# ============================================================================
def circular_distance_deg(a, b):
    """Shortest angular distance in [0, 180]."""
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def direction_error_undirected(pred_angle, pt_a, pt_b):
    """
    Compare predicted directed angle against an UNDIRECTED GT line.
    Try both A→B and B→A, return the MIN error (always in [0, 90]).
    """
    dx, dy = pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]
    ang_ab = math.degrees(math.atan2(dy, dx)) % 360
    ang_ba = (ang_ab + 180) % 360

    err_ab = circular_distance_deg(pred_angle, ang_ab)
    err_ba = circular_distance_deg(pred_angle, ang_ba)

    if err_ab <= err_ba:
        return err_ab, ang_ab
    else:
        return err_ba, ang_ba


def direction_error_directed(pred_angle, pt_a, pt_b):
    """Compare against the annotated A-to-B orientation of a direction line."""
    dx, dy = pt_b[0] - pt_a[0], pt_b[1] - pt_a[1]
    gt_angle = math.degrees(math.atan2(dy, dx)) % 360
    return circular_distance_deg(pred_angle, gt_angle), gt_angle


def polygon_to_mask(polygon_pts, H, W):
    """Polygon vertices → binary mask."""
    mask = np.zeros((H, W), dtype=np.uint8)
    pts = np.array(polygon_pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def compute_iou(mask_a, mask_b):
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter) / float(union) if union > 0 else 0.0


# ============================================================================
# MATCH LANES — by Region IoU (not centroid)
# ============================================================================
def match_lanes(predicted_lanes, gt_lanes, gt_directions,
                img_h, img_w, predicted_masks=None, min_match_iou=0.05,
                gt_directed_angles=None):
    """
    Match predicted lanes to GT lanes by REGION OVERLAP (IoU).

    predicted_masks: optional dict {lane_id: bool mask (H,W)}.
                     If None, falls back to bbox rectangles.
    """
    if not predicted_lanes or not gt_lanes or img_h <= 0 or img_w <= 0:
        return []

    gt_ids = sorted(gt_lanes.keys())
    n_gt = len(gt_ids)
    n_pred = len(predicted_lanes)

    # Build GT masks from polygons
    gt_masks = {}
    for gid in gt_ids:
        if gid in gt_lanes:
            gt_masks[gid] = polygon_to_mask(gt_lanes[gid], img_h, img_w)
        else:
            gt_masks[gid] = np.zeros((img_h, img_w), dtype=bool)

    # Build predicted masks
    pred_mask_arr = {}
    for pi, lane in enumerate(predicted_lanes):
        lid = lane.get('lane_id', pi)
        if predicted_masks is not None and lid in predicted_masks:
            pred_mask_arr[pi] = predicted_masks[lid]
        else:
            bbox = lane.get('bbox', None)
            m = np.zeros((img_h, img_w), dtype=bool)
            if bbox is not None:
                x, y, w, h = bbox
                m[max(0,y):min(img_h,y+h), max(0,x):min(img_w,x+w)] = True
            pred_mask_arr[pi] = m

    # IoU matrix
    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float64)
    for gi, gid in enumerate(gt_ids):
        for pi in range(n_pred):
            iou_mat[gi, pi] = compute_iou(gt_masks[gid], pred_mask_arr[pi])

    print(f"  IoU matrix (rows=GT, cols=Pred):")
    header = "        " + "  ".join(f"P{pi}" for pi in range(n_pred))
    print(header)
    for gi, gid in enumerate(gt_ids):
        row = "  ".join(f"{iou_mat[gi,pi]:.3f}" for pi in range(n_pred))
        print(f"    GT{gid}: {row}")

    # Globally optimal one-to-one assignment, followed by an explicit
    # minimum-overlap requirement. This prevents tiny accidental overlaps from
    # being counted as successful lane detections.
    used_gt, used_pred = set(), set()
    matches = []
    row_indices, column_indices = linear_sum_assignment(-iou_mat)
    for gi, pi in zip(row_indices, column_indices):
        iou_val = float(iou_mat[gi, pi])
        if iou_val < min_match_iou:
            continue
        used_gt.add(gi)
        used_pred.add(pi)

        gid = gt_ids[gi]
        pred = predicted_lanes[pi]
        pred_angle = pred.get('direction_angle',
                              pred.get('mean_angle', 0)) or 0
        directed_error = None
        labelme_a_to_b_error = None
        undirected_error = None
        directed_gt_angle = None
        best_gt_angle = None
        if gid in gt_directions:
            gt_a, gt_b = gt_directions[gid]
            undirected_error, best_gt_angle = direction_error_undirected(
                pred_angle, gt_a, gt_b)
            labelme_a_to_b_error, _ = direction_error_directed(
                pred_angle, gt_a, gt_b)
        if gt_directed_angles and gid in gt_directed_angles:
            directed_gt_angle = float(gt_directed_angles[gid]) % 360.0
            directed_error = circular_distance_deg(
                pred_angle, directed_gt_angle
            )

        matches.append({
            'gt_lane_id': int(gid),
            'pred_lane_id': int(pred.get('lane_id', pi)),
            'direction_error_deg': (
                round(undirected_error, 2)
                if undirected_error is not None else None),
            'direction_error_undirected_deg': (
                round(undirected_error, 2)
                if undirected_error is not None else None),
            'direction_error_directed_deg': (
                round(directed_error, 2)
                if directed_error is not None else None),
            'direction_error_labelme_a_to_b_deg': (
                round(labelme_a_to_b_error, 2)
                if labelme_a_to_b_error is not None else None),
            'best_gt_angle_deg': (
                round(best_gt_angle, 2)
                if best_gt_angle is not None else None),
            'directed_gt_angle_deg': (
                round(directed_gt_angle, 2)
                if directed_gt_angle is not None else None),
            'predicted_angle_deg': round(pred_angle, 2),
            'region_iou': round(float(iou_val), 4),
        })

    unmatched_gt = [gt_ids[gi] for gi in range(n_gt) if gi not in used_gt]
    unmatched_pred = [predicted_lanes[pi].get('lane_id', pi)
                      for pi in range(n_pred) if pi not in used_pred]
    if unmatched_gt:
        print(f"  ⚠ Unmatched GT lanes: {unmatched_gt}")
    if unmatched_pred:
        print(f"  ⚠ Unmatched predicted lanes: {unmatched_pred}")

    return matches


# ============================================================================
# COMPARISON VISUALIZATION
# ============================================================================
def draw_comparison(frame, gt, predicted_lanes, matches, output_path):
    vis = frame.copy()
    H, W = vis.shape[:2]
    arrow_len = int(math.sqrt(W**2 + H**2) * 0.08)

    # GT polygons (blue)
    for lid, poly in gt['lanes'].items():
        pts = poly.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], True, (255, 200, 0), 2)

    # GT direction lines (cyan, undirected)
    for did, (a, b) in gt['directions'].items():
        cv2.line(vis, (int(a[0]),int(a[1])), (int(b[0]),int(b[1])),
                 (255,255,0), 3)
        mx, my = int((a[0]+b[0])/2), int((a[1]+b[1])/2)
        cv2.putText(vis, f"GT dir {did}", (mx-30, my-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)

    # Predicted arrows (green)
    COLORS = [(0,255,0),(0,100,255),(255,0,255),(255,255,0),(0,255,255)]
    for lane in predicted_lanes:
        lid = lane.get('lane_id', 0)
        c = COLORS[lid % len(COLORS)]
        cx, cy = int(lane['centroid'][0]), int(lane['centroid'][1])
        ang = lane.get('direction_angle', lane.get('mean_angle', 0)) or 0
        rad = math.radians(ang)
        ex, ey = int(cx + math.cos(rad)*arrow_len), int(cy + math.sin(rad)*arrow_len)
        cv2.arrowedLine(vis, (cx,cy), (ex,ey), (255,255,255), 6, tipLength=0.25)
        cv2.arrowedLine(vis, (cx,cy), (ex,ey), c, 3, tipLength=0.25)
        cv2.putText(vis, f"P{lid}: {ang:.1f}deg", (cx-70, cy+25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)

    # Error text
    y = 30
    cv2.putText(vis, "GT (cyan lines) vs Predicted (arrows)", (10,y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
    for m in matches:
        y += 25
        direction_error = m.get("direction_error_deg")
        error_text = (
            f"{direction_error:.1f} deg"
            if direction_error is not None
            else "N/A"
        )
        txt = (
            f"GT{m['gt_lane_id']}<->P{m['pred_lane_id']}: "
            f"err={error_text} IoU={m['region_iou']:.3f}"
        )
        cv2.putText(vis, txt, (10,y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    cv2.imwrite(output_path, vis)


# ============================================================================
# ARCHITECTURE RUNNERS
# ============================================================================

def run_yolo_arch(arch_name, module_name, class_name, video_path, output_dir):
    """
    Run a YOLO-based architecture (ANGELA, MANIPRIYA, MAHA, RD).
    All share the same interface: Detector(video_path) → .process() → .generate_outputs()
    Returns: (results_dict, detector_object)
    """
    mod = __import__(module_name)
    Cls = getattr(mod, class_name)
    detector = Cls(video_path)
    results = detector.process()
    os.makedirs(output_dir, exist_ok=True)
    detector.generate_outputs(output_dir, results)

    # Save results.json
    rpath = os.path.join(output_dir, 'results.json')
    if not os.path.exists(rpath):
        with open(rpath, 'w') as f:
            json.dump(results, f, indent=2, default=str)

    return results, detector


def run_vstc_2015(video_path, output_dir):
    """Run the VSTC 2015 architecture."""
    from lane_detection_vstc_2015 import process_video
    results, detector = process_video(video_path, output_dir)
    return results, detector


def run_rsmap_2013(video_path, output_dir):
    """Run the RSmap 2013 architecture."""
    from lane_detection_rsmap_2013 import process_video
    results, detector = process_video(video_path, output_dir)
    return results, detector


def extract_predicted_masks(detector, predicted_lanes, H, W):
    """
    Try to extract region masks from detector internals.
    Returns dict {lane_id: bool mask} or None.
    """
    explicit_masks = getattr(detector, '_lane_masks', None)
    if explicit_masks:
        masks = {}
        for lane in predicted_lanes:
            lane_id = lane.get('lane_id', 0)
            mask = explicit_masks.get(lane_id)
            if mask is not None and mask.shape == (H, W):
                masks[lane_id] = mask.astype(bool)
        if masks:
            return masks

    labeled = None
    for attr in ['_final_labeled', '_labeled_regions']:
        if hasattr(detector, attr):
            labeled = getattr(detector, attr)
            break

    if labeled is None or H <= 0 or W <= 0:
        return None

    masks = {}
    for lane in predicted_lanes:
        lid = lane.get('lane_id', 0)
        rlabel = lane.get('region_label',
                          lane.get('region_mask_label', lid + 1))
        masks[lid] = (labeled == rlabel)
    return masks


# ============================================================================
# MERGE OVERLAPPING PREDICTED LANES (handles over-segmentation)
# ============================================================================

def _build_pred_mask(lane, pred_masks_dict, img_h, img_w):
    """Build a boolean mask for one predicted lane."""
    lid = lane.get('lane_id', 0)
    if pred_masks_dict is not None and lid in pred_masks_dict:
        return pred_masks_dict[lid]
    bbox = lane.get('bbox', None)
    m = np.zeros((img_h, img_w), dtype=bool)
    if bbox is not None:
        x, y, w, h = bbox
        m[max(0, y):min(img_h, y + h), max(0, x):min(img_w, x + w)] = True
    return m


def merge_overlapping_lanes(predicted_lanes, pred_masks_dict, img_h, img_w,
                            iou_thresh=0.15, containment_thresh=0.60,
                            angle_thresh=45.0):
    """
    Merge predicted lanes that overlap significantly and share similar
    direction angles.  Solves the over-segmentation problem where the
    architecture splits one physical lane into many small predicted lanes.

    Merge condition (both must hold):
      1. Spatial overlap:  IoU > iou_thresh  OR  one lane contains > containment_thresh
         of the other lane's pixels.
      2. Direction similarity:  circular angular distance < angle_thresh.

    Returns: (merged_lanes, merged_masks)
    """
    if len(predicted_lanes) <= 1 or img_h <= 0 or img_w <= 0:
        return predicted_lanes, pred_masks_dict

    # Build masks for every predicted lane
    masks = []
    for lane in predicted_lanes:
        masks.append(_build_pred_mask(lane, pred_masks_dict, img_h, img_w))

    n = len(predicted_lanes)
    # Union-Find for merging groups
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Check all pairs
    for i in range(n):
        for j in range(i + 1, n):
            # Direction similarity check first (cheap)
            ang_i = (predicted_lanes[i].get('direction_angle',
                     predicted_lanes[i].get('mean_angle', 0)) or 0)
            ang_j = (predicted_lanes[j].get('direction_angle',
                     predicted_lanes[j].get('mean_angle', 0)) or 0)
            if circular_distance_deg(ang_i, ang_j) > angle_thresh:
                continue

            # Spatial overlap check
            inter = np.logical_and(masks[i], masks[j]).sum()
            union_px = np.logical_or(masks[i], masks[j]).sum()
            area_i = masks[i].sum()
            area_j = masks[j].sum()

            if union_px == 0:
                continue

            iou_val = float(inter) / float(union_px)
            # Containment: fraction of smaller lane inside larger
            containment = 0.0
            if area_i > 0:
                containment = max(containment, float(inter) / float(area_i))
            if area_j > 0:
                containment = max(containment, float(inter) / float(area_j))

            if iou_val >= iou_thresh or containment >= containment_thresh:
                union(i, j)

    # Group lanes by root
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    if len(groups) == n:
        # Nothing to merge
        return predicted_lanes, pred_masks_dict

    # Build merged lanes
    merged_lanes = []
    merged_masks = {} if pred_masks_dict is not None else None
    new_id = 0

    for root, members in groups.items():
        if len(members) == 1:
            # Single lane, keep as-is but renumber
            lane = dict(predicted_lanes[members[0]])
            lane['lane_id'] = new_id
            if 'pre_merge_ids' not in lane:
                lane['pre_merge_ids'] = [predicted_lanes[members[0]].get('lane_id', members[0])]
            merged_lanes.append(lane)
            if merged_masks is not None:
                merged_masks[new_id] = masks[members[0]]
        else:
            # Merge multiple lanes
            # Combined mask = union of all member masks
            combined_mask = np.zeros((img_h, img_w), dtype=bool)
            total_area = 0
            weighted_cx, weighted_cy = 0.0, 0.0
            sin_sum, cos_sum = 0.0, 0.0
            original_ids = []
            all_bboxes = []

            for mi in members:
                m = masks[mi]
                combined_mask = np.logical_or(combined_mask, m)
                area = float(m.sum())
                total_area += area
                lane_data = predicted_lanes[mi]
                original_ids.append(lane_data.get('lane_id', mi))

                cx, cy = lane_data.get('centroid', [0, 0])
                weighted_cx += cx * area
                weighted_cy += cy * area

                ang = (lane_data.get('direction_angle',
                       lane_data.get('mean_angle', 0)) or 0)
                sin_sum += math.sin(math.radians(ang)) * area
                cos_sum += math.cos(math.radians(ang)) * area

                bbox = lane_data.get('bbox', None)
                if bbox:
                    all_bboxes.append(bbox)

            # Weighted centroid
            if total_area > 0:
                merged_cx = weighted_cx / total_area
                merged_cy = weighted_cy / total_area
            else:
                merged_cx, merged_cy = 0.0, 0.0

            # Circular mean of direction angle (area-weighted)
            merged_angle = math.degrees(math.atan2(sin_sum, cos_sum)) % 360

            # Combined bounding box
            merged_bbox = None
            if all_bboxes:
                x_min = min(b[0] for b in all_bboxes)
                y_min = min(b[1] for b in all_bboxes)
                x_max = max(b[0] + b[2] for b in all_bboxes)
                y_max = max(b[1] + b[3] for b in all_bboxes)
                merged_bbox = [x_min, y_min, x_max - x_min, y_max - y_min]

            merged_lane = {
                'lane_id': new_id,
                'centroid': [merged_cx, merged_cy],
                'direction_angle': merged_angle,
                'vehicle_count': sum(
                    predicted_lanes[mi].get('vehicle_count', 0)
                    for mi in members),
                'pre_merge_ids': original_ids,
                'merged_from': len(members),
            }
            if merged_bbox:
                merged_lane['bbox'] = merged_bbox
            # Carry over any extra keys from the first member
            for key in predicted_lanes[members[0]]:
                if key not in merged_lane:
                    merged_lane[key] = predicted_lanes[members[0]][key]

            merged_lanes.append(merged_lane)
            if merged_masks is not None:
                merged_masks[new_id] = combined_mask

        new_id += 1

    orig_count = len(predicted_lanes)
    merged_count = len(merged_lanes)
    if merged_count < orig_count:
        print(f"  MERGE: {orig_count} predicted lanes -> {merged_count} "
              f"(merged {orig_count - merged_count} overlapping lanes)")
        for ml in merged_lanes:
            if ml.get('merged_from', 1) > 1:
                print(f"    Lane {ml['lane_id']}: merged from "
                      f"original IDs {ml['pre_merge_ids']}")

    return merged_lanes, merged_masks


# ============================================================================
# FULL PIPELINE: RUN + EVALUATE ONE ARCHITECTURE
# ============================================================================

ARCHITECTURES = {
    "ANGELA":     ("ANGELA",     "ANGELADetector",     "yolo"),
    "STRIDE":     ("STRIDE",     "STRIDEDetector",     "yolo"),
    "STRIDE_R":   ("STRIDE_R",   "STRIDERDetector",    "yolo"),
    "STRIDE_R_POINT": (
        "STRIDE_R", "STRIDERPointDetector", "yolo"),
    "STRIDE_R_SWEPT": (
        "STRIDE_R", "STRIDERSweptDetector", "yolo"),
    "STRIDE_R_POINT_PURITY": (
        "STRIDE_R", "STRIDERPointPurityDetector", "yolo"),
    "STRIDE_R_PURITY": (
        "STRIDE_R", "STRIDERPurityDetector", "yolo"),
    "STRIDE_CFPT": (
        "STRIDE_R", "STRIDECFPTDetector", "yolo"),
    "STRIDE_EOC": (
        "STRIDE_EOC", "STRIDEEOCDetector", "yolo"),
    "STRIDE_DCCS": (
        "STRIDE_R", "STRIDEDCCSDetector", "yolo"),
    "MAHA":       ("MAHA",       "MAHALaneDetector",   "yolo"),
    "RD":         ("RD",         "RDLaneDetector",     "yolo"),
    "VSTC_2015":  (None,         None,                 "vstc"),
    "RSmap_2013": (None,         None,                 "rsmap"),
}


def run_one(arch_name, video_path, output_dir, gt, ref_frame):
    """
    Run one architecture and evaluate against GT.

    Returns: evaluation dict (or None on failure).
    """
    print(f"\n{'─'*60}")
    print(f"  Running {arch_name}...")
    print(f"{'─'*60}")

    module_name, class_name, kind = ARCHITECTURES[arch_name]

    try:
        if kind == "yolo":
            results, detector = run_yolo_arch(
                arch_name, module_name, class_name, video_path, output_dir)
        elif kind == "vstc":
            results, detector = run_vstc_2015(video_path, output_dir)
        elif kind == "rsmap":
            results, detector = run_rsmap_2013(video_path, output_dir)
        else:
            raise ValueError(f"Unknown kind: {kind}")
    except Exception as e:
        print(f"  ✗ {arch_name} FAILED: {e}")
        traceback.print_exc()
        return None

    predicted_lanes = results.get('lanes', [])
    if not predicted_lanes:
        print(f"  ⚠ {arch_name} detected 0 lanes")

    # Normalize direction_angle key (VSTC uses 'mean_angle')
    for lane in predicted_lanes:
        if 'direction_angle' not in lane and 'mean_angle' in lane:
            lane['direction_angle'] = lane['mean_angle']
        if 'centroid' not in lane:
            # Some archs store centroid as tuple or list under different names
            if 'centroid' not in lane:
                bbox = lane.get('bbox', None)
                if bbox:
                    x, y, w, h = bbox if len(bbox) == 4 else (0,0,0,0)
                    lane['centroid'] = [x + w/2, y + h/2]
                else:
                    lane['centroid'] = [0, 0]
        # Ensure centroid is a list (some store as np.array or tuple)
        if hasattr(lane.get('centroid'), 'tolist'):
            lane['centroid'] = lane['centroid'].tolist()

    # Resolve image dimensions (GT JSON may have them, or fallback to model output)
    fs = results.get('frame_shape', (0, 0))  # (height, width) for 2013/2015
    vi = results.get('video_info', {})
    img_h = gt['image_height'] or vi.get('height', 0) or (fs[0] if len(fs) >= 1 else 0)
    img_w = gt['image_width'] or vi.get('width', 0) or (fs[1] if len(fs) >= 2 else 0)
    # If still zero, read from ref_frame
    if (img_h <= 0 or img_w <= 0) and ref_frame is not None:
        img_h, img_w = ref_frame.shape[:2]

    # Try to get exact region masks from detector
    pred_masks = extract_predicted_masks(detector, predicted_lanes, img_h, img_w)
    mask_source = "detector regions" if pred_masks else "bbox fallback"
    print(f"  Matching via {mask_source}")

    # Merge over-segmented predicted lanes before evaluation
    n_before_merge = len(predicted_lanes)
    predicted_lanes, pred_masks = merge_overlapping_lanes(
        predicted_lanes, pred_masks, img_h, img_w)

    # Match by region IoU
    matches = match_lanes(
        predicted_lanes, gt['lanes'], gt['directions'],
        img_h, img_w, predicted_masks=pred_masks,
        gt_directed_angles=gt.get('directed_angles'))

    # Metrics. Every missed GT lane contributes zero to recall-aware IoU.
    n_gt = len(gt['lanes'])
    n_gt_directions = len(gt['directions'])
    n_gt_directed_directions = len(gt.get('directed_angles', {}))
    n_pred = len(predicted_lanes)
    dir_errors = [
        m['direction_error_undirected_deg'] for m in matches
        if m.get('direction_error_undirected_deg') is not None
    ]
    directed_errors = [
        m['direction_error_directed_deg'] for m in matches
        if m.get('direction_error_directed_deg') is not None
    ]
    ious = [m['region_iou'] for m in matches]

    mean_dir_err = round(float(np.mean(dir_errors)), 2) if dir_errors else float('inf')
    max_dir_err = round(float(max(dir_errors)), 2) if dir_errors else float('inf')
    mean_directed_err = (
        round(float(np.mean(directed_errors)), 2)
        if directed_errors else float('inf')
    )
    matched_iou = round(float(np.mean(ious)), 4) if ious else 0.0
    iou_sum = float(np.sum(ious))
    recall_aware_iou = round(iou_sum / n_gt, 4) if n_gt else 0.0
    precision_aware_iou = round(iou_sum / n_pred, 4) if n_pred else 0.0
    symmetric_iou = (
        round(iou_sum / max(n_gt, n_pred), 4)
        if max(n_gt, n_pred) else 0.0
    )
    region_recall = len(matches) / n_gt if n_gt else 0.0
    region_precision = len(matches) / n_pred if n_pred else 0.0
    region_f1 = (
        2 * region_precision * region_recall / (region_precision + region_recall)
        if region_precision + region_recall else 0.0
    )
    direction_coverage = (
        len(dir_errors) / n_gt_directions if n_gt_directions else 0.0
    )
    directed_direction_coverage = (
        len(directed_errors) / n_gt_directed_directions
        if n_gt_directed_directions else 0.0
    )
    roi_error = round(1.0 - recall_aware_iou, 4)
    lane_count_error = abs(n_pred - n_gt)

    evaluation = {
        'architecture': arch_name,
        'timestamp': datetime.now().isoformat(),
        'gt_lane_count': n_gt,
        'predicted_lane_count': n_pred,
        'pre_merge_lane_count': n_before_merge,
        'lanes_merged': n_before_merge - n_pred,
        'lane_count_correct': (n_pred == n_gt),
        'lane_count_error': lane_count_error,
        'lane_matches': matches,
        'matched_lane_count': len(matches),
        'region_precision': round(region_precision, 4),
        'region_recall': round(region_recall, 4),
        'region_f1': round(region_f1, 4),
        'direction_coverage': round(direction_coverage, 4),
        'directed_direction_coverage': round(
            directed_direction_coverage, 4
        ),
        'mean_direction_error_deg': mean_dir_err,
        'mean_direction_error_undirected_deg': mean_dir_err,
        'mean_direction_error_directed_deg': mean_directed_err,
        'directed_direction_source': gt.get(
            'directed_direction_source'
        ),
        'max_direction_error_deg': max_dir_err,
        'mean_region_iou': recall_aware_iou,
        'mean_region_iou_recall_aware': recall_aware_iou,
        'mean_region_iou_precision_aware': precision_aware_iou,
        'mean_region_iou_symmetric': symmetric_iou,
        'mean_region_iou_matched': matched_iou,
        'roi_error': roi_error,
        'mask_source': mask_source,
        'global_confidence': results.get('global_confidence', None),
        'reliability': results.get('reliability', None),
        'abstain': results.get('abstain', False),
        'runtime': results.get('runtime', None),
        'traffic_evidence': results.get('traffic_evidence', None),
        'video_info': results.get('video_info', None),
        'minimum_match_iou': 0.05,
        'note': (
            "Recall-aware IoU assigns zero to unmatched GT lanes. "
            "Undirected error uses the LabelMe flow axis. Directed error uses "
            "high-confidence motion derived from official UA-DETRAC tracks."
        ),
    }

    # Save evaluation.json
    eval_path = os.path.join(output_dir, 'evaluation.json')
    with open(eval_path, 'w') as f:
        json.dump(evaluation, f, indent=2, default=str)

    # Save comparison.png
    if ref_frame is not None:
        comp_path = os.path.join(output_dir, 'comparison.png')
        draw_comparison(ref_frame, gt, predicted_lanes, matches, comp_path)

    # Print
    print(f"\n  ── {arch_name} RESULTS ──")
    print(f"  Lanes: GT={n_gt}, Pred={n_pred} "
          f"{'✓' if n_pred == n_gt else '✗'}  (lane count error: {lane_count_error})")
    print(f"  Direction coverage:   {direction_coverage:.3f}")
    print(f"  Direction error (undirected): {mean_dir_err}°")
    print(
        "  Direction error (official tracks): "
        f"{mean_directed_err}° "
        f"(coverage={directed_direction_coverage:.3f})"
    )
    print(f"  Max direction error:  {max_dir_err}°")
    print(f"  Recall-aware IoU:     {recall_aware_iou}")
    print(f"  Matched-only IoU:     {matched_iou}")
    print(f"  Region P/R/F1:        {region_precision:.3f}/"
          f"{region_recall:.3f}/{region_f1:.3f}")
    for m in matches:
        if m['direction_error_undirected_deg'] is None:
            direction_text = "direction=N/A"
        else:
            direction_text = (
                f"err={m['direction_error_undirected_deg']:.1f}° "
                f"(GT={m['best_gt_angle_deg']:.1f}°, "
                f"pred={m['predicted_angle_deg']:.1f}°)"
            )
        print(f"    GT{m['gt_lane_id']} ↔ P{m['pred_lane_id']}: "
              f"{direction_text}  IoU={m['region_iou']:.3f}")

    return evaluation


# ============================================================================
# MAIN — run all architectures on MVI_39051 (or any scene)
# ============================================================================
def evaluate_scene(scene, arch_list, keep_video=False, skip_existing=False):
    """
    Evaluate one scene: load GT from density/, run architectures,
    save results to results/<scene>/.
    Returns list of evaluation dicts (one per architecture).
    """
    frames_dir = os.path.join(DETRAC_ROOT, scene)
    gt_json = os.path.join(GT_DIR, f"{scene}.json")
    scene_out_dir = os.path.join(RESULTS_DIR, scene)

    # Validate
    if not os.path.isdir(frames_dir):
        print(f"  SKIP {scene}: frames folder not found at {frames_dir}")
        return []
    if not os.path.isfile(gt_json):
        print(f"  SKIP {scene}: GT JSON not found at {gt_json}")
        return []

    print(f"\n{'='*70}")
    print(f"  LANE DETECTION EVALUATION -- {scene}")
    print(f"{'='*70}")

    # Load GT
    gt = load_ground_truth(gt_json)

    # STRIDE-R variants can read the numbered images directly. Other legacy
    # architectures retain the MP4 conversion path for compatibility.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    direct_sequence_architectures = {
        "STRIDE_R",
        "STRIDE_R_POINT",
        "STRIDE_R_SWEPT",
        "STRIDE_R_POINT_PURITY",
        "STRIDE_R_PURITY",
        "STRIDE_CFPT",
        "STRIDE_EOC",
    }
    using_image_sequence = all(
        architecture in direct_sequence_architectures
        for architecture in arch_list
    )
    if using_image_sequence:
        video_path = os.path.join(frames_dir, "img%05d.jpg")
        print(f"  Using image sequence directly: {video_path}")
    else:
        video_path = os.path.join(RESULTS_DIR, f"_temp_{scene}.mp4")
        frames_to_video(frames_dir, video_path, fps=25.0)

    # Reference frame for comparison images
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "img*.jpg")))
    if not frame_files:
        frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    ref_frame = cv2.imread(frame_files[0]) if frame_files else None

    # Run each architecture
    all_evals = []
    for arch_name in arch_list:
        out_dir = os.path.join(scene_out_dir, arch_name)
        existing_evaluation = os.path.join(out_dir, 'evaluation.json')
        if skip_existing and os.path.isfile(existing_evaluation):
            try:
                with open(existing_evaluation, 'r') as handle:
                    cached_evaluation = json.load(handle)
                all_evals.append(cached_evaluation)
                print(f"  Reusing existing evaluation: {existing_evaluation}")
                continue
            except (OSError, ValueError):
                pass
        evaluation = run_one(arch_name, video_path, out_dir, gt, ref_frame)
        if evaluation:
            all_evals.append(evaluation)

    # Cleanup temp video
    if (
        not using_image_sequence
        and not keep_video
        and os.path.exists(video_path)
    ):
        os.remove(video_path)
        print(f"\n  Temp video removed.")

    # ── Save overall results for this scene ──
    if all_evals:
        ranked = sorted(all_evals, key=lambda e: (
            e['mean_direction_error_deg'],
            e.get('roi_error', 1.0),
            e.get('lane_count_error', 999),
        ))
        for rank_idx, e in enumerate(ranked, start=1):
            e['rank'] = rank_idx

        print(f"\n\n{'='*70}")
        print(f"  OVERALL RESULTS -- {scene}")
        print(f"  Ranking priority: Direction Error -> ROI Error -> Lane Count Error")
        print(f"{'='*70}")
        header = (f"  {'Rank':<5} {'Architecture':<15} {'DirErr':<10} "
                  f"{'ROI Err':<10} {'#Lane Err':<10} {'IoU':<10} {'GT':<4} {'Pred':<5}")
        print(header)
        print(f"  {'---':<5} {'---':<15} {'---':<10} {'---':<10} {'---':<10} {'---':<10} {'---':<4} {'---':<5}")
        for e in ranked:
            print(f"  {e['rank']:<5} {e['architecture']:<15} "
                  f"{e['mean_direction_error_deg']:<10} "
                  f"{e.get('roi_error', 'N/A'):<10} "
                  f"{e.get('lane_count_error', 'N/A'):<10} "
                  f"{e['mean_region_iou']:<10} "
                  f"{e['gt_lane_count']:<4} "
                  f"{e['predicted_lane_count']:<5}")

        best = ranked[0]
        print(f"\n  BEST: {best['architecture']} (Rank 1)")
        print(f"       Direction Error: {best['mean_direction_error_deg']}")
        print(f"       ROI Error:       {best.get('roi_error', 'N/A')}")
        print(f"       Lane Count Error:{best.get('lane_count_error', 'N/A')}")

        overall = {
            'scene': scene,
            'timestamp': datetime.now().isoformat(),
            'ranking_criteria': [
                '1. mean_direction_error_deg (lower is better)',
                '2. roi_error = 1 - mean_IoU (lower is better)',
                '3. lane_count_error = |pred - gt| (lower is better)',
            ],
            'architectures_evaluated': [e['architecture'] for e in ranked],
            'rankings': [
                {
                    'rank': e['rank'],
                    'architecture': e['architecture'],
                    'mean_direction_error_deg': e['mean_direction_error_deg'],
                    'roi_error': e.get('roi_error'),
                    'lane_count_error': e.get('lane_count_error'),
                    'mean_region_iou': e['mean_region_iou'],
                } for e in ranked
            ],
            'best_architecture': best['architecture'],
            'results': ranked,
        }
        overall_path = os.path.join(scene_out_dir, 'overall_results.json')
        os.makedirs(scene_out_dir, exist_ok=True)
        with open(overall_path, 'w') as f:
            json.dump(overall, f, indent=2, default=str)
        print(f"\n  Overall results saved: {overall_path}")
        print(f"  Per-arch outputs in:   {scene_out_dir}/")

    return all_evals


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate lane detection on DETRAC scenes")
    parser.add_argument('--scene', default=None,
                        help="Run one or more comma-separated scenes. "
                             "If omitted, all GT JSONs in density/ are processed.")
    parser.add_argument('--arch', default=None,
                        help="Run one or more comma-separated architectures "
                             "(e.g. STRIDE_R_POINT,STRIDE_R_SWEPT,STRIDE_R)")
    parser.add_argument('--keep-video', action='store_true',
                        help="Don't delete the temp video after processing")
    parser.add_argument('--skip-existing', action='store_true',
                        help="Reuse an existing evaluation.json when present")
    args = parser.parse_args()

    # Determine architectures to run
    if args.arch:
        arch_list = [
            value.strip().upper()
            for value in args.arch.split(',')
            if value.strip()
        ]
        unknown = [value for value in arch_list if value not in ARCHITECTURES]
        if unknown:
            print(f"ERROR: Unknown architecture(s): {unknown}")
            print(f"Available: {list(ARCHITECTURES.keys())}")
            sys.exit(1)
    else:
        arch_list = list(ARCHITECTURES.keys())

    # Discover scenes: an explicit comma-separated subset or all GT JSONs.
    if args.scene:
        scenes = [
            value.strip()
            for value in args.scene.split(",")
            if value.strip()
        ]
    else:
        gt_files = sorted(glob.glob(os.path.join(GT_DIR, "*.json")))
        scenes = [os.path.splitext(os.path.basename(f))[0] for f in gt_files]
        if not scenes:
            print(f"ERROR: No ground truth JSON files found in {DENSITY_DIR}")
            sys.exit(1)

    print(f"\n{'#'*70}")
    print(f"  BATCH EVALUATION")
    print(f"  Scenes to process: {len(scenes)}")
    print(f"  Architectures:     {arch_list}")
    print(f"  GT folder:         {GT_DIR}")
    print(f"  Results folder:    {RESULTS_DIR}")
    print(f"{'#'*70}")
    for i, s in enumerate(scenes, 1):
        print(f"    {i}. {s}")

    # Process each scene
    all_scene_results = {}
    for scene in scenes:
        evals = evaluate_scene(
            scene,
            arch_list,
            keep_video=args.keep_video,
            skip_existing=args.skip_existing,
        )
        if evals:
            all_scene_results[scene] = evals

    # Grand summary across all scenes
    if all_scene_results:
        print(f"\n\n{'#'*70}")
        print(f"  GRAND SUMMARY -- {len(all_scene_results)} scene(s) evaluated")
        print(f"{'#'*70}")
        for scene, evals in all_scene_results.items():
            best = min(evals, key=lambda e: e['mean_direction_error_deg'])
            print(f"  {scene}: best={best['architecture']}  "
                  f"DirErr={best['mean_direction_error_deg']}  "
                  f"IoU={best['mean_region_iou']}")

        # Save grand summary
        grand_summary = {
            'timestamp': datetime.now().isoformat(),
            'scenes_evaluated': list(all_scene_results.keys()),
            'per_scene_best': {
                scene: min(evals, key=lambda e: e['mean_direction_error_deg'])['architecture']
                for scene, evals in all_scene_results.items()
            },
        }
        os.makedirs(RESULTS_DIR, exist_ok=True)
        grand_path = os.path.join(RESULTS_DIR, 'grand_summary.json')
        with open(grand_path, 'w') as f:
            json.dump(grand_summary, f, indent=2, default=str)
        print(f"\n  Grand summary saved: {grand_path}")

    print(f"\n{'#'*70}")
    print(f"  ALL DONE")
    print(f"{'#'*70}")


if __name__ == "__main__":
    main()
