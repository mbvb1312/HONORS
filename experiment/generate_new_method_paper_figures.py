"""Regenerate journal figures from the complete STRIDE N1+N2 pipeline.

The script intentionally keeps the representative MVI_40192 scene and the
legacy figure filenames used by the submitted manuscript.  Every generated
method-dependent image, however, is derived from STRIDERPurityDetector rather
than copied from the historical STRIDE output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
ARCHITECTURES = ROOT / "architectures"
FRAMES_ROOT = ROOT.parent / "archive (1)" / "DETRAC-Images" / "DETRAC-Images"
sys.path.insert(0, str(ARCHITECTURES))

from STRIDE_R import STRIDERPurityDetector  # noqa: E402


COLORS = [
    (40, 210, 60),
    (235, 125, 35),
    (45, 95, 235),
    (210, 45, 190),
    (35, 205, 215),
    (205, 205, 40),
]


def outlined_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def build_video(frames_dir: Path, video_path: Path) -> None:
    frame_paths = sorted(frames_dir.glob("img*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {frames_dir}")

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Cannot read {frame_paths[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        25.0,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create temporary video {video_path}")

    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise RuntimeError(f"Cannot read {frame_path}")
        writer.write(frame)
    writer.release()


def normalize_map(values: np.ndarray, support: np.ndarray | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if support is not None:
        positive = array[np.asarray(support, dtype=bool)]
    else:
        positive = array[array > 0]
    if positive.size == 0:
        return np.zeros_like(array, dtype=np.uint8)
    upper = float(np.percentile(positive, 99.0))
    if upper <= 0:
        upper = float(array.max())
    return (np.clip(array / max(upper, 1e-8), 0, 1) * 255).astype(np.uint8)


def final_region_mask(detector: STRIDERPurityDetector) -> np.ndarray:
    mask = np.zeros((detector.H, detector.W), dtype=np.uint8)
    for region_mask in detector._lane_masks.values():
        mask[np.asarray(region_mask, dtype=bool)] = 1
    return mask


def evidence_images(
    detector: STRIDERPurityDetector,
    results: dict,
    output_dir: Path,
) -> None:
    frame = detector.last_frame.copy()
    region_mask = final_region_mask(detector)

    support_values = normalize_map(detector._density_smooth)
    heatmap = cv2.applyColorMap(support_values, cv2.COLORMAP_TURBO)
    heatmap[support_values == 0] = 0
    cv2.imwrite(str(output_dir / "heatmap.png"), heatmap)

    concentration_values = normalize_map(detector._coherence_map, region_mask)
    concentration = cv2.applyColorMap(concentration_values, cv2.COLORMAP_INFERNO)
    concentration[region_mask == 0] = 0
    cv2.imwrite(str(output_dir / "coherence_map.png"), concentration)

    candidate_overlay = np.zeros_like(frame)
    candidate_overlay[region_mask.astype(bool)] = (40, 210, 230)
    joint = cv2.addWeighted(frame, 0.68, candidate_overlay, 0.32, 0)
    outlined_text(
        joint,
        "STRIDE - N1+N2 CANDIDATE SUPPORT",
        (12, 38),
        0.88,
        (0, 255, 255),
        2,
    )
    cv2.imwrite(str(output_dir / "joint_mask.png"), joint)

    direction = frame.copy()
    step = max(24, int(round(min(detector.W, detector.H) / 18)))
    arrow_length = max(13, int(round(step * 0.72)))
    for y in range(step // 2, detector.H, step):
        for x in range(step // 2, detector.W, step):
            if not region_mask[y, x]:
                continue
            dx = float(detector._avg_dx[y, x])
            dy = float(detector._avg_dy[y, x])
            magnitude = float(np.hypot(dx, dy))
            if magnitude < 0.20:
                continue
            endpoint = (
                int(round(x + arrow_length * dx / magnitude)),
                int(round(y + arrow_length * dy / magnitude)),
            )
            cv2.arrowedLine(
                direction,
                (x, y),
                endpoint,
                (30, 235, 65),
                1,
                cv2.LINE_AA,
                tipLength=0.32,
            )
    outlined_text(
        direction,
        "STRIDE - N1+N2 DIRECTION FIELD",
        (12, 38),
        0.88,
        (0, 255, 255),
        2,
    )
    cv2.imwrite(str(output_dir / "direction_field.png"), direction)

    region_overlay = np.zeros_like(frame)
    for region in results.get("lanes", []):
        region_id = int(region["lane_id"])
        mask = detector._lane_masks.get(region_id)
        if mask is None:
            continue
        region_overlay[np.asarray(mask, dtype=bool)] = COLORS[region_id % len(COLORS)]
    regions = cv2.addWeighted(frame, 0.58, region_overlay, 0.42, 0)
    outlined_text(
        regions,
        "STRIDE - N1+N2 ROAD-USE REGIONS",
        (12, 38),
        0.86,
        (0, 255, 255),
        2,
    )
    for region in results.get("lanes", []):
        region_id = int(region["lane_id"])
        cx, cy = (int(round(value)) for value in region["centroid"])
        outlined_text(
            regions,
            f"Region {region_id + 1}",
            (max(10, cx - 70), max(65, cy)),
            0.70,
            (255, 255, 255),
            2,
        )
    cv2.imwrite(str(output_dir / "lane_regions.png"), regions)

    combined = cv2.addWeighted(frame, 0.58, region_overlay, 0.42, 0)
    arrow_length = max(34, int(round(detector.diag * 0.085)))
    for region in results.get("lanes", []):
        region_id = int(region["lane_id"])
        cx, cy = (int(round(value)) for value in region["centroid"])
        dx, dy = (float(value) for value in region["direction_vector"])
        endpoint = (
            int(round(cx + arrow_length * dx)),
            int(round(cy + arrow_length * dy)),
        )
        color = COLORS[region_id % len(COLORS)]
        cv2.arrowedLine(
            combined,
            (cx, cy),
            endpoint,
            color,
            5,
            cv2.LINE_AA,
            tipLength=0.25,
        )
        outlined_text(
            combined,
            f"{region['direction_angle']:.0f} deg",
            (max(10, cx - 42), max(70, cy - 26)),
            0.68,
            (255, 255, 255),
            2,
        )
    outlined_text(
        combined,
        "STRIDE - COMPLETE N1+N2 OUTPUT",
        (12, 38),
        0.82,
        (0, 255, 255),
        2,
    )
    cv2.imwrite(str(output_dir / "combined_output.png"), combined)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="MVI_40192")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    frames_dir = FRAMES_ROOT / args.scene
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="stride_new_figures_") as temp_dir:
        video_path = Path(temp_dir) / f"_temp_{args.scene}.mp4"
        build_video(frames_dir, video_path)
        detector = STRIDERPurityDetector(str(video_path))
        results = detector.process()
        evidence_images(detector, results, args.output_dir)

    source_evaluation_path = (
        ROOT / "results" / args.scene / "STRIDE_R_PURITY" / "evaluation.json"
    )
    with source_evaluation_path.open("r", encoding="utf-8") as handle:
        evaluation = json.load(handle)

    image_names = [
        "heatmap.png",
        "coherence_map.png",
        "joint_mask.png",
        "direction_field.png",
        "lane_regions.png",
        "combined_output.png",
    ]
    manifest = {
        "scene": args.scene,
        "architecture": "complete N1+N2 (STRIDE_R_PURITY implementation)",
        "source_evaluation": str(source_evaluation_path),
        "predicted_region_count": int(results["lane_count"]),
        "mean_region_iou_recall_aware": evaluation[
            "mean_region_iou_recall_aware"
        ],
        "mean_direction_error_directed_deg": evaluation[
            "mean_direction_error_directed_deg"
        ],
        "images": {
            name: sha256(args.output_dir / name) for name in image_names
        },
    }
    with (args.output_dir / "figure_generation_manifest.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
