"""Build reproducible evidence tables for the IJIT major revision.

The script only reads frozen per-scene outputs and official UA-DETRAC
metadata. It does not rerun vehicle detection or alter the proposed method.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np

from analyze_stride_r_study import corrected_record


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GROUND_TRUTH = ROOT / "ground_truth"
XML_ROOTS = [
    ROOT.parent
    / "archive (1)"
    / "DETRAC-Train-Annotations-XML"
    / "DETRAC-Train-Annotations-XML",
    ROOT.parent
    / "archive (1)"
    / "DETRAC-Test-Annotations-XML"
    / "DETRAC-Test-Annotations-XML",
]
OUTPUT_JSON = RESULTS / "journal_revision_evidence.json"
OUTPUT_MD = RESULTS / "journal_revision_evidence.md"
OUTPUT_FIGURE = RESULTS / "journal_factorial_ablation.png"

CONFIGURATIONS = {
    "STRIDE_R_POINT": "Narrow 0.16w",
    "STRIDE_R_POINT_PURITY": "Narrow + purity",
    "STRIDE_R_SWEPT": "Wide 0.65w",
    "STRIDE_R_PURITY": "Wide + purity",
}
METRICS = [
    "recall_aware_iou",
    "region_f1",
    "lane_count_error",
    "directed_direction_coverage",
    "direction_error_directed_deg",
]


def finite_values(records: list[dict], key: str) -> np.ndarray:
    values = []
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        value = float(value)
        if math.isfinite(value):
            values.append(value)
    return np.asarray(values, dtype=np.float64)


def bootstrap_mean_ci(
    values: np.ndarray, *, iterations: int = 10_000, seed: int = 20260812
) -> list[float] | None:
    if values.size == 0:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, values.size), replace=True)
    means = samples.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def metric_summary(records: list[dict], key: str) -> dict:
    values = finite_values(records, key)
    return {
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else None,
        "bootstrap_95_ci": bootstrap_mean_ci(values),
    }


def paired_contrast(
    by_architecture: dict[str, list[dict]], left: str, right: str, metric: str
) -> dict:
    left_rows = {row["scene"]: row for row in by_architecture[left]}
    right_rows = {row["scene"]: row for row in by_architecture[right]}
    scenes = sorted(set(left_rows) & set(right_rows))
    differences = []
    for scene in scenes:
        left_value = left_rows[scene].get(metric)
        right_value = right_rows[scene].get(metric)
        if left_value is None or right_value is None:
            continue
        difference = float(right_value) - float(left_value)
        if math.isfinite(difference):
            differences.append(difference)
    values = np.asarray(differences, dtype=np.float64)
    return {
        "n": int(values.size),
        "mean_difference": float(values.mean()) if values.size else None,
        "bootstrap_95_ci": bootstrap_mean_ci(values),
    }


def load_records() -> dict[str, list[dict]]:
    by_architecture: dict[str, list[dict]] = defaultdict(list)
    scenes = sorted(path.stem for path in GROUND_TRUTH.glob("*.json"))
    for scene in scenes:
        for architecture in CONFIGURATIONS:
            path = RESULTS / scene / architecture / "evaluation.json"
            if not path.is_file():
                continue
            evaluation = json.loads(path.read_text(encoding="utf-8"))
            by_architecture[architecture].append(
                corrected_record(scene, architecture, evaluation)
            )
    return dict(by_architecture)


def scene_weather(scene: str) -> str:
    path = next(
        (root / f"{scene}.xml" for root in XML_ROOTS if (root / f"{scene}.xml").is_file()),
        None,
    )
    if path is None:
        return "unknown"
    root = ET.parse(path).getroot()
    node = root.find("sequence_attribute")
    if node is None:
        return "unknown"
    return str(node.attrib.get("sence_weather", "unknown")).strip().lower()


def weather_analysis(primary_records: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in primary_records:
        grouped[scene_weather(record["scene"])].append(record)
    return {
        weather: {
            "scenes": len(records),
            **{metric: metric_summary(records, metric) for metric in METRICS},
        }
        for weather, records in sorted(grouped.items())
    }


def runtime_pilot() -> dict:
    rows = []
    base = RESULTS / "detector_resolution_pilot_purity"
    for path in sorted(base.glob("*/*detres075/STRIDE_R_PURITY/evaluation.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        frames = int((payload.get("video_info") or {}).get("total_frames", 0))
        detector = float(payload.get("detector_seconds") or 0.0)
        post = float((payload.get("runtime") or {}).get("end_to_end_seconds") or 0.0)
        total = detector + post
        rows.append(
            {
                "scene": payload.get("source_scene", path.parts[-4]),
                "frames": frames,
                "resolution": "720x405",
                "detector_seconds": detector,
                "post_detection_seconds": post,
                "total_seconds": total,
                "end_to_end_fps": frames / total if total else None,
            }
        )
    return {
        "scope": "Three-scene fresh-detector pilot at 0.75x input scale",
        "rows": rows,
        "mean_detector_seconds": float(np.mean([row["detector_seconds"] for row in rows]))
        if rows
        else None,
        "mean_post_detection_seconds": float(
            np.mean([row["post_detection_seconds"] for row in rows])
        )
        if rows
        else None,
        "aggregate_end_to_end_fps": (
            sum(row["frames"] for row in rows)
            / sum(row["total_seconds"] for row in rows)
            if rows
            else None
        ),
    }


def factorial_analysis(by_architecture: dict[str, list[dict]]) -> dict:
    summaries = {
        architecture: {
            "label": CONFIGURATIONS[architecture],
            "scenes": len(by_architecture.get(architecture, [])),
            **{
                metric: metric_summary(by_architecture.get(architecture, []), metric)
                for metric in METRICS
            },
        }
        for architecture in CONFIGURATIONS
    }
    contrasts = {}
    contrast_pairs = {
        "N1_without_N2": ("STRIDE_R_POINT", "STRIDE_R_SWEPT"),
        "N1_with_N2": ("STRIDE_R_POINT_PURITY", "STRIDE_R_PURITY"),
        "N2_without_N1": ("STRIDE_R_POINT", "STRIDE_R_POINT_PURITY"),
        "N2_with_N1": ("STRIDE_R_SWEPT", "STRIDE_R_PURITY"),
    }
    for name, (left, right) in contrast_pairs.items():
        contrasts[name] = {
            metric: paired_contrast(by_architecture, left, right, metric)
            for metric in ["recall_aware_iou", "region_f1", "lane_count_error"]
        }
    return {"configurations": summaries, "paired_contrasts": contrasts}


def draw_factorial_figure(factorial: dict) -> None:
    labels = [CONFIGURATIONS[key] for key in CONFIGURATIONS]
    metric_keys = ["recall_aware_iou", "region_f1", "lane_count_error"]
    metric_summaries = {
        metric: [factorial["configurations"][key][metric] for key in CONFIGURATIONS]
        for metric in metric_keys
    }
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.25), constrained_layout=True)
    colors = ["#9a9a9a", "#4c78a8", "#59a14f", "#d94f4f"]
    hatches = ["", "///", "\\\\", "xx"]
    panels = [
        (axes[0], "recall_aware_iou", "Recall-aware IoU", (0, 0.72)),
        (axes[1], "region_f1", "Region F1@0.05", (0, 1.00)),
        (axes[2], "lane_count_error", "Region-count MAE", (0, 5.1)),
    ]
    for axis, metric, title, ylim in panels:
        summaries = metric_summaries[metric]
        values = [item["mean"] for item in summaries]
        lower = [value - item["bootstrap_95_ci"][0] for value, item in zip(values, summaries)]
        upper = [item["bootstrap_95_ci"][1] - value for value, item in zip(values, summaries)]
        bars = axis.bar(
            x,
            values,
            yerr=np.asarray([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#222222"},
            color=colors,
            edgecolor="#262626",
            linewidth=0.6,
            width=0.7,
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        axis.set_title(title, fontsize=10, fontweight="bold")
        axis.set_xticks(x, labels, rotation=18, ha="right", fontsize=8)
        axis.set_ylim(*ylim)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        for bar, value, error in zip(bars, values, upper):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + error + (ylim[1] * 0.018),
                f"{value:.3f}" if title != "Region-count MAE" else f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.savefig(OUTPUT_FIGURE, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_markdown(report: dict) -> str:
    lines = [
        "# IJIT Major-Revision Evidence",
        "",
        "## Factorial component isolation",
        "",
        "| Configuration | N | Recall-IoU | Region F1 | Count MAE | Directed coverage | Directed error |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in CONFIGURATIONS.items():
        row = report["factorial"]["configurations"][key]
        lines.append(
            f"| {label} | {row['scenes']} | "
            f"{row['recall_aware_iou']['mean']:.3f} | "
            f"{row['region_f1']['mean']:.3f} | "
            f"{row['lane_count_error']['mean']:.2f} | "
            f"{row['directed_direction_coverage']['mean']:.3f} | "
            f"{row['direction_error_directed_deg']['mean']:.2f} deg |"
        )
    lines.extend(
        [
            "",
            "## Official weather groups",
            "",
            "| Weather | N | Recall-IoU | Region F1 | Count MAE | Directed coverage | Directed error |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for weather, row in report["weather"].items():
        lines.append(
            f"| {weather} | {row['scenes']} | "
            f"{row['recall_aware_iou']['mean']:.3f} | "
            f"{row['region_f1']['mean']:.3f} | "
            f"{row['lane_count_error']['mean']:.2f} | "
            f"{row['directed_direction_coverage']['mean']:.3f} | "
            f"{row['direction_error_directed_deg']['mean']:.2f} deg |"
        )
    runtime = report["runtime_pilot"]
    lines.extend(
        [
            "",
            "## Fresh-detector runtime pilot",
            "",
            "| Scene | Frames | Resolution | Detector s | Post s | Total s | End-to-end FPS |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in runtime["rows"]:
        lines.append(
            f"| {row['scene']} | {row['frames']} | {row['resolution']} | "
            f"{row['detector_seconds']:.2f} | {row['post_detection_seconds']:.2f} | "
            f"{row['total_seconds']:.2f} | {row['end_to_end_fps']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Aggregate end-to-end throughput: {runtime['aggregate_end_to_end_fps']:.1f} FPS.",
            "",
            "All means use scenes as the experimental unit. Direction error is conditional on a matched high-confidence directed reference; directed coverage is reported separately.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    records = load_records()
    missing = {
        architecture: 47 - len(records.get(architecture, []))
        for architecture in CONFIGURATIONS
    }
    if any(missing.values()):
        raise RuntimeError(f"Incomplete 47-scene factorial evidence: {missing}")
    factorial = factorial_analysis(records)
    primary = records["STRIDE_R_PURITY"]
    report = {
        "scene_count": 47,
        "experimental_unit": "scene",
        "factorial": factorial,
        "weather": weather_analysis(primary),
        "runtime_pilot": runtime_pilot(),
    }
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUTPUT_MD.write_text(make_markdown(report), encoding="utf-8")
    draw_factorial_figure(factorial)
    print(OUTPUT_JSON)
    print(OUTPUT_MD)
    print(OUTPUT_FIGURE)


if __name__ == "__main__":
    main()
