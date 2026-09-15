"""
Analyze the STRIDE-R full-dataset and ablation study.

The script recalculates recall-aware metrics from stored lane matches so older
STRIDE evaluations can be compared without treating missed GT lanes as if they
did not exist. It reports assumptions, confidence intervals, effect sizes,
failure cases, reliability behaviour, and available scalability evidence.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import glob
import gzip
import json
import math
import os

import numpy as np
from scipy import stats


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
GT_DIR = os.path.join(SCRIPT_DIR, "ground_truth")
FRAME_ROOT = os.environ.get(
    "STRIDE_DETRAC_ROOT",
    os.path.abspath(
        os.path.join(SCRIPT_DIR, "..", "data", "UA-DETRAC", "DETRAC-Images")
    ),
)
CACHE_DIR = os.path.join(SCRIPT_DIR, "detection_cache")
DERIVED_DIRECTION_DIR = os.path.join(SCRIPT_DIR, "derived_directions")

ARCHITECTURES = [
    "STRIDE",
    "STRIDE_CFPT",
    "STRIDE_DCCS",
    "STRIDE_R_POINT",
    "STRIDE_R_SWEPT",
    "STRIDE_R_PURITY",
    "STRIDE_R",
]
COMPARISONS = [
    (
        "STRIDE",
        "STRIDE_CFPT",
        "recall_aware_iou",
        "legacy STRIDE -> stabilized STRIDE-CFPT (recall-aware IoU)",
    ),
    (
        "STRIDE_R_POINT",
        "STRIDE_R_SWEPT",
        "recall_aware_iou",
        "point -> swept support (recall-aware IoU)",
    ),
    (
        "STRIDE_R_SWEPT",
        "STRIDE_R_PURITY",
        "region_f1",
        "swept -> purity (region F1)",
    ),
    (
        "STRIDE_R_SWEPT",
        "STRIDE_R_PURITY",
        "direction_error_directed_deg",
        "swept -> purity (conditional directed error, deg)",
    ),
    (
        "STRIDE_R_SWEPT",
        "STRIDE_R_PURITY",
        "lane_count_error",
        "swept -> purity (lane-count absolute error)",
    ),
    (
        "STRIDE_R_PURITY",
        "STRIDE_R",
        "direction_error_directed_deg",
        "purity -> CFPT persistence (conditional directed error, deg)",
    ),
    (
        "STRIDE_R_PURITY",
        "STRIDE_R",
        "directed_direction_coverage",
        "purity -> CFPT persistence (directed coverage)",
    ),
    (
        "STRIDE_R_PURITY",
        "STRIDE_R",
        "recall_aware_iou",
        "purity -> CFPT persistence (recall-aware IoU)",
    ),
    (
        "STRIDE_CFPT",
        "STRIDE_DCCS",
        "lane_count_error",
        "exploratory continuity stitching (lane-count absolute error)",
    ),
    (
        "STRIDE_CFPT",
        "STRIDE_DCCS",
        "recall_aware_iou",
        "exploratory continuity stitching (recall-aware IoU)",
    ),
]
MIN_MATCH_IOU = 0.05
RNG = np.random.default_rng(20260728)


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def ground_truth_counts(scene):
    path = os.path.join(GT_DIR, f"{scene}.json")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    lane_count = 0
    direction_ids = set()
    for shape in data.get("shapes", []):
        label = shape.get("label", "").strip().lower()
        digits = "".join(character for character in label if character.isdigit())
        if not digits:
            continue
        if label.startswith("lane"):
            lane_count += 1
        elif "direction" in label and "vector" in label:
            direction_ids.add(int(digits))
    directed_angles = {}
    derived_path = os.path.join(
        DERIVED_DIRECTION_DIR, f"{scene}.json"
    )
    if os.path.isfile(derived_path):
        with open(derived_path, "r", encoding="utf-8") as handle:
            derived = json.load(handle)
        for lane_id, lane in derived.get("lanes", {}).items():
            angle = finite(lane.get("angle_deg"))
            support = int(lane.get("track_segments", 0) or 0)
            resultant = finite(lane.get("resultant_length"))
            if (
                angle is not None
                and support >= 3
                and resultant is not None
                and resultant >= 0.80
            ):
                directed_angles[int(lane_id)] = angle
    return {
        "lanes": lane_count,
        "directions": len(direction_ids),
        "directed_angles": directed_angles,
        "width": int(data.get("imageWidth", 0) or 0),
        "height": int(data.get("imageHeight", 0) or 0),
    }


def detection_cache_stats(scene):
    matches = glob.glob(os.path.join(CACHE_DIR, f"{scene}_*.json.gz"))
    if not matches:
        return {}
    try:
        with gzip.open(matches[0], "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        counts = [len(frame) for frame in payload.get("detections", [])]
        return {
            "mean_detections_per_processed_frame": (
                float(np.mean(counts)) if counts else 0.0
            ),
            "max_detections_per_processed_frame": max(counts) if counts else 0,
            "processed_detection_frames": len(counts),
        }
    except (OSError, ValueError, TypeError):
        return {}


def corrected_record(scene, architecture, evaluation):
    gt = ground_truth_counts(scene)
    matches = [
        match
        for match in evaluation.get("lane_matches", [])
        if float(match.get("region_iou", 0.0) or 0.0) >= MIN_MATCH_IOU
    ]
    ious = np.asarray(
        [float(match.get("region_iou", 0.0) or 0.0) for match in matches],
        dtype=np.float64,
    )
    direction_errors = []
    directed_errors = []
    for match in matches:
        undirected = match.get(
            "direction_error_undirected_deg",
            match.get("direction_error_deg"),
        )
        directed_gt = gt["directed_angles"].get(
            int(match.get("gt_lane_id", -1))
        )
        predicted_angle = finite(match.get("predicted_angle_deg"))
        directed = (
            abs(
                (predicted_angle - directed_gt + 180.0) % 360.0 - 180.0
            )
            if predicted_angle is not None and directed_gt is not None
            else None
        )
        if finite(undirected) is not None:
            direction_errors.append(float(undirected))
        if finite(directed) is not None:
            directed_errors.append(float(directed))

    n_gt = gt["lanes"]
    n_pred = int(evaluation.get("predicted_lane_count", 0) or 0)
    matched = len(matches)
    iou_sum = float(ious.sum())
    region_precision = matched / n_pred if n_pred else 0.0
    region_recall = matched / n_gt if n_gt else 0.0
    region_f1 = (
        2 * region_precision * region_recall
        / (region_precision + region_recall)
        if region_precision + region_recall
        else 0.0
    )

    frame_dir = os.path.join(FRAME_ROOT, scene)
    frame_count = len(glob.glob(os.path.join(frame_dir, "*.jpg")))
    runtime = evaluation.get("runtime") or {}
    traffic = evaluation.get("traffic_evidence") or detection_cache_stats(scene)
    reliability = evaluation.get("reliability") or {}

    return {
        "scene": scene,
        "architecture": architecture,
        "gt_lane_count": n_gt,
        "gt_direction_count": gt["directions"],
        "gt_directed_direction_count": len(gt["directed_angles"]),
        "predicted_lane_count": n_pred,
        "matched_lane_count": matched,
        "lane_count_error": abs(n_pred - n_gt),
        "region_precision": region_precision,
        "region_recall": region_recall,
        "region_f1": region_f1,
        "recall_aware_iou": iou_sum / n_gt if n_gt else 0.0,
        "precision_aware_iou": iou_sum / n_pred if n_pred else 0.0,
        "symmetric_iou": iou_sum / max(n_gt, n_pred)
        if max(n_gt, n_pred)
        else 0.0,
        "matched_iou": float(ious.mean()) if ious.size else 0.0,
        "direction_coverage": (
            len(direction_errors) / gt["directions"]
            if gt["directions"] else 0.0
        ),
        "directed_direction_coverage": (
            len(directed_errors) / len(gt["directed_angles"])
            if gt["directed_angles"] else 0.0
        ),
        "direction_error_undirected_deg": (
            float(np.mean(direction_errors)) if direction_errors else None
        ),
        "direction_error_directed_deg": (
            float(np.mean(directed_errors)) if directed_errors else None
        ),
        "global_confidence": finite(evaluation.get("global_confidence")),
        "abstain": bool(evaluation.get("abstain", False)),
        "reliability_status": reliability.get("status"),
        "reliability_score": finite(reliability.get("score")),
        "frames": frame_count,
        "duration_seconds": frame_count / 25.0,
        "width": gt["width"],
        "height": gt["height"],
        "mean_detections_per_frame": finite(
            traffic.get("mean_detections_per_processed_frame")
        ),
        "max_detections_per_frame": finite(
            traffic.get("max_detections_per_processed_frame")
        ),
        "runtime_seconds": finite(runtime.get("end_to_end_seconds")),
        "processed_fps": finite(runtime.get("processed_fps")),
        "cache_hit": runtime.get("detection_cache_hit"),
    }


def bootstrap_mean_ci(values, iterations=10000):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    samples = RNG.choice(values, size=(iterations, values.size), replace=True)
    means = samples.mean(axis=1)
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def summarize_metric(records, key):
    values = np.asarray(
        [record[key] for record in records if finite(record.get(key)) is not None],
        dtype=np.float64,
    )
    if values.size == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "bootstrap_95_ci": [None, None],
        }
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "bootstrap_95_ci": bootstrap_mean_ci(values),
    }


def paired_analysis(records_by_arch, left, right, metric):
    left_by_scene = {record["scene"]: record for record in records_by_arch[left]}
    right_by_scene = {record["scene"]: record for record in records_by_arch[right]}
    scenes = sorted(set(left_by_scene) & set(right_by_scene))
    pairs = [
        (
            finite(left_by_scene[scene].get(metric)),
            finite(right_by_scene[scene].get(metric)),
        )
        for scene in scenes
    ]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return {"n": 0}

    left_values = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    right_values = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    differences = right_values - left_values
    n = differences.size
    difference_std = differences.std(ddof=1) if n > 1 else 0.0
    cohen_dz = (
        float(differences.mean() / difference_std)
        if difference_std > 0 else None
    )
    shapiro_p = (
        finite(stats.shapiro(differences).pvalue)
        if 3 <= n <= 5000 and np.ptp(differences) > 1e-12
        else None
    )
    ttest_p = (
        finite(stats.ttest_rel(right_values, left_values).pvalue)
        if n > 1 and difference_std > 0
        else None
    )
    nonzero = differences[np.abs(differences) > 1e-12]
    if nonzero.size:
        wilcoxon = stats.wilcoxon(nonzero, zero_method="wilcox")
        ranks = stats.rankdata(np.abs(nonzero))
        positive = float(ranks[nonzero > 0].sum())
        negative = float(ranks[nonzero < 0].sum())
        rank_biserial = (positive - negative) / (positive + negative)
        wilcoxon_p = float(wilcoxon.pvalue)
    else:
        rank_biserial = 0.0
        wilcoxon_p = 1.0

    return {
        "n": int(n),
        "nonzero_difference_count": int(nonzero.size),
        "left_mean": float(left_values.mean()),
        "right_mean": float(right_values.mean()),
        "mean_paired_difference_right_minus_left": float(differences.mean()),
        "median_paired_difference": float(np.median(differences)),
        "bootstrap_95_ci_difference": bootstrap_mean_ci(differences),
        "shapiro_wilk_p_for_differences": shapiro_p,
        "paired_t_test_p": ttest_p,
        "wilcoxon_signed_rank_p": wilcoxon_p,
        "cohen_dz": cohen_dz,
        "rank_biserial_correlation": float(rank_biserial),
    }


def add_holm_adjusted_p_values(comparisons, source_key, output_key):
    valid = [
        (name, comparison.get(source_key))
        for name, comparison in comparisons.items()
        if finite(comparison.get(source_key)) is not None
    ]
    ordered = sorted(valid, key=lambda item: item[1])
    running_maximum = 0.0
    adjusted = {}
    count = len(ordered)
    for index, (name, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - index) * p_value)
        running_maximum = max(running_maximum, candidate)
        adjusted[name] = running_maximum
    for name, comparison in comparisons.items():
        comparison[output_key] = adjusted.get(name)


def spearman(records, x_key, y_key):
    pairs = [
        (finite(record.get(x_key)), finite(record.get(y_key)))
        for record in records
    ]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if len(pairs) < 3:
        return {"n": len(pairs), "rho": None, "p": None}
    x = [pair[0] for pair in pairs]
    y = [pair[1] for pair in pairs]
    result = stats.spearmanr(x, y)
    return {
        "n": len(pairs),
        "rho": finite(result.statistic),
        "p": finite(result.pvalue),
    }


def reliability_analysis(records):
    scored = [
        record for record in records
        if record["reliability_score"] is not None
    ]
    def is_severe(record):
        return (
            record["recall_aware_iou"] < 0.25
            or record["directed_direction_coverage"] < 0.50
            or (
                record["direction_error_directed_deg"] is not None
                and record["direction_error_directed_deg"] > 20.0
            )
        )

    accepted = [record for record in scored if not record["abstain"]]
    severe = [record for record in scored if is_severe(record)]
    rejected_severe = [
        record for record in severe if record["abstain"]
    ]

    def mean(records_to_score, key):
        values = [
            finite(record.get(key)) for record in records_to_score
        ]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    operating_points = []
    for threshold in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        retained = [
            record
            for record in scored
            if record["reliability_score"] >= threshold
        ]
        rejected_failures = [
            record
            for record in severe
            if record["reliability_score"] < threshold
        ]
        operating_points.append(
            {
                "threshold": threshold,
                "accepted_scene_count": len(retained),
                "coverage": (
                    len(retained) / len(scored) if scored else None
                ),
                "mean_error": (
                    float(
                        np.mean(
                            [
                                1 - record["recall_aware_iou"]
                                for record in retained
                            ]
                        )
                    )
                    if retained
                    else None
                ),
                "severe_failure_rejection_rate": (
                    len(rejected_failures) / len(severe)
                    if severe
                    else None
                ),
            }
        )

    ordered = sorted(
        scored,
        key=lambda record: record["reliability_score"],
        reverse=True,
    )
    cumulative_risks = [
        float(
            np.mean(
                [
                    1 - record["recall_aware_iou"]
                    for record in ordered[:count]
                ]
            )
        )
        for count in range(1, len(ordered) + 1)
    ]
    severe_scores = [
        record["reliability_score"] for record in severe
    ]
    nonsevere_scores = [
        record["reliability_score"]
        for record in scored
        if not is_severe(record)
    ]
    severe_failure_auroc = None
    if severe_scores and nonsevere_scores:
        statistic = stats.mannwhitneyu(
            nonsevere_scores,
            severe_scores,
            alternative="two-sided",
        ).statistic
        severe_failure_auroc = float(
            statistic / (len(nonsevere_scores) * len(severe_scores))
        )

    return {
        "n": len(scored),
        "accepted_scene_count": len(accepted),
        "coverage": len(accepted) / len(scored) if scored else None,
        "all_scene_mean_error": (
            float(np.mean([1 - record["recall_aware_iou"] for record in scored]))
            if scored else None
        ),
        "accepted_scene_mean_error": (
            float(np.mean([1 - record["recall_aware_iou"] for record in accepted]))
            if accepted else None
        ),
        "all_scene_direction_error": mean(
            scored, "direction_error_directed_deg"
        ),
        "accepted_scene_direction_error": mean(
            accepted, "direction_error_directed_deg"
        ),
        "all_scene_direction_coverage": mean(
            scored, "directed_direction_coverage"
        ),
        "accepted_scene_direction_coverage": mean(
            accepted, "directed_direction_coverage"
        ),
        "severe_failure_definition": (
            "IoU < 0.25 or directed coverage < 0.50 or "
            "official-track directed error > 20 degrees"
        ),
        "severe_failure_count": len(severe),
        "rejected_severe_failure_count": len(rejected_severe),
        "severe_failure_rejection_rate": (
            len(rejected_severe) / len(severe)
            if severe else None
        ),
        "confidence_iou_spearman": spearman(
            scored, "reliability_score", "recall_aware_iou"
        ),
        "severe_failure_auroc": severe_failure_auroc,
        "discrete_aurc": (
            float(np.mean(cumulative_risks))
            if cumulative_risks
            else None
        ),
        "operating_points": operating_points,
    }


def format_number(value, digits=4):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def format_p(value):
    if value is None:
        return "N/A"
    if value < 0.0001:
        return f"{value:.3e}"
    return f"{value:.6f}"


def create_markdown(report):
    lines = [
        "# STRIDE-R Study Report",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "## Coverage",
        "",
        "| Architecture | Scenes | Recall-aware IoU | Region F1 | "
        "Axis cov. | Axis err. | Directed cov. | Directed err. | "
        "Lane-count MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for architecture in ARCHITECTURES:
        summary = report["architectures"].get(architecture)
        if not summary:
            continue
        lines.append(
            f"| {architecture} | {summary['scene_count']} | "
            f"{format_number(summary['recall_aware_iou']['mean'])} | "
            f"{format_number(summary['region_f1']['mean'])} | "
            f"{format_number(summary['direction_coverage']['mean'])} | "
            f"{format_number(summary['direction_error_undirected_deg']['mean'], 2)} | "
            f"{format_number(summary['directed_direction_coverage']['mean'])} | "
            f"{format_number(summary['direction_error_directed_deg']['mean'], 2)} | "
            f"{format_number(summary['lane_count_error']['mean'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Statistical Assumptions",
            "",
            "- Scenes are the independent experimental units.",
            "- Comparisons are paired only where both methods have results.",
            "- Recall-aware IoU assigns zero to unmatched ground-truth lanes.",
            "- Direction error is conditional on a matched prediction; "
            "direction coverage is reported separately to expose abstention "
            "or missed lanes.",
            "- Bootstrap intervals do not assume normally distributed scores.",
            "- Shapiro-Wilk tests assess normality of paired differences.",
            "- Paired t-tests and Wilcoxon signed-rank tests are both reported.",
            "- Holm correction controls family-wise error across the planned "
            "component comparisons.",
            "- Cohen's dz and rank-biserial correlation are effect sizes.",
            "- Cached-run timing measures post-detection inference and excludes "
            "YOLO execution and cache construction.",
            "",
            "## Paired Comparisons",
            "",
        ]
    )
    for name, comparison in report["paired_comparisons"].items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- N: {comparison.get('n', 0)}",
                "- Nonzero paired differences: "
                f"{comparison.get('nonzero_difference_count', 0)}",
                "- Left mean: "
                f"{format_number(comparison.get('left_mean'))}",
                "- Right mean: "
                f"{format_number(comparison.get('right_mean'))}",
                "- Mean difference: "
                f"{format_number(comparison.get('mean_paired_difference_right_minus_left'))}",
                "- Bootstrap 95% CI: "
                f"{comparison.get('bootstrap_95_ci_difference')}",
                "- Shapiro-Wilk p for paired differences: "
                f"{format_p(comparison.get('shapiro_wilk_p_for_differences'))}",
                "- Paired t-test p: "
                f"{format_p(comparison.get('paired_t_test_p'))}",
                "- Paired t-test Holm-adjusted p: "
                f"{format_p(comparison.get('paired_t_test_holm_p'))}",
                "- Wilcoxon p: "
                f"{format_p(comparison.get('wilcoxon_signed_rank_p'))}",
                "- Wilcoxon Holm-adjusted p: "
                f"{format_p(comparison.get('wilcoxon_signed_rank_holm_p'))}",
                f"- Cohen dz: {format_number(comparison.get('cohen_dz'))}",
                "- Rank-biserial correlation: "
                f"{format_number(comparison.get('rank_biserial_correlation'))}",
                "",
            ]
        )

    lines.extend(["## Scalability", ""])
    for key, value in report["scalability"].items():
        lines.append(f"- {key}: `{value}`")

    reliability = report["reliability"]
    lines.extend(
        [
            "",
            "## Selective Reliability",
            "",
            f"- Evaluated scenes: {reliability.get('n', 0)}",
            "- Accepted scenes: "
            f"{reliability.get('accepted_scene_count', 0)}",
            f"- Coverage: {format_number(reliability.get('coverage'))}",
            "- Mean error on all scenes: "
            f"{format_number(reliability.get('all_scene_mean_error'))}",
            "- Mean error on accepted scenes: "
            f"{format_number(reliability.get('accepted_scene_mean_error'))}",
            "- Mean direction error on all scenes: "
            f"{format_number(reliability.get('all_scene_direction_error'), 2)}",
            "- Mean direction error on accepted scenes: "
            f"{format_number(reliability.get('accepted_scene_direction_error'), 2)}",
            "- Mean direction coverage on all scenes: "
            f"{format_number(reliability.get('all_scene_direction_coverage'))}",
            "- Mean direction coverage on accepted scenes: "
            f"{format_number(reliability.get('accepted_scene_direction_coverage'))}",
            "- Severe-failure definition: "
            f"{reliability.get('severe_failure_definition')}",
            "- Severe failures: "
            f"{reliability.get('severe_failure_count', 0)}",
            "- Severe failures rejected: "
            f"{reliability.get('rejected_severe_failure_count', 0)}",
            "- Severe-failure rejection rate: "
            f"{format_number(reliability.get('severe_failure_rejection_rate'))}",
            "- Confidence/IoU Spearman: "
            f"`{reliability.get('confidence_iou_spearman')}`",
            "- Severe-failure AUROC: "
            f"{format_number(reliability.get('severe_failure_auroc'))}",
            "- Discrete risk-coverage area: "
            f"{format_number(reliability.get('discrete_aurc'))}",
            "",
            "| Reliability threshold | Accepted | Coverage | "
            "Mean error | Severe failures rejected |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for point in reliability.get("operating_points", []):
        lines.append(
            f"| {point['threshold']:.2f} | "
            f"{point['accepted_scene_count']} | "
            f"{format_number(point['coverage'])} | "
            f"{format_number(point['mean_error'])} | "
            f"{format_number(point['severe_failure_rejection_rate'])} |"
        )

    lines.extend(["", "## Worst STRIDE-CFPT Scenes", ""])
    for failure in report["worst_stride_r_scenes"]:
        lines.append(
            f"- {failure['scene']}: IoU={failure['recall_aware_iou']:.4f}, "
            f"coverage={failure['direction_coverage']:.3f}, "
            f"predicted={failure['predicted_lane_count']}, "
            f"GT={failure['gt_lane_count']}"
        )
    return "\n".join(lines) + "\n"


def main():
    records_by_arch = defaultdict(list)
    scenes = sorted(
        os.path.splitext(os.path.basename(path))[0]
        for path in glob.glob(os.path.join(GT_DIR, "*.json"))
    )
    for scene in scenes:
        for architecture in ARCHITECTURES:
            path = os.path.join(
                RESULTS_DIR, scene, architecture, "evaluation.json"
            )
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as handle:
                evaluation = json.load(handle)
            records_by_arch[architecture].append(
                corrected_record(scene, architecture, evaluation)
            )

    architecture_summaries = {}
    metrics = [
        "recall_aware_iou",
        "matched_iou",
        "region_precision",
        "region_recall",
        "region_f1",
        "direction_coverage",
        "directed_direction_coverage",
        "direction_error_undirected_deg",
        "direction_error_directed_deg",
        "lane_count_error",
        "runtime_seconds",
        "processed_fps",
    ]
    for architecture, records in records_by_arch.items():
        architecture_summaries[architecture] = {
            "scene_count": len(records),
            **{
                metric: summarize_metric(records, metric)
                for metric in metrics
            },
        }

    paired_comparisons = {}
    for left, right, metric, label in COMPARISONS:
        paired_comparisons[label] = paired_analysis(
            records_by_arch, left, right, metric
        )
    add_holm_adjusted_p_values(
        paired_comparisons,
        "paired_t_test_p",
        "paired_t_test_holm_p",
    )
    add_holm_adjusted_p_values(
        paired_comparisons,
        "wilcoxon_signed_rank_p",
        "wilcoxon_signed_rank_holm_p",
    )

    full_records = records_by_arch.get("STRIDE_CFPT", [])
    scalability = {
        "post_detection_runtime_vs_frames": spearman(
            full_records, "runtime_seconds", "frames"
        ),
        "post_detection_runtime_vs_detection_density": spearman(
            full_records,
            "runtime_seconds",
            "mean_detections_per_frame",
        ),
        "accuracy_vs_frames": spearman(
            full_records, "recall_aware_iou", "frames"
        ),
        "accuracy_vs_detection_density": spearman(
            full_records,
            "recall_aware_iou",
            "mean_detections_per_frame",
        ),
        "tested_resolutions": sorted(
            {
                f"{record['width']}x{record['height']}"
                for record in full_records
                if record["width"] and record["height"]
            }
        ),
    }

    report = {
        "generated_at": datetime.now().isoformat(),
        "minimum_match_iou": MIN_MATCH_IOU,
        "scene_count": len(scenes),
        "architectures": architecture_summaries,
        "paired_comparisons": paired_comparisons,
        "reliability": reliability_analysis(full_records),
        "scalability": scalability,
        "worst_stride_r_scenes": sorted(
            full_records, key=lambda record: record["recall_aware_iou"]
        )[:10],
        "records": {
            architecture: records
            for architecture, records in records_by_arch.items()
        },
    }

    json_path = os.path.join(RESULTS_DIR, "stride_r_study_analysis.json")
    markdown_path = os.path.join(RESULTS_DIR, "stride_r_study_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write(create_markdown(report))
    print(f"Analysis JSON: {json_path}")
    print(f"Study report:  {markdown_path}")


if __name__ == "__main__":
    main()
