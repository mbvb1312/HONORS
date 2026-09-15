"""Compare the optional STRIDE reliability check with frozen CFPT results."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy import stats

from analyze_stride_r_study import (
    GT_DIR,
    RESULTS_DIR,
    corrected_record,
)


RNG = np.random.default_rng(20260729)
BASELINE = "STRIDE_CFPT"
OPTIONAL = "STRIDE_EOC"
MATCHED_ACCEPTED_COUNT = 40
MIN_FAILURES_REJECTED = 5
MIN_AUROC = 0.7179
MAX_MEAN_CHECK_SECONDS = 0.1


def is_severe(record: dict) -> bool:
    return (
        record["recall_aware_iou"] < 0.25
        or record["directed_direction_coverage"] < 0.50
        or (
            record["direction_error_directed_deg"] is not None
            and record["direction_error_directed_deg"] > 20.0
        )
    )


def load_records(architecture: str) -> list[dict]:
    records = []
    scenes = sorted(
        os.path.splitext(name)[0]
        for name in os.listdir(GT_DIR)
        if name.endswith(".json")
    )
    for scene in scenes:
        path = os.path.join(
            RESULTS_DIR,
            scene,
            architecture,
            "evaluation.json",
        )
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            evaluation = json.load(handle)
        record = corrected_record(scene, architecture, evaluation)
        reliability = evaluation.get("reliability") or {}
        record["check_runtime_seconds"] = float(
            reliability.get("check_runtime_seconds", 0.0) or 0.0
        )
        records.append(record)
    return records


def auroc(records: list[dict]) -> float | None:
    positive = [
        1.0 - record["reliability_score"]
        for record in records
        if is_severe(record)
    ]
    negative = [
        1.0 - record["reliability_score"]
        for record in records
        if not is_severe(record)
    ]
    if not positive or not negative:
        return None
    statistic = stats.mannwhitneyu(
        positive,
        negative,
        alternative="two-sided",
    ).statistic
    return float(statistic / (len(positive) * len(negative)))


def average_precision(records: list[dict]) -> float | None:
    ordered = sorted(records, key=lambda row: row["reliability_score"])
    positives = sum(is_severe(record) for record in ordered)
    if positives == 0:
        return None
    precisions = []
    observed = 0
    for rank, record in enumerate(ordered, start=1):
        if is_severe(record):
            observed += 1
            precisions.append(observed / rank)
    return float(np.mean(precisions))


def matched_coverage(records: list[dict]) -> dict:
    ordered = sorted(
        records,
        key=lambda row: row["reliability_score"],
        reverse=True,
    )
    accepted = ordered[:MATCHED_ACCEPTED_COUNT]
    rejected = ordered[MATCHED_ACCEPTED_COUNT:]
    severe = [record for record in records if is_severe(record)]
    rejected_severe = [record for record in rejected if is_severe(record)]
    return {
        "accepted": len(accepted),
        "rejected": len(rejected),
        "coverage": len(accepted) / len(records),
        "severe_failures": len(severe),
        "severe_failures_rejected": len(rejected_severe),
        "rejected_scenes": [record["scene"] for record in rejected],
        "rejected_severe_scenes": [
            record["scene"] for record in rejected_severe
        ],
        "accepted_mean_iou": float(
            np.mean([record["recall_aware_iou"] for record in accepted])
        ),
    }


def bootstrap_auroc_delta(
    baseline: list[dict],
    optional: list[dict],
    iterations: int = 10000,
) -> dict:
    baseline_by_scene = {record["scene"]: record for record in baseline}
    optional_by_scene = {record["scene"]: record for record in optional}
    scenes = sorted(set(baseline_by_scene) & set(optional_by_scene))
    deltas = []
    for _ in range(iterations):
        sampled = RNG.choice(scenes, size=len(scenes), replace=True)
        baseline_sample = [baseline_by_scene[scene] for scene in sampled]
        optional_sample = [optional_by_scene[scene] for scene in sampled]
        baseline_auc = auroc(baseline_sample)
        optional_auc = auroc(optional_sample)
        if baseline_auc is not None and optional_auc is not None:
            deltas.append(optional_auc - baseline_auc)
    return {
        "mean_delta": float(np.mean(deltas)) if deltas else None,
        "ci95": (
            [
                float(np.percentile(deltas, 2.5)),
                float(np.percentile(deltas, 97.5)),
            ]
            if deltas
            else None
        ),
        "iterations_retained": len(deltas),
    }


def prediction_differences(
    baseline: list[dict],
    optional: list[dict],
) -> list[dict]:
    baseline_by_scene = {record["scene"]: record for record in baseline}
    optional_by_scene = {record["scene"]: record for record in optional}
    differences = []
    keys = [
        "predicted_lane_count",
        "recall_aware_iou",
        "region_f1",
        "directed_direction_coverage",
        "direction_error_directed_deg",
    ]
    for scene in sorted(set(baseline_by_scene) & set(optional_by_scene)):
        left = baseline_by_scene[scene]
        right = optional_by_scene[scene]
        changed = {}
        for key in keys:
            left_value = left.get(key)
            right_value = right.get(key)
            if left_value is None or right_value is None:
                if left_value != right_value:
                    changed[key] = [left_value, right_value]
            elif not math.isclose(
                float(left_value),
                float(right_value),
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                changed[key] = [left_value, right_value]
        if changed:
            differences.append({"scene": scene, "changes": changed})
    return differences


def analyze_architecture(records: list[dict]) -> dict:
    scores = [
        record["reliability_score"]
        for record in records
        if record["reliability_score"] is not None
    ]
    ious = [
        record["recall_aware_iou"]
        for record in records
        if record["reliability_score"] is not None
    ]
    correlation = stats.spearmanr(scores, ious) if len(scores) >= 3 else None
    return {
        "scene_count": len(records),
        "auroc": auroc(records),
        "average_precision": average_precision(records),
        "matched_coverage": matched_coverage(records),
        "score_iou_spearman": (
            {
                "rho": float(correlation.statistic),
                "p": float(correlation.pvalue),
            }
            if correlation is not None
            else None
        ),
    }


def main() -> None:
    baseline = load_records(BASELINE)
    optional = load_records(OPTIONAL)
    if len(optional) != len(baseline):
        raise RuntimeError(
            f"Incomplete optional study: {len(optional)} of "
            f"{len(baseline)} scenes available."
        )

    optional_analysis = analyze_architecture(optional)
    optional_analysis["mean_check_runtime_seconds"] = float(
        np.mean([record["check_runtime_seconds"] for record in optional])
    )
    differences = prediction_differences(baseline, optional)

    report = {
        "decision_rule": {
            "prediction_outputs_must_be_unchanged": True,
            "matched_accepted_scene_count": MATCHED_ACCEPTED_COUNT,
            "minimum_severe_failures_rejected": MIN_FAILURES_REJECTED,
            "minimum_auroc": MIN_AUROC,
            "maximum_mean_check_runtime_seconds": MAX_MEAN_CHECK_SECONDS,
        },
        "baseline": analyze_architecture(baseline),
        "optional": optional_analysis,
        "auroc_delta_bootstrap": bootstrap_auroc_delta(
            baseline,
            optional,
        ),
        "prediction_differences": differences,
    }
    optional_matched = optional_analysis["matched_coverage"]
    report["keep_optional_component"] = bool(
        not differences
        and optional_matched["severe_failures_rejected"]
        >= MIN_FAILURES_REJECTED
        and optional_analysis["auroc"] >= MIN_AUROC
        and optional_analysis["mean_check_runtime_seconds"]
        <= MAX_MEAN_CHECK_SECONDS
    )

    json_path = os.path.join(RESULTS_DIR, "stride_eoc_comparison.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    baseline_matched = report["baseline"]["matched_coverage"]
    lines = [
        "# STRIDE Optional Reliability Comparison",
        "",
        "The optional check changes only the abstention score. It must not "
        "change lane regions, directions, or evaluation metrics.",
        "",
        "| Measure | CFPT baseline | Optional EOC |",
        "|---|---:|---:|",
        f"| Scenes | {len(baseline)} | {len(optional)} |",
        f"| Severe-failure AUROC | {report['baseline']['auroc']:.4f} | "
        f"{optional_analysis['auroc']:.4f} |",
        f"| Severe-failure average precision | "
        f"{report['baseline']['average_precision']:.4f} | "
        f"{optional_analysis['average_precision']:.4f} |",
        f"| Failures rejected at 40/47 accepted | "
        f"{baseline_matched['severe_failures_rejected']}/"
        f"{baseline_matched['severe_failures']} | "
        f"{optional_matched['severe_failures_rejected']}/"
        f"{optional_matched['severe_failures']} |",
        f"| Accepted-set mean recall-aware IoU | "
        f"{baseline_matched['accepted_mean_iou']:.4f} | "
        f"{optional_matched['accepted_mean_iou']:.4f} |",
        f"| Score/IoU Spearman rho | "
        f"{report['baseline']['score_iou_spearman']['rho']:.4f} | "
        f"{optional_analysis['score_iou_spearman']['rho']:.4f} |",
        f"| Mean optional-check runtime | - | "
        f"{optional_analysis['mean_check_runtime_seconds']:.6f} s |",
        "",
        f"Prediction differences: **{len(differences)}**",
        "",
        "Decision: **"
        + ("KEEP" if report["keep_optional_component"] else "DO NOT KEEP")
        + "**",
        "",
        "This is an exploratory internal decision study. The score is not a "
        "lane-inference accuracy metric.",
    ]
    markdown_path = os.path.join(RESULTS_DIR, "stride_eoc_comparison.md")
    with open(markdown_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
