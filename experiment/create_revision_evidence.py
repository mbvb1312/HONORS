"""Create publication figures and a compact evidence summary for revision."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze_stride_r_study import corrected_record


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = (
    ROOT
    / "PAPER"
    / "STRIDE_ARTIFACTS"
    / "LATEX CODES"
    / "revision_figures"
)
DL_RESULTS = (
    ROOT.parent
    / "ACCEPTANCE"
    / "dl_comparison"
    / "results"
    / "polarrcnn_cctv_boundary_purity"
)
GT_ROOT = ROOT / "ground_truth"
RNG = np.random.default_rng(20260729)

COLORS = {
    "navy": "#24506A",
    "teal": "#1F8A70",
    "gold": "#D69E2E",
    "coral": "#D95D39",
    "gray": "#6B7280",
    "light": "#E8EEF2",
}


def bootstrap_ci(values, iterations=10000):
    values = np.asarray(values, dtype=np.float64)
    samples = RNG.choice(
        values,
        size=(iterations, len(values)),
        replace=True,
    ).mean(axis=1)
    return [
        float(np.percentile(samples, 2.5)),
        float(np.percentile(samples, 97.5)),
    ]


def configure_plotting():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def architecture_metric(study, architecture, metric):
    entry = study["architectures"][architecture][metric]
    return entry["mean"], entry["bootstrap_95_ci"]


def errorbar_bar(ax, labels, means, intervals, colors, ylabel, title):
    lower = [mean - interval[0] for mean, interval in zip(means, intervals)]
    upper = [interval[1] - mean for mean, interval in zip(means, intervals)]
    positions = np.arange(len(labels))
    ax.bar(
        positions,
        means,
        color=colors,
        width=0.66,
        edgecolor="white",
        linewidth=0.8,
        zorder=2,
    )
    ax.errorbar(
        positions,
        means,
        yerr=[lower, upper],
        fmt="none",
        ecolor="#222222",
        capsize=3,
        linewidth=0.9,
        zorder=3,
    )
    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    for position, mean in zip(positions, means):
        ax.text(
            position,
            mean,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )


def create_ablation_figure(study):
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.15))

    iou_entries = [
        architecture_metric(study, architecture, "recall_aware_iou")
        for architecture in [
            "STRIDE_R_POINT",
            "STRIDE_R_SWEPT",
            "STRIDE_R_PURITY",
        ]
    ]
    errorbar_bar(
        axes[0],
        ["Point", "Swept", "Purity"],
        [entry[0] for entry in iou_entries],
        [entry[1] for entry in iou_entries],
        [COLORS["gray"], COLORS["teal"], COLORS["navy"]],
        "Recall-aware IoU",
        "(a) Spatial support",
    )

    f1_entries = [
        architecture_metric(study, architecture, "region_f1")
        for architecture in ["STRIDE_R_SWEPT", "STRIDE_R_PURITY"]
    ]
    errorbar_bar(
        axes[1],
        ["Swept", "Purity"],
        [entry[0] for entry in f1_entries],
        [entry[1] for entry in f1_entries],
        [COLORS["gold"], COLORS["teal"]],
        "Region F1@.05",
        "(b) Purity filtering",
    )

    mae_entries = [
        architecture_metric(study, architecture, "lane_count_error")
        for architecture in ["STRIDE_R_SWEPT", "STRIDE_R_PURITY"]
    ]
    errorbar_bar(
        axes[2],
        ["Swept", "Purity"],
        [entry[0] for entry in mae_entries],
        [entry[1] for entry in mae_entries],
        [COLORS["coral"], COLORS["navy"]],
        "Lane-count MAE",
        "(c) Count stability",
    )

    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.tight_layout(w_pad=1.1)
    output = FIGURES / "revision_component_ablation.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def load_resolution_rows(scenes, scale):
    rows = []
    for scene in scenes:
        if np.isclose(scale, 1.0):
            path = RESULTS / scene / "STRIDE_CFPT" / "evaluation.json"
        else:
            path = (
                RESULTS
                / "resolution_sensitivity"
                / scene
                / f"{scene}_s{int(round(scale * 100)):03d}"
                / "STRIDE_CFPT"
                / "evaluation.json"
            )
        with path.open("r", encoding="utf-8") as handle:
            rows.append(json.load(handle))
    return rows


def density_groups(study):
    records = sorted(
        study["records"]["STRIDE_R_PURITY"],
        key=lambda row: row["mean_detections_per_frame"],
    )
    groups = np.array_split(np.asarray(records, dtype=object), 3)
    return {
        label: list(group)
        for label, group in zip(["Low", "Medium", "High"], groups)
    }


def plot_line_with_ci(ax, x, means, cis, color, marker, label):
    lower = [interval[0] for interval in cis]
    upper = [interval[1] for interval in cis]
    ax.plot(
        x,
        means,
        color=color,
        marker=marker,
        linewidth=1.8,
        markersize=4.5,
        label=label,
    )
    ax.fill_between(x, lower, upper, color=color, alpha=0.12)


def create_scalability_figure(study):
    with (RESULTS / "video_length_sensitivity_purity" / "summary.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        video = json.load(handle)
    with (RESULTS / "detector_resolution_pilot_purity" / "summary.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        resolution = json.load(handle)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25))

    fractions = [0.25, 0.50, 0.75, 1.00]
    video_f1 = [
        video["fractions"][f"{fraction:.2f}"]["region_f1"]
        for fraction in fractions
    ]
    video_cov = [
        video["fractions"][f"{fraction:.2f}"][
            "directed_direction_coverage"
        ]
        for fraction in fractions
    ]
    plot_line_with_ci(
        axes[0],
        fractions,
        [entry["mean"] for entry in video_f1],
        [entry["ci95"] for entry in video_f1],
        COLORS["navy"],
        "o",
        "Region F1@.05",
    )
    plot_line_with_ci(
        axes[0],
        fractions,
        [entry["mean"] for entry in video_cov],
        [entry["ci95"] for entry in video_cov],
        COLORS["gold"],
        "s",
        "Direction coverage",
    )
    axes[0].set_title("(a) Available video evidence", loc="left", fontweight="bold")
    axes[0].set_xlabel("Fraction of video")
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(frameon=False, loc="lower right")

    scales = [0.50, 0.75, 1.00]
    resolution_f1 = [
        resolution["scales"][f"{scale:.2f}"]["region_f1"]["mean"]
        for scale in scales
    ]
    resolution_iou = [
        resolution["scales"][f"{scale:.2f}"]["mean_region_iou"]["mean"]
        for scale in scales
    ]
    for values, metric, color, marker in [
        (resolution_f1, "region_f1", COLORS["teal"], "o"),
        (resolution_iou, "mean_region_iou", COLORS["coral"], "s"),
    ]:
        lower = [
            mean
            - resolution["scales"][f"{scale:.2f}"][metric]["min"]
            for scale, mean in zip(scales, values)
        ]
        upper = [
            resolution["scales"][f"{scale:.2f}"][metric]["max"]
            - mean
            for scale, mean in zip(scales, values)
        ]
        label = "Region F1@.05" if metric == "region_f1" else "Recall-aware IoU"
        axes[1].errorbar(
            scales,
            values,
            yerr=[lower, upper],
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=4.5,
            capsize=3,
            label=label,
        )
    axes[1].set_title("(b) Detector input resolution", loc="left", fontweight="bold")
    axes[1].set_xlabel("Frame scale (3-scene pilot)")
    axes[1].set_xticks(scales)
    axes[1].set_ylim(0, 1.03)
    axes[1].legend(frameon=False, loc="lower right")

    groups = density_groups(study)
    labels = list(groups)
    density_iou = []
    density_ci = []
    mean_density = []
    for label in labels:
        rows = groups[label]
        values = [float(row["recall_aware_iou"]) for row in rows]
        density_iou.append(float(np.mean(values)))
        density_ci.append(bootstrap_ci(values))
        mean_density.append(
            float(
                np.mean(
                    [row["mean_detections_per_frame"] for row in rows]
                )
            )
        )
    lower = [
        mean - interval[0]
        for mean, interval in zip(density_iou, density_ci)
    ]
    upper = [
        interval[1] - mean
        for mean, interval in zip(density_iou, density_ci)
    ]
    positions = np.arange(3)
    axes[2].bar(
        positions,
        density_iou,
        color=[COLORS["teal"], COLORS["gold"], COLORS["coral"]],
        width=0.65,
    )
    axes[2].errorbar(
        positions,
        density_iou,
        yerr=[lower, upper],
        fmt="none",
        ecolor="#222222",
        capsize=3,
        linewidth=0.9,
    )
    axes[2].set_xticks(
        positions,
        [
            f"{label}\n({density:.1f})"
            for label, density in zip(labels, mean_density)
        ],
    )
    axes[2].set_ylim(0, 0.8)
    axes[2].set_ylabel("Recall-aware IoU")
    axes[2].set_xlabel("Detection-density group")
    axes[2].set_title("(c) Traffic density", loc="left", fontweight="bold")

    fig.tight_layout(w_pad=1.0)
    output = FIGURES / "revision_scalability.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def load_evaluation_records(architecture):
    records = []
    for path_text in sorted(
        glob.glob(
            str(RESULTS / "*" / architecture / "evaluation.json")
        )
    ):
        path = Path(path_text)
        scene = path.parents[1].name
        with path.open("r", encoding="utf-8") as handle:
            evaluation = json.load(handle)
        records.append(corrected_record(scene, architecture, evaluation))
    return records


def risk_curve(records):
    ordered = sorted(
        records,
        key=lambda row: row["reliability_score"],
        reverse=True,
    )
    coverage = np.arange(1, len(ordered) + 1) / len(ordered)
    risk = np.asarray(
        [
            np.mean(
                [
                    1.0 - row["recall_aware_iou"]
                    for row in ordered[:count]
                ]
            )
            for count in range(1, len(ordered) + 1)
        ]
    )
    return coverage, risk


def create_reliability_figure():
    baseline = load_evaluation_records("STRIDE_CFPT")
    optional = load_evaluation_records("STRIDE_EOC")
    with (RESULTS / "stride_eoc_comparison.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        comparison = json.load(handle)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.2),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )
    for records, label, color in [
        (baseline, "Temporal consensus", COLORS["gray"]),
        (optional, "Optional EOC", COLORS["navy"]),
    ]:
        coverage, risk = risk_curve(records)
        axes[0].plot(coverage, risk, linewidth=2, label=label, color=color)
    axes[0].axvline(40 / 47, color="#111111", linestyle="--", linewidth=0.8)
    axes[0].set_xlabel("Accepted coverage")
    axes[0].set_ylabel("Mean error (1 - recall-aware IoU)")
    axes[0].set_title("(a) Selective risk-coverage", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    baseline_info = comparison["baseline"]
    optional_info = comparison["optional"]
    positions = np.arange(2)
    width = 0.34
    axes[1].bar(
        positions - width / 2,
        [
            baseline_info["auroc"],
            optional_info["auroc"],
        ],
        width,
        color=COLORS["teal"],
        label="Failure AUROC",
    )
    axes[1].bar(
        positions + width / 2,
        [
            baseline_info["matched_coverage"][
                "severe_failures_rejected"
            ]
            / 7,
            optional_info["matched_coverage"][
                "severe_failures_rejected"
            ]
            / 7,
        ],
        width,
        color=COLORS["gold"],
        label="Failures screened",
    )
    axes[1].set_xticks(positions, ["Temporal", "Optional EOC"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("(b) Same 85.1% coverage", loc="left", fontweight="bold")
    axes[1].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=6.5,
    )

    fig.tight_layout(w_pad=1.1)
    output = FIGURES / "revision_reliability.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def create_dl_figure():
    summary_path = DL_RESULTS / "summary.json"
    if not summary_path.is_file():
        return False
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    methods = ["Polar R-CNN\n(in-car image)", "STRIDE\n(fixed video)"]
    metrics = ["precision", "recall", "f1"]
    colors = [COLORS["gold"], COLORS["teal"], COLORS["navy"]]
    positions = np.arange(2)
    width = 0.22

    fig, ax = plt.subplots(figsize=(3.55, 2.3))
    for index, (metric, color) in enumerate(zip(metrics, colors)):
        means = [
            summary["metrics"][f"polar_{metric}_at_20px"]["mean"],
            summary["metrics"][f"stride_{metric}_at_20px"]["mean"],
        ]
        intervals = [
            summary["metrics"][f"polar_{metric}_at_20px"]["ci95"],
            summary["metrics"][f"stride_{metric}_at_20px"]["ci95"],
        ]
        lower = [
            mean - interval[0]
            for mean, interval in zip(means, intervals)
        ]
        upper = [
            interval[1] - mean
            for mean, interval in zip(means, intervals)
        ]
        offset = (index - 1) * width
        ax.bar(
            positions + offset,
            means,
            width,
            color=color,
            label=metric.title(),
        )
        ax.errorbar(
            positions + offset,
            means,
            yerr=[lower, upper],
            fmt="none",
            ecolor="#222222",
            capsize=2,
            linewidth=0.8,
        )
    ax.set_xticks(positions, methods)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Boundary score at 20 px")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title(
        "Zero-shot common-annotation diagnostic (47 CCTV scenes)",
        loc="left",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        FIGURES / "revision_dl_boundary_comparison.png",
        bbox_inches="tight",
    )
    plt.close(fig)
    return True


def write_evidence_summary(study):
    comparison = json.load(
        (RESULTS / "stride_eoc_comparison.json").open(
            "r",
            encoding="utf-8",
        )
    )
    video = json.load(
        (RESULTS / "video_length_sensitivity_purity" / "summary.json").open(
            "r",
            encoding="utf-8",
        )
    )
    resolution = json.load(
        (RESULTS / "detector_resolution_pilot_purity" / "summary.json").open(
            "r",
            encoding="utf-8",
        )
    )
    lines = [
        "# Reviewer Evidence Summary",
        "",
        "## Frozen component evidence",
        "",
        "- Swept support raises recall-aware IoU from 0.381 to 0.582.",
        "- Purity filtering raises region F1 from 0.664 to 0.842 and "
        "reduces lane-count MAE from 2.70 to 0.70.",
        "",
        "## Optional operational check",
        "",
        f"- Severe-failure AUROC: "
        f"{comparison['baseline']['auroc']:.3f} to "
        f"{comparison['optional']['auroc']:.3f}.",
        f"- Severe failures screened at 40/47 accepted: "
        f"{comparison['baseline']['matched_coverage']['severe_failures_rejected']}/7 "
        f"to "
        f"{comparison['optional']['matched_coverage']['severe_failures_rejected']}/7.",
        f"- Mean check time: "
        f"{comparison['optional']['mean_check_runtime_seconds']:.3f} s.",
        "- The bootstrap interval for the AUROC improvement crosses zero; "
        "the check is operationally useful but exploratory.",
        "",
        "## Scalability",
        "",
        f"- Full-video region F1 on the 12-scene controlled subset: "
        f"{video['fractions']['1.00']['region_f1']['mean']:.3f}.",
        f"- Fresh-detector half-scale and three-quarter-scale pilot F1: "
        f"{resolution['scales']['0.50']['region_f1']['mean']:.3f} and "
        f"{resolution['scales']['0.75']['region_f1']['mean']:.3f}.",
        "- The resolution result is a three-scene density-stratified pilot, "
        "not a dataset-wide generalization claim.",
    ]
    dl_path = DL_RESULTS / "summary.json"
    if dl_path.is_file():
        dl = json.load(dl_path.open("r", encoding="utf-8"))
        lines.extend(
            [
                "",
                "## Modern DL comparison",
                "",
                f"- Polar R-CNN boundary F1 at 20 px: "
                f"{dl['metrics']['polar_f1_at_20px']['mean']:.3f}.",
                f"- STRIDE boundary F1 at 20 px: "
                f"{dl['metrics']['stride_f1_at_20px']['mean']:.3f}.",
                "- This is a zero-shot shared-boundary diagnostic, not a "
                "comparison of native CULane/TuSimple and STRIDE metrics.",
            ]
        )
    path = RESULTS / "reviewer_evidence_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    configure_plotting()
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "stride_r_study_analysis.json").open(
        "r",
        encoding="utf-8",
    ) as handle:
        study = json.load(handle)
    create_ablation_figure(study)
    create_scalability_figure(study)
    create_dl_figure()
    write_evidence_summary(study)
    print(FIGURES)


if __name__ == "__main__":
    main()
