"""
summarize_results.py - Aggregate all evaluation results for IEEE paper.

Reads every evaluation.json from results/<scene>/<arch>/ and produces:
  1. Console output with tables (per-scene + overall)
  2. paper_summary.json  - machine-readable aggregate for tables/charts
  3. paper_summary.txt   - copy-paste friendly tables for the paper

Ranking is based on WINS (how many scenes each architecture comes 1st),
not raw score averages, because absolute scores vary across scenes.

Additionally computes a CONSISTENCY SCORE: average per-scene rank across
all scenes, which shows how reliably an architecture performs.

Re-run this any time you add more scenes to the results/ folder.

USAGE:
    cd PAPER
    python summarize_results.py
"""

import json
import os
import glob
from collections import defaultdict
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

ALL_ARCHITECTURES = ["ANGELA", "STRIDE", "MAHA", "RD", "VSTC_2015", "RSmap_2013"]


def load_evaluation(scene, arch):
    """Load a single evaluation.json, return dict or None."""
    path = os.path.join(RESULTS_DIR, scene, arch, "evaluation.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        content = f.read()
    content = content.replace("Infinity", "1e9")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def discover_scenes():
    """Find all scene folders inside results/."""
    scenes = []
    if not os.path.isdir(RESULTS_DIR):
        return scenes
    for entry in sorted(os.listdir(RESULTS_DIR)):
        full = os.path.join(RESULTS_DIR, entry)
        if os.path.isdir(full) and entry.startswith("MVI_"):
            scenes.append(entry)
    return scenes


def safe_mean(values):
    finite = [v for v in values if v < 1e8]
    if not finite:
        return float("inf")
    return sum(finite) / len(finite)


def compute_per_scene_ranks(scene_data, scene):
    """
    For a single scene, rank all architectures by direction error.
    Returns dict: {arch: rank} (1 = best).
    Architectures with INF error or no data are ranked last (tied).
    """
    entries = []
    for arch in ALL_ARCHITECTURES:
        ev = scene_data[scene].get(arch)
        if ev is None:
            entries.append((arch, 1e9, 1.0, 999))
        else:
            de = ev.get("mean_direction_error_deg", 1e9)
            if de is None or de >= 1e8:
                de = 1e9
            roi = ev.get("roi_error", 1.0)
            lce = ev.get("lane_count_error", 999)
            entries.append((arch, de, roi, lce))

    # Sort by dir error then roi error then lane count error
    entries.sort(key=lambda x: (x[1], x[2], x[3]))
    ranks = {}
    for i, (arch, _, _, _) in enumerate(entries, 1):
        ranks[arch] = i
    return ranks


def main():
    scenes = discover_scenes()
    if not scenes:
        print(f"No scene folders found in {RESULTS_DIR}")
        print("Run evaluate_architectures.py first.")
        return

    print(f"\n{'#' * 78}")
    print(f"  RESULTS SUMMARY FOR IEEE PAPER")
    print(f"  Scenes found: {len(scenes)}")
    print(f"  Results dir:  {RESULTS_DIR}")
    print(f"{'#' * 78}\n")

    # ----------------------------------------------------------------
    # Gather all data
    # ----------------------------------------------------------------
    scene_data = {}
    scene_best = {}
    scene_ranks = {}  # scene -> {arch: rank}

    for scene in scenes:
        scene_data[scene] = {}
        for arch in ALL_ARCHITECTURES:
            ev = load_evaluation(scene, arch)
            if ev is not None:
                scene_data[scene][arch] = ev

        # Compute per-scene ranks
        ranks = compute_per_scene_ranks(scene_data, scene)
        scene_ranks[scene] = ranks

        # Best = rank 1
        best = min(ranks, key=lambda a: ranks[a])
        scene_best[scene] = best

    # ----------------------------------------------------------------
    # Aggregate stats per architecture
    # ----------------------------------------------------------------
    arch_stats = {}
    for arch in ALL_ARCHITECTURES:
        wins = sum(1 for s in scenes if scene_best.get(s) == arch)
        ranks_list = [scene_ranks[s][arch] for s in scenes]
        avg_rank = round(sum(ranks_list) / len(ranks_list), 2) if ranks_list else 6.0

        # Count top-2 and top-3 finishes
        top2 = sum(1 for r in ranks_list if r <= 2)
        top3 = sum(1 for r in ranks_list if r <= 3)

        # Gather finite metrics
        dir_errs = []
        ious = []
        roi_errs = []
        lc_errs = []
        lc_correct = 0
        n_tested = 0
        pred_counts = []

        for s in scenes:
            ev = scene_data[s].get(arch)
            if ev is None:
                continue
            n_tested += 1
            de = ev.get("mean_direction_error_deg", 1e9)
            if de is not None and de < 1e8:
                dir_errs.append(de)
            ious.append(ev.get("mean_region_iou", 0.0))
            roi_errs.append(ev.get("roi_error", 1.0))
            lc_errs.append(ev.get("lane_count_error", 999))
            if ev.get("lane_count_correct", False):
                lc_correct += 1
            pred_counts.append(ev.get("predicted_lane_count", 0))
            # Check if lane_matches is empty (failed matching)

        has_matches = 0
        no_matches = 0
        for s in scenes:
            ev = scene_data[s].get(arch)
            if ev is None:
                continue
            if ev.get("lane_matches"):
                has_matches += 1
            else:
                no_matches += 1

        arch_stats[arch] = {
            "architecture": arch,
            "wins": wins,
            "avg_rank": avg_rank,
            "top2_finishes": top2,
            "top3_finishes": top3,
            "scenes_tested": n_tested,
            "avg_dir_err": round(safe_mean(dir_errs), 2) if dir_errs else None,
            "avg_iou": round(safe_mean(ious), 4) if ious else 0.0,
            "avg_roi_err": round(safe_mean(roi_errs), 4) if roi_errs else 1.0,
            "avg_lane_count_err": round(safe_mean(lc_errs), 2) if lc_errs else None,
            "lane_accuracy_pct": round(100.0 * lc_correct / n_tested, 1) if n_tested > 0 else 0.0,
            "matched_scenes": has_matches,
            "unmatched_scenes": no_matches,
        }

    # RANKING: Primary = wins (desc), Secondary = avg_rank (asc), Tertiary = top3 (desc)
    ranked_archs = sorted(ALL_ARCHITECTURES, key=lambda a: (
        -arch_stats[a]["wins"],
        arch_stats[a]["avg_rank"],
        -arch_stats[a]["top3_finishes"],
    ))
    for i, arch in enumerate(ranked_archs, 1):
        arch_stats[arch]["overall_rank"] = i

    sep = "-" * 78

    # ----------------------------------------------------------------
    # SECTION 1: OVERALL RANKING (wins-based)
    # ----------------------------------------------------------------
    print("=" * 78)
    print("  SECTION 1: OVERALL ARCHITECTURE RANKING")
    print("  Ranked by: Wins -> Average Rank -> Top-3 Finishes")
    print("=" * 78 + "\n")

    print(f"  {'Rank':<5} {'Architecture':<15} {'Wins':<6} {'AvgRank':<9} "
          f"{'Top2':<6} {'Top3':<6} {'AvgDirErr':<11} {'AvgIoU':<9} {'LaneAcc%':<9}")
    print(f"  {sep}")
    for arch in ranked_archs:
        s = arch_stats[arch]
        de = f"{s['avg_dir_err']:.2f}" if s['avg_dir_err'] is not None else "N/A"
        iou = f"{s['avg_iou']:.4f}"
        la = f"{s['lane_accuracy_pct']:.0f}%"
        print(f"  {s['overall_rank']:<5} {arch:<15} {s['wins']:<6} {s['avg_rank']:<9} "
              f"{s['top2_finishes']:<6} {s['top3_finishes']:<6} {de:<11} {iou:<9} {la:<9}")

    # ----------------------------------------------------------------
    # SECTION 2: CONSISTENCY TABLE (rank per scene)
    # ----------------------------------------------------------------
    print(f"\n\n{'=' * 78}")
    print("  SECTION 2: CONSISTENCY - RANK PER SCENE (lower rank = better)")
    print("=" * 78 + "\n")

    # Header
    col_w = 6
    header = f"  {'Scene':<15}"
    for arch in ALL_ARCHITECTURES:
        short = arch[:5]
        header += f" {short:<{col_w}}"
    header += f"  {'Best':<10}"
    print(header)
    print(f"  {sep}")

    for scene in scenes:
        row = f"  {scene:<15}"
        for arch in ALL_ARCHITECTURES:
            r = scene_ranks[scene][arch]
            marker = f"  {r}" if r <= 3 else f"  {r}"
            if r == 1:
                marker = f" *{r}"  # star for winner
            row += f" {marker:<{col_w}}"
        row += f"  {scene_best[scene]:<10}"
        print(row)

    # Average rank row
    avg_row = f"  {'AVG RANK':<15}"
    for arch in ALL_ARCHITECTURES:
        avg_r = arch_stats[arch]["avg_rank"]
        avg_row += f" {avg_r:<{col_w}}"
    print(f"  {sep}")
    print(avg_row)

    # ----------------------------------------------------------------
    # SECTION 3: VSTC_2015 / RSmap_2013 ANALYSIS
    # ----------------------------------------------------------------
    print(f"\n\n{'=' * 78}")
    print("  SECTION 3: VSTC_2015 AND RSmap_2013 FAILURE ANALYSIS")
    print("=" * 78 + "\n")

    for arch in ["VSTC_2015", "RSmap_2013"]:
        s = arch_stats[arch]
        print(f"  {arch}:")
        print(f"    Scenes tested:   {s['scenes_tested']}")
        print(f"    Matched scenes:  {s['matched_scenes']} (IoU match found)")
        print(f"    Failed scenes:   {s['unmatched_scenes']} (zero IoU overlap)")
        print(f"    Lane accuracy:   {s['lane_accuracy_pct']:.0f}%")

        # Show predicted counts per scene
        pred_info = []
        for scene in scenes:
            ev = scene_data[scene].get(arch)
            if ev is None:
                continue
            gt = ev.get("gt_lane_count", "?")
            pr = ev.get("predicted_lane_count", "?")
            matched = len(ev.get("lane_matches", []))
            ms = ev.get("mask_source", "?")
            pred_info.append(f"      {scene}: GT={gt}, Predicted={pr}, "
                             f"Matched={matched}, Mask={ms}")
        for line in pred_info:
            print(line)

        if s['unmatched_scenes'] > 0:
            print(f"    NOTE: These architectures detect lanes but the predicted")
            print(f"    regions have zero IoU overlap with the ground truth polygons.")
            print(f"    This is because they use 'bbox fallback' for matching instead")
            print(f"    of actual region masks, and the bounding boxes do not align")
            print(f"    with the GT lane polygons. The architectures fundamentally")
            print(f"    produce lane representations incompatible with polygon-based")
            print(f"    evaluation.\n")

    # ----------------------------------------------------------------
    # SECTION 4: PER-SCENE DETAILS
    # ----------------------------------------------------------------
    print(f"\n{'=' * 78}")
    print("  SECTION 4: DETAILED PER-SCENE RESULTS")
    print("=" * 78)

    per_scene_rows = []
    for scene in scenes:
        print(f"\n  Scene: {scene}   (Best: {scene_best.get(scene, 'N/A')})")
        print(f"  {'Rk':<4} {'Architecture':<15} {'DirErr':<10} {'IoU':<10} "
              f"{'ROI Err':<10} {'Lanes(GT->P)':<14}")
        print(f"  {sep}")

        # Sort archs by their rank in this scene
        sorted_archs = sorted(ALL_ARCHITECTURES, key=lambda a: scene_ranks[scene][a])
        for arch in sorted_archs:
            ev = scene_data[scene].get(arch)
            rk = scene_ranks[scene][arch]
            if ev is None:
                print(f"  {rk:<4} {arch:<15} {'--':<10} {'--':<10} {'--':<10} {'--':<14}")
                continue
            de = ev.get("mean_direction_error_deg", 1e9)
            iou = ev.get("mean_region_iou", 0.0)
            roi = ev.get("roi_error", 1.0)
            gt = ev.get("gt_lane_count", "?")
            pr = ev.get("predicted_lane_count", "?")
            de_s = f"{de:.2f}" if de < 1e8 else "N/A"
            per_scene_rows.append({
                "scene": scene, "architecture": arch, "rank": rk,
                "mean_direction_error_deg": de if de < 1e8 else None,
                "mean_region_iou": iou, "roi_error": roi,
                "gt_lane_count": gt, "predicted_lane_count": pr,
            })
            print(f"  {rk:<4} {arch:<15} {de_s:<10} {iou:<10.4f} "
                  f"{roi:<10.4f} {gt}->{pr:<9}")

    # ----------------------------------------------------------------
    # SECTION 5: ANGELA CASE STUDY
    # ----------------------------------------------------------------
    ang = arch_stats["ANGELA"]
    print(f"\n\n{'=' * 78}")
    print("  SECTION 5: ANGELA (VMM-CC) PERFORMANCE CASE")
    print("=" * 78 + "\n")
    print(f"  Overall Rank:       {ang['overall_rank']}")
    print(f"  Wins (1st place):   {ang['wins']}/{len(scenes)} scenes")
    print(f"  Top-2 finishes:     {ang['top2_finishes']}/{len(scenes)} scenes")
    print(f"  Top-3 finishes:     {ang['top3_finishes']}/{len(scenes)} scenes")
    print(f"  Average Rank:       {ang['avg_rank']} (across {len(scenes)} scenes)")
    print(f"  Avg Direction Err:  {ang['avg_dir_err']}")
    print(f"  Avg IoU:            {ang['avg_iou']}")
    print(f"  Lane Count Acc:     {ang['lane_accuracy_pct']:.0f}%")
    print(f"  Matched all scenes: {ang['matched_scenes']}/{ang['scenes_tested']}")

    # Per-scene rank distribution
    angela_ranks = [scene_ranks[s]["ANGELA"] for s in scenes]
    rank_dist = {}
    for r in angela_ranks:
        rank_dist[r] = rank_dist.get(r, 0) + 1
    print(f"\n  Rank distribution:")
    for r in sorted(rank_dist.keys()):
        bar = "#" * rank_dist[r]
        print(f"    Rank {r}: {rank_dist[r]:>2}x  {bar}")

    # Compare with other YOLO-based architectures
    print(f"\n  Comparison with other YOLO-based architectures:")
    yolo_archs = ["ANGELA", "STRIDE", "MAHA", "RD"]
    print(f"  {'Metric':<25}", end="")
    for a in yolo_archs:
        print(f" {a:<12}", end="")
    print()
    print(f"  {'-'*73}")

    metrics = [
        ("Wins", "wins"),
        ("Avg Rank", "avg_rank"),
        ("Top-2 finishes", "top2_finishes"),
        ("Top-3 finishes", "top3_finishes"),
        ("Avg Direction Err", "avg_dir_err"),
        ("Avg IoU", "avg_iou"),
        ("Lane Accuracy %", "lane_accuracy_pct"),
    ]
    for label, key in metrics:
        print(f"  {label:<25}", end="")
        for a in yolo_archs:
            val = arch_stats[a].get(key, "--")
            if val is None:
                val = "--"
            print(f" {val:<12}", end="")
        print()

    # ----------------------------------------------------------------
    # Save paper_summary.json
    # ----------------------------------------------------------------
    summary = {
        "generated": datetime.now().isoformat(),
        "total_scenes": len(scenes),
        "scenes": scenes,
        "ranking_method": "Primary: wins (desc), Secondary: avg_rank (asc), Tertiary: top3_finishes (desc)",
        "overall_ranking": [arch_stats[a] for a in ranked_archs],
        "best_overall_architecture": ranked_archs[0],
        "per_scene_best": scene_best,
        "per_scene_top3": {
            s: [a for a in sorted(ALL_ARCHITECTURES, key=lambda x: scene_ranks[s][x])[:3]]
            for s in scenes
        },
        "per_scene_ranks": {s: scene_ranks[s] for s in scenes},
        "per_scene_details": per_scene_rows,
        "vstc_rsmap_note": (
            "VSTC_2015 and RSmap_2013 detect lanes but produce representations "
            "whose bounding boxes have zero IoU overlap with the GT lane polygons. "
            "They use bbox fallback instead of actual region masks for matching."
        ),
    }

    json_path = os.path.join(RESULTS_DIR, "paper_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved: {json_path}")

    # ----------------------------------------------------------------
    # Save paper_summary.txt (copy-paste friendly)
    # ----------------------------------------------------------------
    txt_path = os.path.join(RESULTS_DIR, "paper_summary.txt")
    with open(txt_path, "w") as f:
        f.write("Lane Detection Architecture Evaluation Summary\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Total scenes evaluated: {len(scenes)}\n")
        f.write(f"Ranking method: Wins (1st-place finishes) -> Avg Rank -> Top-3 finishes\n\n")

        # Table 1: Overall ranking
        f.write("TABLE I: Overall Architecture Ranking\n")
        f.write("-" * 90 + "\n")
        f.write(f"{'Rank':<6}{'Architecture':<16}{'Wins':<8}{'AvgRank':<10}"
                f"{'Top-2':<8}{'Top-3':<8}{'AvgDirErr':<12}{'AvgIoU':<10}{'LaneAcc':<10}\n")
        f.write("-" * 90 + "\n")
        for arch in ranked_archs:
            s = arch_stats[arch]
            de = f"{s['avg_dir_err']:.2f}" if s['avg_dir_err'] is not None else "N/A"
            iou = f"{s['avg_iou']:.4f}"
            la = f"{s['lane_accuracy_pct']:.0f}%"
            f.write(f"{s['overall_rank']:<6}{arch:<16}{s['wins']:<8}{s['avg_rank']:<10}"
                    f"{s['top2_finishes']:<8}{s['top3_finishes']:<8}{de:<12}{iou:<10}{la:<10}\n")
        f.write("-" * 90 + "\n\n")

        # Table 2: Consistency (rank per scene)
        f.write("TABLE II: Per-Scene Rank (Position in Each Scene)\n")
        f.write("-" * 90 + "\n")
        hdr = f"{'Scene':<16}"
        for arch in ALL_ARCHITECTURES:
            hdr += f"{arch[:6]:<8}"
        hdr += f"{'Best':<12}\n"
        f.write(hdr)
        f.write("-" * 90 + "\n")
        for scene in scenes:
            row = f"{scene:<16}"
            for arch in ALL_ARCHITECTURES:
                row += f"{scene_ranks[scene][arch]:<8}"
            row += f"{scene_best[scene]:<12}\n"
            f.write(row)
        f.write("-" * 90 + "\n")
        avg_line = f"{'AVG RANK':<16}"
        for arch in ALL_ARCHITECTURES:
            avg_line += f"{arch_stats[arch]['avg_rank']:<8}"
        f.write(avg_line + "\n")
        f.write("-" * 90 + "\n\n")

        # Table 3: Top 3 per-scene
        f.write("TABLE III: Top 3 Architectures Per Scene\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Scene':<16}{'1st (Dir/IoU)':<20}{'2nd (Dir/IoU)':<20}{'3rd (Dir/IoU)':<20}\n")
        f.write("-" * 80 + "\n")
        for scene in scenes:
            top3 = [a for a in sorted(ALL_ARCHITECTURES, key=lambda x: scene_ranks[scene][x])[:3]]
            row = f"{scene:<16}"
            for arch in top3:
                ev = scene_data[scene].get(arch)
                if ev:
                    de = ev.get("mean_direction_error_deg", 1e9)
                    de_s = f"{de:.1f}" if de < 1e8 else "--"
                    iou = f"{ev.get('mean_region_iou', 0):.2f}"
                else:
                    de_s = "--"
                    iou = "--"
                cell = f"{arch[:5]} ({de_s}/{iou})"
                row += f"{cell:<20}"
            f.write(row + "\n")
        f.write("-" * 80 + "\n\n")

        # VSTC/RSmap note
        f.write("NOTE ON VSTC_2015 AND RSmap_2013:\n")
        f.write("These architectures detect lanes but produce lane representations\n")
        f.write("whose bounding boxes have zero IoU overlap with the GT lane polygons.\n")
        f.write("They use 'bbox fallback' for matching instead of actual region masks.\n")
        f.write("This leads to 0 matched lanes and infinite direction error in all scenes.\n")
        f.write("Their predicted lane counts are included in the per-scene results.\n")

    print(f"  Saved: {txt_path}")
    print(f"\n{'#' * 78}")
    print(f"  DONE - Re-run after adding more scenes to results/")
    print(f"{'#' * 78}\n")


if __name__ == "__main__":
    main()
