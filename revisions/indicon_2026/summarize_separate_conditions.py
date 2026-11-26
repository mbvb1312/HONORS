"""Report independent activity and weather summaries, not a two-factor table."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
with (HERE / "per_video_scores_47.csv").open(newline="") as f:
    accuracy = list(csv.DictReader(f))
timings = json.loads((HERE / "fresh_runtime_all47_summary.json").read_text())
assert len(accuracy) == 47 and len(timings) == 94
by_scene = defaultdict(list)
for row in timings:
    by_scene[row["scene"]].append(row)
assert set(by_scene) == {r["scene"] for r in accuracy}
assert all(len(rows) == 2 and {r["repeat"] for r in rows} == {1,2} for rows in by_scene.values())


def summarize(name, scenes):
    runs = [r for scene in scenes for r in by_scene[scene["scene"]]]
    total_frames = sum(r["frames"] for r in runs)
    total_seconds = sum(r["total_seconds_excluding_load_warmup_and_export"] for r in runs)
    return {"condition":name, "scenes":len(scenes), "runs":len(runs),
        "frames":total_frames,
        "recall_aware_iou":statistics.mean(float(r["recall_aware_iou"]) for r in scenes),
        "region_f1":statistics.mean(float(r["region_f1"]) for r in scenes),
        "count_mae":statistics.mean(float(r["lane_count_error"]) for r in scenes),
        "direction_coverage":statistics.mean(float(r["directed_direction_coverage"]) for r in scenes),
        "whole_clip_det_per_frame":statistics.mean(float(r["mean_detections_per_processed_frame"]) for r in scenes),
        "whole_clip_det_min":min(float(r["mean_detections_per_processed_frame"]) for r in scenes),
        "whole_clip_det_max":max(float(r["mean_detections_per_processed_frame"]) for r in scenes),
        "prefix_det_per_frame":statistics.mean(r["mean_detections_per_frame"] for r in runs),
        "mean_300_frame_seconds":total_seconds/len(runs),
        "aggregate_fps":total_frames/total_seconds,
        "milliseconds_per_frame":1000*total_seconds/total_frames,
        "run_fps_min":min(r["selected_fps"] for r in runs),
        "run_fps_max":max(r["selected_fps"] for r in runs),
        "peak_sampled_process_rss_mib":max(r["sampled_peak_process_rss_mib"] for r in runs),
        "peak_cuda_allocated_mib":max(r["peak_cuda_allocated_mib"] for r in runs),
        "mean_read_resize_seconds":statistics.mean(r["read_resize_seconds"] for r in runs),
        "mean_detector_seconds":statistics.mean(r["detector_seconds"] for r in runs),
        "mean_association_accumulation_seconds":statistics.mean(r["association_accumulation_seconds"] for r in runs),
        "mean_region_inference_seconds":statistics.mean(r["region_inference_seconds"] for r in runs)}


density = [summarize(label,[r for r in accuracy if r["global_activity_group"] == label]) for label in ("low","medium","high")]
weather = [summarize(label,[r for r in accuracy if r["weather"] == label]) for label in ("cloudy","night","rainy","sunny")]
overall = summarize("all",accuracy)
result = {"hardware":"NVIDIA RTX 3050 Laptop GPU 4 GB; Intel Core i5-13500H; 15.7 GB RAM",
    "accuracy_scope":"complete frozen 47-scene primary outputs",
    "runtime_scope":"same 47 scenes; first 300 source frames, two repeats, stride 1, batch 16, 720x405 frames, YOLO input 640",
    "timing_exclusions":"model loading, warmup, output export",
    "density_definition":"global full-clip mean detections/processed frame, rank thirds 16/16/15; activity proxy, not ground-truth physical traffic density",
    "weather_definition":"official UA-DETRAC condition metadata; night is time-of-day; no winter category",
    "overall":overall,"traffic_activity":density,"weather_and_time_of_day":weather}
(HERE / "separate_condition_summary.json").write_text(json.dumps(result,indent=2))
for name, rows in (("traffic_activity_accuracy_runtime.csv",density),("weather_accuracy_runtime.csv",weather)):
    with (HERE/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
joined=[]
for scene in accuracy:
    metrics=summarize(scene["scene"],[scene])
    joined.append({**scene,**{key:metrics[key] for key in ("runs","mean_300_frame_seconds","aggregate_fps","milliseconds_per_frame","prefix_det_per_frame","peak_sampled_process_rss_mib","peak_cuda_allocated_mib")}})
with (HERE / "per_video_accuracy_runtime_47.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(joined[0]))
    writer.writeheader()
    writer.writerows(joined)
lines=["# Separate Traffic Activity and Weather Results","",result["runtime_scope"],"",result["density_definition"],"",
    "Accuracy uses complete clips; runtime uses fixed 300-frame prefixes. Runtime includes JPEG reads through final region inference, but excludes model loading, warmup and exports.",""]
for heading, rows in (("Traffic activity",density),("Weather and time of day",weather)):
    lines += ["## "+heading,"","| Condition | Scenes | R-IoU | F1@.05 | 300 frames seconds | FPS | Peak RSS MiB | CUDA MiB |","| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['condition']} | {row['scenes']} | {row['recall_aware_iou']:.3f} | {row['region_f1']:.3f} | {row['mean_300_frame_seconds']:.2f} | {row['aggregate_fps']:.1f} | {row['peak_sampled_process_rss_mib']:.1f} | {row['peak_cuda_allocated_mib']:.1f} |")
    lines.append("")
(HERE / "SEPARATE_CONDITION_RESULTS.md").write_text("\n".join(lines))
print(json.dumps(result,indent=2))
