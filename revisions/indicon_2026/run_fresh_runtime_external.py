"""Fresh GPU detector/primary inference timing and a separate external demonstration."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ["YOLO_CONFIG_DIR"] = str(HERE / "runtime_settings")
sys.path[:0] = [str(ROOT / "experiment"), str(ROOT / "experiment/architectures")]
FRAME_ROOT = Path(os.environ.get("STRIDE_DETRAC_ROOT", ROOT / "data/UA-DETRAC/DETRAC-Images"))
import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO
from STRIDE import FrameMatcher
from STRIDE_R import DirectionalEvidenceField
import csv
WEATHER = {row["scene"]: row["weather"] for row in csv.DictReader(
    (HERE / "per_video_scores_47.csv").open(newline="", encoding="utf-8"))}

def scene_weather(scene):
    return WEATHER.get(scene, "unknown")

spec = importlib.util.spec_from_file_location("frozen_sensitivity", ROOT /
    "revisions/indicon_2026/run_parameter_sensitivity.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def measure(model, frames, shape, output):
    output.mkdir(parents=True, exist_ok=True)
    width, height = shape
    stop = threading.Event()
    rss = [psutil.Process().memory_info().rss]
    def sample():
        process = psutil.Process()
        while not stop.wait(.01):
            rss.append(process.memory_info().rss)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    cache = {"width": width, "height": height, "frame_skip": 1, "detections": [], "total_frames": len(frames)}
    field = DirectionalEvidenceField(width, height, .5, 12, swept_width_fraction=.65)
    matcher = FrameMatcher()
    first = None
    batch, detector_seconds, read_seconds, evidence_seconds = [], 0., 0., 0.
    for offset in range(0, len(frames), 16):
        tick = time.perf_counter()
        batch = [cv2.resize(f(), (width, height)) for f in frames[offset:offset+16]]
        if first is None:
            first = batch[0].copy()
        read_seconds += time.perf_counter()-tick
        torch.cuda.synchronize()
        tick = time.perf_counter()
        result = model.predict(batch, conf=.25, imgsz=640, classes=[2,3,5,7], device=0, verbose=False)
        torch.cuda.synchronize()
        detector_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        for item in result:
            data = item.boxes.data.cpu().numpy()
            boxes = data[:, :5].tolist()
            cache["detections"].append(boxes)
            for previous, current in matcher.match(boxes):
                field.add_match(previous, current, frame_interval=1)
        evidence_seconds += time.perf_counter()-tick
    tick = time.perf_counter()
    det = helper.decoder(field, cache, .60, 25.)
    inferred = det._extract_lanes()
    post_seconds = time.perf_counter()-tick
    torch.cuda.synchronize()
    total = time.perf_counter()-start
    stop.set()
    thread.join()
    masks = {str(k): v for k,v in det._lane_masks.items()}
    memory = {"sampled_peak_process_rss_mib": max(rss)/2**20,
              "rss_sampling_interval_ms": 10,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
              "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved()/2**20}
    det.cap.release()
    record = {"frames": len(frames), "width": width, "height": height,
              "frame_stride": 1, "batch_size": 16, "fresh_detection": True,
              "read_resize_seconds": read_seconds, "detector_seconds": detector_seconds,
              "association_accumulation_seconds": evidence_seconds, "region_inference_seconds": post_seconds,
              "total_seconds_excluding_load_warmup_and_export": total, "selected_fps": len(frames)/total,
              "mean_detections_per_frame": float(np.mean([len(x) for x in cache["detections"]])),
              "valid_segments": field.segment_count, "predicted_region_count": len(inferred["lanes"]), **memory}
    (output / "timing.json").write_text(json.dumps(record, indent=2))
    (output / "output.json").write_text(json.dumps(inferred, indent=2))
    (output / "detections.json").write_text(json.dumps(cache))
    image = first.copy()
    colors = [(40,170,40),(220,130,30),(40,150,210),(180,80,120)]
    for lane in inferred["lanes"]:
        mask = masks[str(lane["lane_id"])]
        color = colors[lane["lane_id"] % len(colors)]
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 1)
        point = np.asarray(lane["centroid"])
        vector = np.asarray(lane["direction_vector"])*min(width,height)*.15
        cv2.arrowedLine(image, tuple((point-vector/2).astype(int)), tuple((point+vector/2).astype(int)), color, 2, tipLength=.3)
    cv2.imwrite(str(output / "overlay.png"), image)
    np.savez_compressed(output / "region_masks.npz", **masks)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["external", "runtime"])
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Use the existing project CUDA runtime"
    model = YOLO(str(ROOT / "experiment/yolov8n.pt"))
    model.predict(np.zeros((405,720,3),np.uint8), device=0, imgsz=640, verbose=False)
    if args.mode == "external":
        path = HERE / "external_camera.avi"
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        images = []
        while True:
            valid, frame = cap.read()
            if not valid:
                break
            images.append(frame)
        cap.release()
        record = measure(model, [lambda f=f:f.copy() for f in images],
                         (images[0].shape[1], images[0].shape[0]), HERE / "EXTERNAL_CAMERA")
        record.update(source="https://github.com/andrewssobral/simple_vehicle_counting/blob/master/dataset/video.avi",
                      video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), fps=fps,
                      scope="qualitative only; no road-region/direction ground truth supplied; settings not retuned")
        (HERE / "external_summary.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record, indent=2), flush=True)
    else:
        frozen = json.loads((ROOT / "experiment/results/stride_r_study_analysis.json").read_text())["records"]["STRIDE_R_PURITY"]
        selected = []
        for weather in ("cloudy", "night", "rainy", "sunny"):
            group = sorted([r for r in frozen if scene_weather(r["scene"]) == weather],
                           key=lambda r:r["mean_detections_per_frame"])
            for quantile, index in zip(("low", "middle", "high"),(0,len(group)//2,len(group)-1)):
                selected.append({"scene":group[index]["scene"],"weather":weather,"activity_rank":quantile})
        (HERE / "runtime_protocol.json").write_text(json.dumps({"selection":selected,"frames_per_run":300,
            "repeats":2,"source_interval":"first 300 frames","resolution":[720,405],
            "exclusions":"model load, warmup, output export","seed":None}, indent=2))
        rows = []
        for choice in selected:
            scene = choice["scene"]
            paths = sorted((FRAME_ROOT / scene).glob("img*.jpg"))[:300]
            if len(paths) != 300:
                raise FileNotFoundError(f"Expected 300 source frames for {scene} under {FRAME_ROOT}")
            assert len(paths) == 300
            for repeat in range(2):
                folder = HERE / "FRESH_RUNTIME" / f"{scene}_r{repeat+1}"
                if (folder/"timing.json").exists():
                    row = json.loads((folder/"timing.json").read_text())
                else:
                    row = measure(model, [lambda p=p:cv2.imread(str(p)) for p in paths], (720,405), folder)
                row.update(choice, repeat=repeat+1)
                rows.append(row)
                (HERE / "fresh_runtime_summary.json").write_text(json.dumps(rows, indent=2))
                print(scene,choice["weather"],repeat+1,round(row["selected_fps"],2),flush=True)
