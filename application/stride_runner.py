"""Run STRIDE-R once and export reusable lane context."""
from pathlib import Path
import sys

import cv2


def run_stride(video_path, output_dir, model_path="models/yolov8n.pt"):
    vendor = Path(__file__).resolve().parent / "vendor" / "stride"
    sys.path.insert(0, str(vendor))
    from STRIDE_R import STRIDERDetector

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    detector = STRIDERDetector(str(video_path), model_path=str(model_path), mode="offline")
    results = detector.process()
    detector.generate_outputs(str(output), results)
    labels = detector._final_labeled.astype("uint8")
    cv2.imwrite(str(output / "lane_labels.png"), labels)
    return output / "results.json"
