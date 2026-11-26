"""Command-line entry point for the integrated two-pass workflow."""
import argparse
import json
from pathlib import Path
import time

import cv2
from core.integrated_pipeline import IntegratedTrafficPipeline


class FrameSource:
    def __init__(self, source, sequence_fps=25.0):
        self.path = Path(source)
        self.files = []
        self.index = 0
        self.capture = None
        if self.path.is_dir():
            extensions = {".jpg", ".jpeg", ".png", ".bmp"}
            self.files = sorted(p for p in self.path.iterdir() if p.suffix.lower() in extensions)
            self.fps = float(sequence_fps)
            self.total = len(self.files)
        else:
            self.capture = cv2.VideoCapture(str(source))
            self.fps = self.capture.get(cv2.CAP_PROP_FPS) or float(sequence_fps)
            self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self):
        if self.capture is not None:
            return self.capture.read()
        if self.index >= len(self.files):
            return False, None
        frame = cv2.imread(str(self.files[self.index]))
        self.index += 1
        return frame is not None, frame

    def release(self):
        if self.capture is not None:
            self.capture.release()


def run(source, stride_results, output, config, max_frames=0, frame_callback=None):
    capture = FrameSource(source, config.get("sequence_fps", 25.0))
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Unable to read source: {source}")
    fps = capture.fps
    height, width = frame.shape[:2]
    pipeline = IntegratedTrafficPipeline(stride_results, frame.shape, config)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    started = time.perf_counter()
    while ok:
        rendered = pipeline.process(frame, fps)
        writer.write(rendered)
        if frame_callback is not None:
            frame_callback(rendered, pipeline.frame_index, capture.total)
        if max_frames and pipeline.frame_index >= max_frames:
            break
        ok, frame = capture.read()
    capture.release()
    writer.release()
    summary = pipeline.summary()
    summary.update(seconds=round(time.perf_counter() - started, 3), output=str(output))
    Path(output).with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--stride-results", required=True)
    parser.add_argument("--output", default="outputs/integrated_output.mp4")
    parser.add_argument("--localisation", choices=["muthu", "jaisuriya"], default="muthu")
    parser.add_argument("--tracking", choices=["muthu", "jaisuriya"], default="muthu")
    parser.add_argument("--speed", choices=["muthu", "jaisuriya"], default="jaisuriya")
    parser.add_argument("--classification", choices=["jaisuriya", "basic"], default="jaisuriya")
    parser.add_argument("--counting", choices=["directional", "muthu"], default="directional")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Optional smoke-test limit; zero processes the complete source")
    parser.add_argument("--sequence-fps", type=float, default=25.0)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.stride_results, args.output, vars(args), args.max_frames), indent=2))
