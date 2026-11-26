"""Local web interface for the integrated traffic-analysis workflow."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid

import cv2
import imageio_ffmpeg
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from run_pipeline import run
from stride_runner import run_stride


ROOT = Path(__file__).resolve().parent
UPLOADS, OUTPUTS = ROOT / "uploads", ROOT / "outputs"
UPLOADS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
app = Flask(__name__)
executor = ThreadPoolExecutor(max_workers=1)
jobs, lock = {}, threading.Lock()


def stride_source(source):
    source = Path(source)
    if not source.is_dir():
        return str(source)
    files = sorted(source.iterdir())
    if not files:
        raise ValueError("The selected image folder is empty")
    match = re.match(r"^(.*?)(\d+)(\.[^.]+)$", files[0].name)
    if not match:
        raise ValueError("Automatic STRIDE analysis requires numbered image filenames")
    prefix, digits, suffix = match.groups()
    return str(source / f"{prefix}%0{len(digits)}d{suffix}")


def transcode_for_browser(raw_path, final_path):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
               "-i", str(raw_path), "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_path)]
    subprocess.run(command, check=True)


def execute_job(job_id, source_path, result_path, settings):
    try:
        with lock:
            jobs[job_id].update(state="analysing", progress=10)
        if result_path is None:
            stride_dir = OUTPUTS / f"{job_id}_stride"
            result_path = run_stride(stride_source(source_path), stride_dir,
                                     ROOT / "models" / "yolov8n.pt")
        with lock:
            jobs[job_id].update(state="processing", progress=45)
        raw_output = OUTPUTS / f"{job_id}_working.mp4"
        output = OUTPUTS / f"{job_id}_traffic_h264.mp4"

        def publish(frame, index, total):
            if index % 2 and index != total:
                return
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
            if ok:
                with lock:
                    jobs[job_id]["latest_jpeg"] = encoded.tobytes()
                    jobs[job_id]["frame_version"] = index
                    if total:
                        jobs[job_id]["progress"] = 45 + int(45 * index / total)

        summary = run(str(source_path), str(result_path), raw_output, settings,
                      frame_callback=publish)
        with lock:
            jobs[job_id].update(state="finalising", progress=92)
        transcode_for_browser(raw_output, output)
        raw_output.unlink(missing_ok=True)
        summary["output"] = str(output)
        with lock:
            jobs[job_id].update(state="complete", progress=100, summary=summary,
                                video=f"/outputs/{output.name}")
    except Exception as error:
        with lock:
            jobs[job_id].update(state="failed", error=str(error))


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/jobs")
def create_job():
    video = request.files.get("video")
    images = [item for item in request.files.getlist("image_sequence") if item.filename]
    if (video is None or not video.filename) and not images:
        return jsonify(error="Select a video or an image-sequence folder"), 400
    job_id = uuid.uuid4().hex[:10]
    if images:
        source_path = UPLOADS / f"{job_id}_sequence"
        source_path.mkdir()
        for item in images:
            item.save(source_path / secure_filename(Path(item.filename).name))
    else:
        source_path = UPLOADS / f"{job_id}_{secure_filename(Path(video.filename).name)}"
        video.save(source_path)
    results = request.files.get("stride_results")
    result_path = None
    if results and results.filename:
        context_dir = UPLOADS / f"{job_id}_stride_context"
        context_dir.mkdir()
        result_path = context_dir / "results.json"
        results.save(result_path)
        lane_mask = request.files.get("lane_labels")
        if lane_mask and lane_mask.filename:
            lane_mask.save(context_dir / "lane_labels.png")
    settings = {
        "localisation": "muthu",
        "tracking": request.form.get("tracking", "muthu"),
        "speed": request.form.get("speed", "jaisuriya"),
        "classification": request.form.get("classification", "jaisuriya"),
        "counting": request.form.get("counting", "directional"),
        "pixels_per_meter": float(request.form.get("pixels_per_meter", 15.0)),
        "sequence_fps": float(request.form.get("sequence_fps", 25.0)),
    }
    jobs[job_id] = {"state": "queued", "progress": 0, "frame_version": 0}
    executor.submit(execute_job, job_id, source_path, result_path, settings)
    return jsonify(job_id=job_id)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = jobs.get(job_id, {"state": "missing", "error": "Job not found"})
    return jsonify({key: value for key, value in job.items() if key != "latest_jpeg"})


@app.get("/api/jobs/<job_id>/stream")
def job_stream(job_id):
    def frames():
        delivered = -1
        while True:
            with lock:
                job = jobs.get(job_id, {})
                version = job.get("frame_version", 0)
                jpeg = job.get("latest_jpeg")
                state = job.get("state")
            if jpeg is not None and version != delivered:
                delivered = version
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            if state in {"complete", "failed", None}:
                break
            time.sleep(0.04)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/outputs/<path:name>")
def output_file(name):
    return send_from_directory(OUTPUTS, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
