# Intelligent Transportation Integrated

A standalone local web application for fixed-camera traffic analysis. It
combines direction-conditioned road-use inference with vehicle localisation,
tracking, classification, speed estimation, and counting.

## Processing workflow

1. STRIDE-R estimates road-use regions and one dominant direction per region.
2. Vectorized grid localisation detects moving vehicles inside those regions.
3. Object-first centroid association maintains vehicle identities.
4. Stabilized interval displacement estimates speed.
5. Temporal grid voting assigns Car, Van, or Bus labels.
6. Direction-aware boundaries count vehicles moving with the inferred flow.

The final video shows a faint road-use tint, one direction indicator per lane,
vehicle boxes, classifications, speeds, and counts. It does not draw vehicle
trajectory histories.

## Requirements

- Windows, Linux, or macOS
- Python 3.10 or 3.11 recommended
- Approximately 2 GB free space for Python, PyTorch, and dependencies
- NVIDIA GPU optional; CPU operation is supported but automatic STRIDE analysis is slower

The lightweight YOLOv8n checkpoint required by STRIDE-R is included. No other
repository is required.

## Windows quick start

Double-click `run_app.bat`, or execute it from a terminal. It creates a virtual
environment, installs dependencies, and starts the server. Then open
<http://127.0.0.1:5050>.

## Manual installation

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Inputs

### Video

Select a normal unannotated traffic video. Do not use a video that already has
trajectory lines or labels burned into its pixels.

### UA-DETRAC image sequence

Select **Image sequence**, choose the folder containing numbered frames such as
`img00001.jpg`, and set the sequence FPS. Images are ordered by filename.

### Existing STRIDE result

Uploading a generated `results.json` skips the first pass. Upload its optional
`lane_labels.png` in the next field to use exact region masks. Otherwise, the
exported STRIDE bounding boxes are used as a compatibility fallback.

If no result is provided, the bundled STRIDE-R runs first. Live processed-video
streaming begins during the subsequent traffic-processing pass.

## Command-line usage

```powershell
python run_pipeline.py --source "input.mp4" --stride-results "results.json" --output "outputs/traffic.mp4"
```

For an image sequence, pass its folder as `--source` and optionally specify
`--sequence-fps 25`.

## Output

- Live MJPEG preview during processing
- Browser-compatible H.264 final video
- Downloadable final video
- JSON summary with frame count, lane directions, and vehicle counts

Speed values require a correct pixels-per-metre calibration for the camera. The
default is only a starting point and is not a validated physical measurement.
