# STRIDE fixed camera traffic analysis

Final Honors research and software repository for Vignesh Balamurugan M.B.,
IIIT Sri City, under the guidance of Dr. S. Manipriya.

STRIDE infers motion-supported road-use regions and their traffic directions
from a fixed camera. The repository includes the research experiments and a
standalone web application using those regions for traffic analysis.

## Start here

| Task | File or folder |
| --- | --- |
| Read the semester report | `reports/honors_final_2026/Honors_Report.pdf` |
| Run the web interface | `application/README.md` |
| Inspect the primary paper configuration | `experiment/architectures/STRIDE_R.py`, class `STRIDERPurityDetector` |
| Check the four configuration results | `experiment/results/journal_revision_evidence.json` |
| Inspect October experiments | `revisions/indicon_2026/README.md` |
| Find the final conference paper and LaTeX source | `paper/indicon_2026_camera_ready/` |
| Open the INDICON presentation | [PowerPoint with speaker notes](presentations/indicon_2026/INDICON_1239_Presentation.pptx), [PDF backup](presentations/indicon_2026/INDICON_1239_Presentation.pdf) |
| Recover external data and models | `docs/DATA_AND_MODELS.md` |
| Check individual responsibilities | `docs/CONTRIBUTIONS.md` |

## Installation

Python 3.10 or 3.11 is recommended. From the repository root on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate` instead.
Use a CUDA-compatible PyTorch build for GPU inference. CPU operation is supported,
but cannot reproduce the reported RTX 3050 timing measurements.

## Run the application

```powershell
cd application
python app.py
```

Open <http://127.0.0.1:5050>. On Windows, `application/run_app.bat` can also
create an environment and start the application. Select a raw fixed-camera video
or a folder of numbered images. Image sequences require their actual frame rate.
Existing STRIDE result JSON and region-label PNG files can skip the first pass.

The live preview starts during traffic processing; an H.264 video is available
at completion. The overlay shows one direction arrow per region, not vehicle
trajectory histories. Physical speed estimates require camera calibration.
This local demonstration is not a validated traffic-enforcement system.

## Reproduce the research

The 47 polygon annotations, directed-reference sidecars, compact results,
detection caches and YOLOv8n checkpoint are included. Full UA-DETRAC frames are
not redistributed. Obtain them from the official source and set the directory
containing the `MVI_*` folders:

```powershell
$env:STRIDE_DETRAC_ROOT = 'D:\datasets\DETRAC-Images'
cd experiment
python evaluate_all.py --scene MVI_40213 --arch STRIDE_R_PURITY
```

The paper's primary N1+N2 configuration is **`STRIDE_R_PURITY`**, not the
historical `STRIDE_R` name, which also enables a persistence filter.
Older configurations remain available for comparison. The application preserves
its original STRIDE-R integration; its outputs are not a separate accuracy
benchmark for the paper configuration.

Cache-based analysis does not require the original scene frames:

```powershell
cd revisions/indicon_2026
python run_parameter_sensitivity.py --count 1
python summarize_separate_conditions.py
python summarize_additional_evidence.py
```

Saved sensitivity results are reused when present. To force an independent
one-scene replay and check its saved baseline, run from the repository root:

```powershell
python scripts/verify_submission.py --replay-scene MVI_20011 --app-smoke
```

Verification outputs go to a temporary directory, not over the preserved
scientific evidence. See `revisions/indicon_2026/README.md` for the protocol.

## Recorded results

Across 47 scenes, the frozen primary configuration records recall-aware IoU
0.569, region F1 at IoU 0.05 of 0.842, region-count MAE 0.70,
directed-reference coverage 0.908 and conditional directed error 5.94 degrees.
F1 at 0.05 measures coarse correspondence, not strict segmentation accuracy.

The MRLL shared-detector comparison completed all 47 scenes. Mean support IoU
is 0.400 for adapted MRLL and 0.642 for N1+N2. Polar R-CNN remains a secondary
cross-view diagnostic. These protocols are not native-benchmark rankings.

The 94 timing runs use 300-frame prefixes, two repeats per scene. Timing includes
frame reads through region inference, but excludes model loading, warmup and
output export. These are not full-video or GUI throughput measurements.

## Repository map

```text
application/                  Standalone traffic web application
experiment/                   Architectures, annotations, caches and research results
revisions/indicon_2026/        Sensitivity, MRLL and runtime scripts and evidence
baselines/                    Earlier comparison code and recovery information
results/                      Figures and earlier baseline records
samples/                      Input video and complete example scene output
paper/                        Conference and journal sources and drafts
reports/honors_final_2026/     Final report and supporting figures
scripts/verify_submission.py  Integrity, baseline replay and app smoke checks
docs/                         Data, contributions and preservation notes
```

## External assets and licences

UA-DETRAC frames and baseline source trees have their own distribution terms.
Third-party code and weights retain their original licences. Consult
`docs/DATA_AND_MODELS.md` before downloading or redistributing them.
Independent peer contributions are credited in `docs/CONTRIBUTIONS.md`.

## Submission and mirrors

The working GitHub repository is <https://github.com/mbvb1312/HONORS>.
For a required GitLab submission, import it or push the same commit to the
designated GitLab project. Confirm the report, source and README are present and
the supervisor has access.
