# Preservation inventory

## Included

- Eight architecture/control implementations, including `STRIDE_R.py` and historical `STRIDE.py`.
- All evaluation, ablation, scalability, reliability, analysis, and figure-generation scripts from the final experiment workspace.
- All 47 manually created ground-truth JSON files and all 47 derived-direction files.
- All available compressed detection caches.
- Every JSON, Markdown, CSV, and text result needed to inspect the numerical studies; intermediate result PNGs were reduced to the manuscript figures and a representative full scene output.
- Polar R-CNN same-annotation results, per-scene CSV files, logs, and qualitative comparisons.
- MRLL and other stored baseline comparison outputs.
- Final IJIT source package, standalone Overleaf source, response document, compiled preview, six-page conference package, and selected earlier drafts.
- One local input video and the complete STRIDE-R output for scene `MVI_40213`.

## Intentionally excluded

| Local material | Reason | Recovery |
| --- | --- | --- |
| `.venv/`, `.gpu_runtime/`, `.gpu_downloads/` | Reinstallable dependencies; several gigabytes | `requirements.txt` and a CUDA-compatible PyTorch install |
| Full UA-DETRAC image/toolkit archive | About 10.7 GB and third-party licensed | Official UA-DETRAC distribution |
| Third-party baseline source trees | Reproducible upstream code and separate licenses | URLs in `DATA_AND_MODELS.md` |
| Polar R-CNN checkpoint | Downloadable 48 MB upstream artifact | Polar R-CNN release link |
| Incomplete UFLD checkpoint part | Failed/incomplete download, not valid evidence | Download a verified upstream checkpoint |
| Thousands of intermediate PNGs | About 2.3 GB of regenerable visualizations | Run the preserved evaluation scripts; compact metrics remain included |
| Temporary compile/audit directories | Duplicate generated files | Final source and preview are preserved under `paper/` |

This inventory distinguishes a research archive from a byte-for-byte disk image. No claimed numeric evidence was discarded: compact per-scene records and final figures are retained.
