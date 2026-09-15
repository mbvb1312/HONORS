# STRIDE Honors Research Archive

This repository preserves the code, annotations, quantitative evidence, baseline comparisons, representative media, and manuscript files for the STRIDE fixed-camera traffic research project.

## Repository map

| Path | Contents |
| --- | --- |
| `experiment/` | Runnable STRIDE architectures, evaluation and analysis scripts, 47 scene annotations, derived directions, detection caches, compact raw results, and YOLOv8n detector weights |
| `baselines/` | Project-written comparison scripts and third-party baseline recovery metadata |
| `results/` | Polar R-CNN comparison records, baseline outputs, manuscript figures, and representative visual results |
| `samples/` | One input video and one complete STRIDE-R output example |
| `paper/final_journal_submission/` | Final IJIT LaTeX source, standalone Overleaf source, matching figures, response to reviewers, and compiled preview |
| `paper/conference_6page/` | Preserved six-page conference source package |
| `paper/earlier_drafts/` | Selected earlier manuscript sources and the originally submitted journal copy |
| `docs/` | Research audit, data notes, preservation inventory, and checksums |

## Quick start

1. Install Python 3.10 or compatible and create a virtual environment.
2. Run `pip install -r requirements.txt`.
3. Download UA-DETRAC as described in `docs/DATA_AND_MODELS.md`, or use the preserved detection caches for cache-based analyses.
4. Run a single configuration with:

```powershell
cd experiment
python evaluate_all.py --scene MVI_40213 --arch STRIDE_R
```

5. Recreate the aggregate evidence with:

```powershell
python analyze_stride_r_study.py
python analyze_journal_revision.py
```

The scripts are historical research artifacts. Their reported results are preserved under `experiment/results/`; rerunning detector-dependent experiments requires the original UA-DETRAC frames.

## Primary evaluated method

`experiment/architectures/STRIDE_R.py` is the revised direction-layered method used for the strongest ablation evidence. `STRIDE.py` is the earlier STRIDE implementation. Other files in `experiment/architectures/` are retained controls, adaptations, and optional reliability experiments.

## Important scope note

The repository preserves the evidence used in the manuscript, but it does not redistribute the full UA-DETRAC image corpus, third-party source repositories, CUDA/PyTorch installations, or a partial failed checkpoint download. Those items are reproducible or separately licensed and are documented in `docs/DATA_AND_MODELS.md` and `docs/PRESERVATION_INVENTORY.md`.
