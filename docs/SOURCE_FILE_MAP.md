# Source file map

This map records where the preserved material came from in the final local workspace.

| Repository path | Original workspace source |
| --- | --- |
| `experiment/architectures/` | `GYM/architectures/` |
| `experiment/*.py`, `experiment/*.ps1` | Final experiment drivers in `GYM/` |
| `experiment/ground_truth/` | `GYM/ground_truth/` |
| `experiment/derived_directions/` | `GYM/derived_directions/` |
| `experiment/detection_cache/` | `GYM/detection_cache/` |
| `experiment/results/` | Non-image records from `GYM/results/` |
| `src/legacy/` | Earlier root-level architecture and evaluation scripts |
| `baselines/scripts/` | Project-written scripts from `ACCEPTANCE/dl_comparison/` |
| `results/baseline_comparisons/` | Stored learned-method and MRLL comparison outputs |
| `results/paper_figures/` | Figures referenced by the final journal source |
| `paper/final_journal_submission/` | Final official-title, ten-page IJIT revision package dated 2026-08-23 |
| `paper/conference_6page/` | Final six-page Overleaf package dated 2026-07-29 |
| `samples/input/` | Local representative MP4 used during development |
| `samples/output/MVI_40213_STRIDE_R/` | Full visual and numeric output for one representative scene |

The organized copy intentionally changes local directory names. Portable dataset paths use `STRIDE_DETRAC_ROOT`; details are in `DATA_AND_MODELS.md`.

