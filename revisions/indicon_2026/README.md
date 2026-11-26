# INDICON 2026 experiment evidence

These experiments were carried out for the October conference revision.
The scripts were collected into this repository in November. Path changes
point to `experiment/` instead of the original local `GYM/` directory;
architecture code, settings and recorded scores are unchanged.

| Study | Protocol and records |
| --- | --- |
| Nine settings on 47 scenes | `PARAMETER_SENSITIVITY/summary.json` and `scenes/` |
| Shared-detector MRLL | `PROTOCOL.md`, `comparison_manifest.json`, `comparison_summary.json`, `MRLL/*/comparison.json` |
| 94 timing runs | `runtime_all47_protocol.json`, `fresh_runtime_all47_summary.json`, `FRESH_RUNTIME_ALL47/*/timing.json` |
| Activity and weather | `separate_condition_summary.json` and CSV files |
| Statistical reporting | `statistical_reporting_audit.json` |

Install root `requirements.txt`, then run from this directory:

```powershell
python run_parameter_sensitivity.py --count 47
python summarize_separate_conditions.py
python summarize_additional_evidence.py
```

Sensitivity uses the included detection caches, annotations and derived
directions. Saved records are reused. For an independent replay, run
`python scripts/verify_submission.py --replay-scene MVI_20011` from the repo root.

For fresh detector timing, set `STRIDE_DETRAC_ROOT` to the raw frame directory
and use CUDA-enabled PyTorch:

```powershell
python run_all_scene_runtime.py
```

Saved timing records are reused. Archive them outside the repository before
measuring a new machine; retain hardware and protocol labels with new results.

For MRLL, recover upstream commit `e66074ccd07f7e982a601a71a708cffae2e1dfb2`
into `baselines/third_party/MRLL` as described in `docs/DATA_AND_MODELS.md`:

```powershell
python run_mrll_shared_detector.py --scene MVI_40192
```

Its original lane core and thresholds are retained; shared vehicle input and
the execution schedule are adapted as documented in `PROTOCOL.md`. Saved
comparisons are reused. External-camera demonstration media are not needed for
the accepted paper's numerical tables.

All 47 scenes are from UA-DETRAC. Weather and activity groups are not independent
camera validation. Activity is defined by detector observations per processed
frame, not calibrated physical density. Night is time of day, not weather;
there is no winter category. Accuracy uses complete saved clips, whereas timing
uses 300-frame prefixes at 720 by 405, stride 1, input size 640 and batch size 16.
