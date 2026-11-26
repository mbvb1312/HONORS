"""Trace statistical reporting to frozen records without changing any results."""
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
study = json.loads((ROOT / "experiment/results/stride_r_study_analysis.json").read_text())
journal = json.loads((ROOT / "experiment/results/journal_revision_evidence.json").read_text())
family = [{"contrast":k, **v} for k,v in study["paired_comparisons"].items()]
assert len(family) == 10
factorial = journal["factorial"]["paired_contrasts"]
denominators = {k:sum(r.get("direction_error_directed_deg") is not None for r in rows)
                for k,rows in study["records"].items()}
new = {}
for key in ("N1_with_N2", "N2_without_N1"):
    for metric in ("region_f1", "recall_aware_iou", "lane_count_error"):
        new[key+"/"+metric] = factorial[key][metric]
primary = study["records"]["STRIDE_R_PURITY"]
report = {"existing_holm_family":family, "additional_descriptive_paired_contrasts":new,
          "finite_direction_scene_counts":denominators,
          "primary_records_with_runtime":sum(r.get("runtime_seconds") is not None for r in primary),
          "independent_camera_test":"not established; trustworthy camera-location grouping not present in records",
          "bootstrap_source":"existing factorial records; seed 20260812, 10000 samples"}
(HERE / "statistical_reporting_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k != "existing_holm_family"}, indent=2))
