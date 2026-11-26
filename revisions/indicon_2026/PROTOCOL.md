# Additional evidence protocol

Frozen before the first MRLL execution on 16 October 2026.

- Keep the 47-scene corpus and primary STRIDE width 0.65, purity 0.60, 12 bins, and 25-degree merge unchanged.
- Use upstream MRLL commit e66074ccd07f7e982a601a71a708cffae2e1dfb2 without changing lane-estimation logic. Supply the existing shared YOLOv8n vehicle detections. This is an adapted downstream comparison, not the original YOLOv7/car-only complete system: the cache contains vehicle classes 2, 3, 5, and 7 without per-box class IDs.
- Use the existing three-scene pilot MVI_39051, MVI_40192, and MVI_40793 for technical feasibility, then attempt all 47 scenes if executable. Do not select scenes or configurations based on favorable scores.
- Invoke the published lane-learning core once on all available clip evidence, rather than reproduce its live 60-second scheduling/stopping policy. Preserve its internal thresholds, ROI selection, lane fitting, and direction procedure. Set the status-only vehicle-count threshold to the CLI default 120.
- A runtime-only NumPy compatibility alias maps removed np.float to float. Preserve all upstream files and record hashes.
- Compare the union of predicted lane/region support against the union of the existing annotation polygons. Unioning removes the mismatch between individual physical lanes and direction-conditioned road-use regions. Report full-image support IoU and boundary F1 at 10/20 pixels. Also report the fraction of reference support inside MRLL's automatically selected ROIs; do not hide missing coverage by scoring only successful ROIs.
- Do not compare MRLL's two native direction signs against arbitrary circular headings, or claim an equivalent native region-count metric. This is a closer-view shared-support diagnostic, not proof of complete native-task equivalence or DL superiority.
- Save every completed output, empty output, exception, and timeout. An exception is a software feasibility failure, not an accuracy-zero result. Never silently omit failures from an aggregate. Publish all prespecified valid results if a scientific comparison is reported, regardless of ranking.
- CPU lane-stage timings include diagnostic export and are not end-to-end detector timings. New timing claims must distinguish them from the prior GPU pilot.
- For external-camera testing, prefer an attributable public static-camera sequence not in the development corpus. Run frozen settings without retuning. Foreground masks are not road-use polygon labels; absent suitable ground truth, label results qualitative only.

The previous submission folder is preserved. Further manuscript corrections must describe executed code and completed evidence, not promised future experiments.
