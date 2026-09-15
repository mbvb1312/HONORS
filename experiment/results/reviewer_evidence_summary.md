# Reviewer Evidence Summary

## Frozen component evidence

- Swept support raises recall-aware IoU from 0.381 to 0.582.
- Purity filtering raises region F1 from 0.664 to 0.842 and reduces lane-count MAE from 2.70 to 0.70.

## Optional operational check

- Severe-failure AUROC: 0.718 to 0.950.
- Severe failures screened at 40/47 accepted: 4/7 to 5/7.
- Mean check time: 0.022 s.
- The bootstrap interval for the AUROC improvement crosses zero; the check is operationally useful but exploratory.

## Scalability

- Full-video region F1 on the 12-scene controlled subset: 0.825.
- Fresh-detector half-scale and three-quarter-scale pilot F1: 0.667 and 0.667.
- The resolution result is a three-scene density-stratified pilot, not a dataset-wide generalization claim.

## Modern DL comparison

- Polar R-CNN boundary F1 at 20 px: 0.050.
- STRIDE boundary F1 at 20 px: 0.428.
- This is a zero-shot shared-boundary diagnostic, not a comparison of native CULane/TuSimple and STRIDE metrics.
