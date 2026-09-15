# STRIDE-R Study Report

Generated: 2026-07-28T23:47:57.385504

## Coverage

| Architecture | Scenes | Recall-aware IoU | Region F1 | Axis cov. | Axis err. | Directed cov. | Directed err. | Lane-count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| STRIDE | 45 | 0.5474 | 0.8378 | 0.8685 | 5.88 | 0.8722 | 8.95 | 0.56 |
| STRIDE_CFPT | 47 | 0.5425 | 0.8191 | 0.8351 | 5.80 | 0.8706 | 5.16 | 0.66 |
| STRIDE_DCCS | 47 | 0.5252 | 0.8209 | 0.8138 | 5.74 | 0.8493 | 5.06 | 0.57 |
| STRIDE_R_POINT | 47 | 0.3810 | 0.5409 | 0.8387 | 8.19 | 0.8564 | 5.93 | 3.79 |
| STRIDE_R_SWEPT | 47 | 0.5816 | 0.6642 | 0.9433 | 8.12 | 0.9468 | 7.17 | 2.70 |
| STRIDE_R_PURITY | 47 | 0.5692 | 0.8422 | 0.8972 | 7.26 | 0.9078 | 5.94 | 0.70 |
| STRIDE_R | 47 | 0.5592 | 0.8340 | 0.8582 | 7.04 | 0.8865 | 5.71 | 0.57 |

## Statistical Assumptions

- Scenes are the independent experimental units.
- Comparisons are paired only where both methods have results.
- Recall-aware IoU assigns zero to unmatched ground-truth lanes.
- Direction error is conditional on a matched prediction; direction coverage is reported separately to expose abstention or missed lanes.
- Bootstrap intervals do not assume normally distributed scores.
- Shapiro-Wilk tests assess normality of paired differences.
- Paired t-tests and Wilcoxon signed-rank tests are both reported.
- Holm correction controls family-wise error across the planned component comparisons.
- Cohen's dz and rank-biserial correlation are effect sizes.
- Cached-run timing measures post-detection inference and excludes YOLO execution and cache construction.

## Paired Comparisons

### legacy STRIDE -> stabilized STRIDE-CFPT (recall-aware IoU)

- N: 45
- Nonzero paired differences: 43
- Left mean: 0.5474
- Right mean: 0.5544
- Mean difference: 0.0070
- Bootstrap 95% CI: [-0.014495638888888884, 0.03249124999999999]
- Shapiro-Wilk p for paired differences: 6.393e-12
- Paired t-test p: 0.572478
- Paired t-test Holm-adjusted p: 0.839803
- Wilcoxon p: 0.562172
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: 0.0848
- Rank-biserial correlation: 0.1015

### point -> swept support (recall-aware IoU)

- N: 47
- Nonzero paired differences: 47
- Left mean: 0.3810
- Right mean: 0.5816
- Mean difference: 0.2006
- Bootstrap 95% CI: [0.16372039893617021, 0.24306370124113477]
- Shapiro-Wilk p for paired differences: 0.000132
- Paired t-test p: 5.038e-13
- Paired t-test Holm-adjusted p: 4.534e-12
- Wilcoxon p: 1.421e-14
- Wilcoxon Holm-adjusted p: 1.421e-13
- Cohen dz: 1.4489
- Rank-biserial correlation: 1.0000

### swept -> purity (region F1)

- N: 47
- Nonzero paired differences: 30
- Left mean: 0.6642
- Right mean: 0.8422
- Mean difference: 0.1780
- Bootstrap 95% CI: [0.12390798326968538, 0.2331580446740021]
- Shapiro-Wilk p for paired differences: 0.001994
- Paired t-test p: 9.554e-08
- Paired t-test Holm-adjusted p: 7.643e-07
- Wilcoxon p: 4.246e-06
- Wilcoxon Holm-adjusted p: 3.397e-05
- Cohen dz: 0.9220
- Rank-biserial correlation: 0.9613

### swept -> purity (conditional directed error, deg)

- N: 45
- Nonzero paired differences: 4
- Left mean: 7.1694
- Right mean: 5.9394
- Mean difference: -1.2301
- Bootstrap 95% CI: [-3.7341599537037027, 0.39976666666666616]
- Shapiro-Wilk p for paired differences: 9.081e-14
- Paired t-test p: 0.279934
- Paired t-test Holm-adjusted p: 0.839803
- Wilcoxon p: 0.625000
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: -0.1631
- Rank-biserial correlation: -0.4000

### swept -> purity (lane-count absolute error)

- N: 47
- Nonzero paired differences: 30
- Left mean: 2.7021
- Right mean: 0.7021
- Mean difference: -2.0000
- Bootstrap 95% CI: [-2.6382978723404253, -1.4042553191489362]
- Shapiro-Wilk p for paired differences: 0.000101
- Paired t-test p: 1.032e-07
- Paired t-test Holm-adjusted p: 7.643e-07
- Wilcoxon p: 2.253e-06
- Wilcoxon Holm-adjusted p: 2.027e-05
- Cohen dz: -0.9187
- Rank-biserial correlation: -0.9849

### purity -> CFPT persistence (conditional directed error, deg)

- N: 43
- Nonzero paired differences: 0
- Left mean: 5.7112
- Right mean: 5.7112
- Mean difference: 0.0000
- Bootstrap 95% CI: [0.0, 0.0]
- Shapiro-Wilk p for paired differences: N/A
- Paired t-test p: N/A
- Paired t-test Holm-adjusted p: N/A
- Wilcoxon p: 1.000000
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: N/A
- Rank-biserial correlation: 0.0000

### purity -> CFPT persistence (directed coverage)

- N: 47
- Nonzero paired differences: 2
- Left mean: 0.9078
- Right mean: 0.8865
- Mean difference: -0.0213
- Bootstrap 95% CI: [-0.05319148936170213, 0.0]
- Shapiro-Wilk p for paired differences: 1.629e-14
- Paired t-test p: 0.159520
- Paired t-test Holm-adjusted p: 0.797600
- Wilcoxon p: 0.500000
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: -0.2086
- Rank-biserial correlation: -1.0000

### purity -> CFPT persistence (recall-aware IoU)

- N: 47
- Nonzero paired differences: 4
- Left mean: 0.5692
- Right mean: 0.5592
- Mean difference: -0.0100
- Bootstrap 95% CI: [-0.022636648936170217, -0.0004758865248226946]
- Shapiro-Wilk p for paired differences: 8.456e-14
- Paired t-test p: 0.084198
- Paired t-test Holm-adjusted p: 0.505187
- Wilcoxon p: 0.125000
- Wilcoxon Holm-adjusted p: 0.875000
- Cohen dz: -0.2575
- Rank-biserial correlation: -1.0000

### exploratory continuity stitching (lane-count absolute error)

- N: 47
- Nonzero paired differences: 5
- Left mean: 0.6596
- Right mean: 0.5745
- Mean difference: -0.0851
- Bootstrap 95% CI: [-0.2765957446808511, 0.06382978723404255]
- Shapiro-Wilk p for paired differences: 1.101e-12
- Paired t-test p: 0.322542
- Paired t-test Holm-adjusted p: 0.839803
- Wilcoxon p: 0.500000
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: -0.1459
- Rank-biserial correlation: -0.4667

### exploratory continuity stitching (recall-aware IoU)

- N: 47
- Nonzero paired differences: 5
- Left mean: 0.5425
- Right mean: 0.5252
- Mean difference: -0.0173
- Bootstrap 95% CI: [-0.04715890957446809, 0.003010053191489322]
- Shapiro-Wilk p for paired differences: 5.691e-14
- Paired t-test p: 0.205124
- Paired t-test Holm-adjusted p: 0.820495
- Wilcoxon p: 0.625000
- Wilcoxon Holm-adjusted p: 1.000000
- Cohen dz: -0.1875
- Rank-biserial correlation: -0.3333

## Scalability

- post_detection_runtime_vs_frames: `{'n': 47, 'rho': 0.2179368581706808, 'p': 0.14112303612018953}`
- post_detection_runtime_vs_detection_density: `{'n': 47, 'rho': 0.3895698427382054, 'p': 0.006795793890797634}`
- accuracy_vs_frames: `{'n': 47, 'rho': 0.27327396967753714, 'p': 0.06308739691019374}`
- accuracy_vs_detection_density: `{'n': 47, 'rho': -0.30608233117483813, 'p': 0.03640271568539136}`
- tested_resolutions: `['960x540']`

## Selective Reliability

- Evaluated scenes: 47
- Accepted scenes: 40
- Coverage: 0.8511
- Mean error on all scenes: 0.4575
- Mean error on accepted scenes: 0.4110
- Mean direction error on all scenes: 5.16
- Mean direction error on accepted scenes: 4.99
- Mean direction coverage on all scenes: 0.8706
- Mean direction coverage on accepted scenes: 0.9417
- Severe-failure definition: IoU < 0.25 or directed coverage < 0.50 or official-track directed error > 20 degrees
- Severe failures: 7
- Severe failures rejected: 4
- Severe-failure rejection rate: 0.5714
- Confidence/IoU Spearman: `{'n': 47, 'rho': 0.4039084181313599, 'p': 0.0048694125950325485}`
- Severe-failure AUROC: 0.7179
- Discrete risk-coverage area: 0.3806

| Reliability threshold | Accepted | Coverage | Mean error | Severe failures rejected |
|---:|---:|---:|---:|---:|
| 0.40 | 47 | 1.0000 | 0.4575 | 0.0000 |
| 0.45 | 44 | 0.9362 | 0.4478 | 0.0000 |
| 0.50 | 40 | 0.8511 | 0.4110 | 0.5714 |
| 0.55 | 34 | 0.7234 | 0.4128 | 0.5714 |
| 0.60 | 22 | 0.4681 | 0.3648 | 0.8571 |
| 0.65 | 13 | 0.2766 | 0.3789 | 0.8571 |
| 0.70 | 12 | 0.2553 | 0.3810 | 0.8571 |

## Worst STRIDE-CFPT Scenes

- MVI_40141: IoU=0.0000, coverage=0.000, predicted=0, GT=2
- MVI_40761: IoU=0.1487, coverage=0.333, predicted=1, GT=3
- MVI_40152: IoU=0.1831, coverage=0.500, predicted=5, GT=2
- MVI_39501: IoU=0.2064, coverage=0.333, predicted=1, GT=3
- MVI_39361: IoU=0.2416, coverage=1.000, predicted=3, GT=2
- MVI_40863: IoU=0.2468, coverage=1.000, predicted=2, GT=1
- MVI_63563: IoU=0.2660, coverage=0.500, predicted=1, GT=2
- MVI_63552: IoU=0.2762, coverage=0.500, predicted=1, GT=2
- MVI_40714: IoU=0.2791, coverage=0.750, predicted=3, GT=4
- MVI_39861: IoU=0.3118, coverage=0.500, predicted=2, GT=2
