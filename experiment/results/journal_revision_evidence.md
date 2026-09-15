# IJIT Major-Revision Evidence

## Factorial component isolation

| Configuration | N | Recall-IoU | Region F1 | Count MAE | Directed coverage | Directed error |
|---|---:|---:|---:|---:|---:|---:|
| Narrow 0.16w | 47 | 0.381 | 0.541 | 3.79 | 0.856 | 5.93 deg |
| Narrow + purity | 47 | 0.377 | 0.718 | 1.32 | 0.846 | 6.15 deg |
| Wide 0.65w | 47 | 0.582 | 0.664 | 2.70 | 0.947 | 7.17 deg |
| Wide + purity | 47 | 0.569 | 0.842 | 0.70 | 0.908 | 5.94 deg |

## Official weather groups

| Weather | N | Recall-IoU | Region F1 | Count MAE | Directed coverage | Directed error |
|---|---:|---:|---:|---:|---:|---:|
| cloudy | 21 | 0.591 | 0.840 | 0.76 | 0.952 | 5.34 deg |
| night | 13 | 0.510 | 0.851 | 0.54 | 0.821 | 7.51 deg |
| rainy | 4 | 0.730 | 0.875 | 0.50 | 1.000 | 4.24 deg |
| sunny | 9 | 0.532 | 0.819 | 0.89 | 0.889 | 6.02 deg |

## Fresh-detector runtime pilot

| Scene | Frames | Resolution | Detector s | Post s | Total s | End-to-end FPS |
|---|---:|---:|---:|---:|---:|---:|
| MVI_39051 | 1120 | 720x405 | 18.64 | 0.54 | 19.18 | 58.4 |
| MVI_40192 | 2195 | 720x405 | 18.74 | 4.25 | 22.99 | 95.5 |
| MVI_40793 | 1960 | 720x405 | 33.65 | 3.79 | 37.44 | 52.3 |

Aggregate end-to-end throughput: 66.3 FPS.

All means use scenes as the experimental unit. Direction error is conditional on a matched high-confidence directed reference; directed coverage is reported separately.
