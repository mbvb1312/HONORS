# STRIDE Optional Reliability Comparison

The optional check changes only the abstention score. It must not change lane regions, directions, or evaluation metrics.

| Measure | CFPT baseline | Optional EOC |
|---|---:|---:|
| Scenes | 47 | 47 |
| Severe-failure AUROC | 0.7179 | 0.9500 |
| Severe-failure average precision | 0.3399 | 0.8394 |
| Failures rejected at 40/47 accepted | 4/7 | 5/7 |
| Accepted-set mean recall-aware IoU | 0.5890 | 0.5996 |
| Score/IoU Spearman rho | 0.4039 | 0.7263 |
| Mean optional-check runtime | - | 0.021569 s |

Prediction differences: **0**

Decision: **KEEP**

This is an exploratory internal decision study. The score is not a lane-inference accuracy metric.
