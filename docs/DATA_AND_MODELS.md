# Data and model recovery

## UA-DETRAC

The 47 manually prepared LabelMe files are preserved in `experiment/ground_truth/`. The raw UA-DETRAC image corpus is not copied into this repository because it is a large third-party dataset. Obtain it from the official UA-DETRAC distribution and place the scene directories under:

```text
data/UA-DETRAC/DETRAC-Images/MVI_20011/img00001.jpg
data/UA-DETRAC/DETRAC-Images/...
```

Alternatively, set `STRIDE_DETRAC_ROOT` to the directory containing the `MVI_*` scene folders. The experiment runner and the collected INDICON runtime scripts read this variable. Raw-frame detector runs require that dataset; cache-only replay does not.

## Preserved detector assets

- `experiment/yolov8n.pt`: detector weights used by the STRIDE pipeline.
- `experiment/detection_cache/`: compressed detections used to avoid repeated detector inference.

## Polar R-CNN

The project-written cross-view evaluation scripts and their output are preserved. Restore the upstream implementation from `https://github.com/ShqWW/PolarRCNN` and download `polarrcnn_culane_r18.pth` from its release page. Place them beside the comparison script under `baselines/third_party/PolarRCNN/` and `baselines/weights/` if rerunning the learned baseline.

## Other baseline implementations

The following implementations were inspected or attempted during baseline work. They are not vendored because they are third-party projects:

- LaneATT: `https://github.com/lucastabelini/LaneATT`
- LSTR: `https://github.com/liuruijin17/LSTR`
- Multiple-ROI lane learning (MRLL): `https://github.com/qiumei1101/Multiple_ROI_lane_learning_system_for_Highway`
- Ultra-Fast Lane Detection: `https://github.com/cfzd/Ultra-Fast-Lane-Detection`

For the completed shared-detector MRLL comparison, restore its repository into
`baselines/third_party/MRLL` at commit
`e66074ccd07f7e982a601a71a708cffae2e1dfb2`.
The protocol, upstream file hashes and all 47 completed comparisons are under
`revisions/indicon_2026/`. The older MRLL records elsewhere in the archive are
not substitutes for this explicitly adapted comparison.

The original weather analysis reads UA-DETRAC XML annotations, using the
standard train/test annotation directories beneath `data/UA-DETRAC/`.
The collected revision scripts use the preserved official condition labels in
`revisions/indicon_2026/per_video_scores_47.csv`, so their grouped summaries
can be regenerated without those XML files.

Published metrics from different datasets or task definitions must not be merged with the same-annotation cross-view diagnostic as if they were native-task rankings.

