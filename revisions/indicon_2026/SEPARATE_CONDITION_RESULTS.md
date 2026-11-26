# Separate Traffic Activity and Weather Results

same 47 scenes; first 300 source frames, two repeats, stride 1, batch 16, 720x405 frames, YOLO input 640

global full-clip mean detections/processed frame, rank thirds 16/16/15; activity proxy, not ground-truth physical traffic density

Accuracy uses complete clips; runtime uses fixed 300-frame prefixes. Runtime includes JPEG reads through final region inference, but excludes model loading, warmup and exports.

## Traffic activity

| Condition | Scenes | R-IoU | F1@.05 | 300 frames seconds | FPS | Peak RSS MiB | CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 16 | 0.590 | 0.879 | 3.97 | 75.6 | 1414.4 | 214.8 |
| medium | 16 | 0.587 | 0.867 | 4.00 | 74.9 | 1425.2 | 214.8 |
| high | 15 | 0.528 | 0.777 | 4.60 | 65.2 | 1420.0 | 215.3 |

## Weather and time of day

| Condition | Scenes | R-IoU | F1@.05 | 300 frames seconds | FPS | Peak RSS MiB | CUDA MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cloudy | 21 | 0.591 | 0.840 | 4.27 | 70.3 | 1420.0 | 215.3 |
| night | 13 | 0.510 | 0.851 | 4.05 | 74.1 | 1414.4 | 214.8 |
| rainy | 4 | 0.730 | 0.875 | 4.00 | 74.9 | 1425.2 | 214.8 |
| sunny | 9 | 0.532 | 0.819 | 4.26 | 70.5 | 1413.1 | 214.8 |
