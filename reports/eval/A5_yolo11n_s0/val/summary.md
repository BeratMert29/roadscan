# Evaluation: A5_yolo11n_s0 (val)

- weights: `runs/A5_yolo11n_s0/weights/best.pt` (SHA-256 `48ce1aff04e60ec7...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.18** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.6)

mAP50 = **0.5178**, mAP50-95 = **0.2558**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5228 | 0.2733 |
| D10 | 0.5344 | 0.2576 |
| D20 | 0.6198 | 0.3160 |
| D40 | 0.3943 | 0.1764 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5878, R = 0.4943

## Operating point (conf 0.18, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1874 | 1351 | 2020 | 0.5811 | 0.4813 | 0.5265 |
| D10 | 881 | 600 | 890 | 0.5949 | 0.4975 | 0.5418 |
| D20 | 884 | 465 | 706 | 0.6553 | 0.5560 | 0.6016 |
| D40 | 320 | 219 | 660 | 0.5937 | 0.3265 | 0.4213 |
| overall | 3959 | 2635 | 4276 | 0.6004 | 0.4808 | 0.5340 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 161 | 0.0735 | - | - |
| defective | 3557 | 2977 | 0.8369 | 2606 | 0.7326 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 290 | 181 | 157 | 0.6157 | 0.6488 | 0.6318 | 0.1923 |
| China_MotorBike | 293 | 435 | 228 | 160 | 0.6561 | 0.7311 | 0.6916 | 0.0000 |
| Czech | 424 | 87 | 57 | 189 | 0.6042 | 0.3152 | 0.4143 | 0.0570 |
| India | 1156 | 331 | 257 | 570 | 0.5629 | 0.3674 | 0.4446 | 0.0753 |
| Japan | 1574 | 1230 | 754 | 1252 | 0.6200 | 0.4956 | 0.5508 | 0.1138 |
| Norway | 1222 | 521 | 438 | 1504 | 0.5433 | 0.2573 | 0.3492 | 0.0460 |
| United_States | 720 | 1065 | 720 | 444 | 0.5966 | 0.7058 | 0.6466 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5340 at conf 0.18.
