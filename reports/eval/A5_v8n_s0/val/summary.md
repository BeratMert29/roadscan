# Evaluation: A5_v8n_s0 (val)

- weights: `runs/A5_v8n_s0/weights/best.pt` (SHA-256 `745dc8d18a64d461...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.19** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.6)

mAP50 = **0.5265**, mAP50-95 = **0.2601**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5382 | 0.2822 |
| D10 | 0.5412 | 0.2580 |
| D20 | 0.6198 | 0.3161 |
| D40 | 0.4068 | 0.1842 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5887, R = 0.4998

## Operating point (conf 0.19, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1934 | 1394 | 1960 | 0.5811 | 0.4967 | 0.5356 |
| D10 | 908 | 654 | 863 | 0.5813 | 0.5127 | 0.5449 |
| D20 | 900 | 516 | 690 | 0.6356 | 0.5660 | 0.5988 |
| D40 | 361 | 257 | 619 | 0.5841 | 0.3684 | 0.4518 |
| overall | 4103 | 2821 | 4132 | 0.5926 | 0.4982 | 0.5413 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 187 | 0.0854 | - | - |
| defective | 3557 | 3018 | 0.8485 | 2632 | 0.7399 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 305 | 178 | 142 | 0.6315 | 0.6823 | 0.6559 | 0.1923 |
| China_MotorBike | 293 | 447 | 238 | 148 | 0.6526 | 0.7513 | 0.6984 | 0.2143 |
| Czech | 424 | 82 | 79 | 194 | 0.5093 | 0.2971 | 0.3753 | 0.0760 |
| India | 1156 | 347 | 283 | 554 | 0.5508 | 0.3851 | 0.4533 | 0.0921 |
| Japan | 1574 | 1267 | 846 | 1215 | 0.5996 | 0.5105 | 0.5515 | 0.1376 |
| Norway | 1222 | 561 | 415 | 1464 | 0.5748 | 0.2770 | 0.3739 | 0.0419 |
| United_States | 720 | 1094 | 782 | 415 | 0.5832 | 0.7250 | 0.6464 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5413 at conf 0.19.
