# Evaluation: A5_960_v8n_s0 (val)

- weights: `runs/A5_960_v8n_s0/weights/best.pt` (SHA-256 `b15f691eaf710c76...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 960, matching IoU >= 0.5, confidence **0.20** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.6)

mAP50 = **0.5456**, mAP50-95 = **0.2646**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5686 | 0.3019 |
| D10 | 0.5517 | 0.2541 |
| D20 | 0.6219 | 0.3078 |
| D40 | 0.4403 | 0.1944 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5995, R = 0.5197

## Operating point (conf 0.20, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1995 | 1331 | 1899 | 0.5998 | 0.5123 | 0.5526 |
| D10 | 915 | 601 | 856 | 0.6036 | 0.5167 | 0.5567 |
| D20 | 896 | 471 | 694 | 0.6554 | 0.5635 | 0.6060 |
| D40 | 383 | 253 | 597 | 0.6022 | 0.3908 | 0.4740 |
| overall | 4189 | 2656 | 4046 | 0.6120 | 0.5087 | 0.5556 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 169 | 0.0772 | - | - |
| defective | 3557 | 3025 | 0.8504 | 2650 | 0.7450 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 301 | 179 | 146 | 0.6271 | 0.6734 | 0.6494 | 0.1410 |
| China_MotorBike | 293 | 442 | 301 | 153 | 0.5949 | 0.7429 | 0.6607 | 0.0000 |
| Czech | 424 | 92 | 76 | 184 | 0.5476 | 0.3333 | 0.4144 | 0.0684 |
| India | 1156 | 355 | 259 | 546 | 0.5782 | 0.3940 | 0.4686 | 0.0781 |
| Japan | 1574 | 1248 | 779 | 1234 | 0.6157 | 0.5028 | 0.5536 | 0.1138 |
| Norway | 1222 | 693 | 513 | 1332 | 0.5746 | 0.3422 | 0.4290 | 0.0555 |
| United_States | 720 | 1058 | 549 | 451 | 0.6584 | 0.7011 | 0.6791 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5556 at conf 0.20.
