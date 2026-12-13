# Evaluation: A5_v8s_s0 (val)

- weights: `runs/A5_v8s_s0/weights/best.pt` (SHA-256 `4dad6052611c5345...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.20** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.6)

mAP50 = **0.5541**, mAP50-95 = **0.2754**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5627 | 0.3019 |
| D10 | 0.5619 | 0.2714 |
| D20 | 0.6342 | 0.3224 |
| D40 | 0.4574 | 0.2062 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.6262, R = 0.5176

## Operating point (conf 0.20, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 2051 | 1411 | 1843 | 0.5924 | 0.5267 | 0.5576 |
| D10 | 959 | 623 | 812 | 0.6062 | 0.5415 | 0.5720 |
| D20 | 904 | 486 | 686 | 0.6504 | 0.5686 | 0.6067 |
| D40 | 397 | 254 | 583 | 0.6098 | 0.4051 | 0.4868 |
| overall | 4311 | 2774 | 3924 | 0.6085 | 0.5235 | 0.5628 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 172 | 0.0786 | - | - |
| defective | 3557 | 3078 | 0.8653 | 2713 | 0.7627 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 320 | 159 | 127 | 0.6681 | 0.7159 | 0.6911 | 0.1282 |
| China_MotorBike | 293 | 458 | 207 | 137 | 0.6887 | 0.7697 | 0.7270 | 0.0000 |
| Czech | 424 | 97 | 82 | 179 | 0.5419 | 0.3514 | 0.4264 | 0.0798 |
| India | 1156 | 357 | 246 | 544 | 0.5920 | 0.3962 | 0.4747 | 0.0711 |
| Japan | 1574 | 1325 | 879 | 1157 | 0.6012 | 0.5338 | 0.5655 | 0.1349 |
| Norway | 1222 | 647 | 484 | 1378 | 0.5721 | 0.3195 | 0.4100 | 0.0528 |
| United_States | 720 | 1107 | 717 | 402 | 0.6069 | 0.7336 | 0.6643 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5628 at conf 0.20.
