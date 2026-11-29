# Evaluation: A5_960_v8n_s0 (val)

- weights: `runs/A5_960_v8n_s0/weights/best.pt` (SHA-256 `b15f691eaf710c76...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 960, matching IoU >= 0.5, confidence **0.21** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.7)

mAP50 = **0.5293**, mAP50-95 = **0.2633**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5555 | 0.3009 |
| D10 | 0.5326 | 0.2529 |
| D20 | 0.6018 | 0.3062 |
| D40 | 0.4271 | 0.1934 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5862, R = 0.5049

## Operating point (conf 0.21, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1975 | 1440 | 1919 | 0.5783 | 0.5072 | 0.5404 |
| D10 | 910 | 673 | 861 | 0.5749 | 0.5138 | 0.5426 |
| D20 | 884 | 543 | 706 | 0.6195 | 0.5560 | 0.5860 |
| D40 | 373 | 272 | 607 | 0.5783 | 0.3806 | 0.4591 |
| overall | 4142 | 2928 | 4093 | 0.5859 | 0.5030 | 0.5413 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 157 | 0.0717 | - | - |
| defective | 3557 | 2995 | 0.8420 | 2630 | 0.7394 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 298 | 207 | 149 | 0.5901 | 0.6667 | 0.6261 | 0.1410 |
| China_MotorBike | 293 | 443 | 417 | 152 | 0.5151 | 0.7445 | 0.6089 | 0.0000 |
| Czech | 424 | 90 | 76 | 186 | 0.5422 | 0.3261 | 0.4072 | 0.0570 |
| India | 1156 | 343 | 279 | 558 | 0.5514 | 0.3807 | 0.4504 | 0.0739 |
| Japan | 1574 | 1236 | 829 | 1246 | 0.5985 | 0.4980 | 0.5437 | 0.1085 |
| Norway | 1222 | 684 | 521 | 1341 | 0.5676 | 0.3378 | 0.4235 | 0.0501 |
| United_States | 720 | 1048 | 599 | 461 | 0.6363 | 0.6945 | 0.6641 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5413 at conf 0.21.
