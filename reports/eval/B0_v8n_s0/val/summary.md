# Evaluation: B0_v8n_s0 (val)

- weights: `runs/B0_v8n_s0/weights/best.pt` (SHA-256 `2e10e8601ab2bf97...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.24** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.7)

mAP50 = **0.3876**, mAP50-95 = **0.1740**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.3752 | 0.1829 |
| D10 | 0.4134 | 0.1801 |
| D20 | 0.4838 | 0.2247 |
| D40 | 0.2782 | 0.1082 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5076, R = 0.3938

## Operating point (conf 0.24, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1560 | 1514 | 2334 | 0.5075 | 0.4006 | 0.4478 |
| D10 | 753 | 650 | 1018 | 0.5367 | 0.4252 | 0.4745 |
| D20 | 817 | 717 | 773 | 0.5326 | 0.5138 | 0.5230 |
| D40 | 258 | 263 | 722 | 0.4952 | 0.2633 | 0.3438 |
| overall | 3388 | 3144 | 4847 | 0.5187 | 0.4114 | 0.4589 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 220 | 0.1005 | - | - |
| defective | 3557 | 2822 | 0.7934 | 2348 | 0.6601 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 272 | 278 | 175 | 0.4945 | 0.6085 | 0.5456 | 0.2821 |
| China_MotorBike | 293 | 426 | 394 | 169 | 0.5195 | 0.7160 | 0.6021 | 0.4286 |
| Czech | 424 | 82 | 105 | 194 | 0.4385 | 0.2971 | 0.3542 | 0.1217 |
| India | 1156 | 268 | 281 | 633 | 0.4882 | 0.2974 | 0.3697 | 0.0711 |
| Japan | 1574 | 1143 | 1098 | 1339 | 0.5100 | 0.4605 | 0.4840 | 0.1852 |
| Norway | 1222 | 216 | 237 | 1809 | 0.4768 | 0.1067 | 0.1743 | 0.0528 |
| United_States | 720 | 981 | 751 | 528 | 0.5664 | 0.6501 | 0.6054 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.4589 at conf 0.24.
