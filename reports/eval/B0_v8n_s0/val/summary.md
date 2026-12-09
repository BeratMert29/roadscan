# Evaluation: B0_v8n_s0 (val)

- weights: `runs/B0_v8n_s0/weights/best.pt` (SHA-256 `2e10e8601ab2bf97...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.24** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.6)

mAP50 = **0.3994**, mAP50-95 = **0.1746**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.3842 | 0.1833 |
| D10 | 0.4276 | 0.1808 |
| D20 | 0.4992 | 0.2252 |
| D40 | 0.2864 | 0.1090 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5164, R = 0.4043

## Operating point (conf 0.24, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1553 | 1329 | 2341 | 0.5389 | 0.3988 | 0.4584 |
| D10 | 746 | 568 | 1025 | 0.5677 | 0.4212 | 0.4836 |
| D20 | 812 | 615 | 778 | 0.5690 | 0.5107 | 0.5383 |
| D40 | 256 | 238 | 724 | 0.5182 | 0.2612 | 0.3474 |
| overall | 3367 | 2750 | 4868 | 0.5504 | 0.4089 | 0.4692 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 220 | 0.1005 | - | - |
| defective | 3557 | 2822 | 0.7934 | 2335 | 0.6565 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 271 | 229 | 176 | 0.5420 | 0.6063 | 0.5723 | 0.2821 |
| China_MotorBike | 293 | 424 | 297 | 171 | 0.5881 | 0.7126 | 0.6444 | 0.4286 |
| Czech | 424 | 81 | 95 | 195 | 0.4602 | 0.2935 | 0.3584 | 0.1217 |
| India | 1156 | 267 | 262 | 634 | 0.5047 | 0.2963 | 0.3734 | 0.0711 |
| Japan | 1574 | 1134 | 982 | 1348 | 0.5359 | 0.4569 | 0.4933 | 0.1852 |
| Norway | 1222 | 216 | 219 | 1809 | 0.4966 | 0.1067 | 0.1756 | 0.0528 |
| United_States | 720 | 974 | 666 | 535 | 0.5939 | 0.6455 | 0.6186 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.4692 at conf 0.24.
