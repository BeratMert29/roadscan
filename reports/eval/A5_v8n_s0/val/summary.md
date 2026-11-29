# Evaluation: A5_v8n_s0 (val)

- weights: `runs/A5_v8n_s0/weights/best.pt` (SHA-256 `745dc8d18a64d461...`)
- images: 5746 (2189 defect-free), boxes: 8235
- imgsz 640, matching IoU >= 0.5, confidence **0.22** (selected_on_val_max_micro_f1)

## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU 0.7)

mAP50 = **0.5120**, mAP50-95 = **0.2591**

| class | AP50 | AP50-95 |
|---|---|---|
| D00 | 0.5242 | 0.2812 |
| D10 | 0.5235 | 0.2574 |
| D20 | 0.6059 | 0.3153 |
| D40 | 0.3943 | 0.1823 |

Ultralytics P/R at its internal F1-optimal confidence (not our operating point): P = 0.5912, R = 0.4828

## Operating point (conf 0.22, IoU match 0.5)

| class | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|
| D00 | 1834 | 1286 | 2060 | 0.5878 | 0.4710 | 0.5230 |
| D10 | 850 | 589 | 921 | 0.5907 | 0.4800 | 0.5296 |
| D20 | 860 | 483 | 730 | 0.6404 | 0.5409 | 0.5864 |
| D40 | 333 | 231 | 647 | 0.5904 | 0.3398 | 0.4313 |
| overall | 3877 | 2589 | 4358 | 0.5996 | 0.4708 | 0.5274 |

## Image level

| group | images | with prediction | rate | with TP | TP rate |
|---|---|---|---|---|---|
| defect-free (false alarm) | 2189 | 153 | 0.0699 | - | - |
| defective | 3557 | 2912 | 0.8187 | 2537 | 0.7132 |

## Per source

| source | images | TP | FP | FN | precision | recall | F1 | false-alarm rate |
|---|---|---|---|---|---|---|---|---|
| China_Drone | 357 | 290 | 177 | 157 | 0.6210 | 0.6488 | 0.6346 | 0.1410 |
| China_MotorBike | 293 | 430 | 252 | 165 | 0.6305 | 0.7227 | 0.6735 | 0.2143 |
| Czech | 424 | 72 | 65 | 204 | 0.5255 | 0.2609 | 0.3487 | 0.0570 |
| India | 1156 | 319 | 250 | 582 | 0.5606 | 0.3541 | 0.4340 | 0.0739 |
| Japan | 1574 | 1193 | 751 | 1289 | 0.6137 | 0.4807 | 0.5391 | 0.1243 |
| Norway | 1222 | 513 | 364 | 1512 | 0.5849 | 0.2533 | 0.3535 | 0.0325 |
| United_States | 720 | 1060 | 730 | 449 | 0.5922 | 0.7025 | 0.6426 | n/a |

Sweep: conf grid 0.01..0.95 step 0.01; best micro F1 0.5274 at conf 0.22.
