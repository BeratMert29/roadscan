# Speed benchmark: A5_yolo11n_s0_fp32

**Headline: 5.88 ms/image median (169.9 FPS), fp32, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.88 | 6.80 | 8.56 | 9.04 | 3.03 |
| preprocess (Ultralytics) | 0.68 | 0.67 | 0.82 | 0.89 | 0.16 |
| inference (Ultralytics) | 4.48 | 5.44 | 6.93 | 7.60 | 2.83 |
| postprocess (Ultralytics) | 0.35 | 0.55 | 0.94 | 1.07 | 0.40 |

FPS = 1000 / median end-to-end = **169.9**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.83 | 171.4 |
| 2 | 5.73 | 174.4 |
| 3 | 6.30 | 158.8 |

Across repeat medians: mean 5.96 ms, std 0.301 ms, variance 0.0905 ms^2, CV 5.05 %, range 5.73 - 6.30 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.36 | 11.77 | 23.20 | 30.18 | 8.56 |

FPS = 135.9. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 640, conf 0.25, NMS iou 0.6, max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [0, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.47, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 2605612 params, 6.57 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_yolo11n_s0/weights/best.pt`
- sha256: `48ce1aff04e60ec7ea33f1360ad2e1ea8ea06693ee7dd99f325d92286d9a0509`
- timestamp: 2026-12-13T12:25:50+03:00
