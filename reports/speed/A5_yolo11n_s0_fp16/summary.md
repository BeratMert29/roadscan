# Speed benchmark: A5_yolo11n_s0_fp16

**Headline: 6.39 ms/image median (156.5 FPS), fp16, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 6.39 | 8.96 | 18.15 | 23.25 | 6.14 |
| preprocess (Ultralytics) | 0.71 | 0.70 | 0.93 | 1.01 | 0.23 |
| inference (Ultralytics) | 5.02 | 7.45 | 16.14 | 20.74 | 5.67 |
| postprocess (Ultralytics) | 0.59 | 0.66 | 1.03 | 2.14 | 0.67 |

FPS = 1000 / median end-to-end = **156.5**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 6.17 | 162.0 |
| 2 | 7.00 | 142.9 |
| 3 | 6.15 | 162.6 |

Across repeat medians: mean 6.44 ms, std 0.484 ms, variance 0.2341 ms^2, CV 7.51 %, range 6.15 - 7.00 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 8.48 | 13.15 | 24.27 | 31.29 | 9.19 |

FPS = 117.9. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 640, conf 0.25, NMS iou 0.6, max_det 300 (default), device cuda:0, fp16
- GPU activity before: no other compute apps, util samples [0, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.47, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 2605612 params, 6.57 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_yolo11n_s0/weights/best.pt`
- sha256: `48ce1aff04e60ec7ea33f1360ad2e1ea8ea06693ee7dd99f325d92286d9a0509`
- timestamp: 2026-12-13T12:26:21+03:00
