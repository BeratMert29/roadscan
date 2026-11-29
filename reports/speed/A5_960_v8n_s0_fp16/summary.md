# Speed benchmark: A5_960_v8n_s0_fp16

**Headline: 5.87 ms/image median (170.4 FPS), fp16, batch 1, imgsz 960.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.87 | 8.06 | 18.79 | 24.87 | 5.78 |
| preprocess (Ultralytics) | 1.13 | 1.18 | 1.42 | 1.49 | 0.16 |
| inference (Ultralytics) | 4.04 | 6.06 | 16.15 | 21.00 | 5.22 |
| postprocess (Ultralytics) | 0.64 | 0.68 | 0.95 | 1.16 | 0.75 |

FPS = 1000 / median end-to-end = **170.4**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.64 | 177.2 |
| 2 | 6.34 | 157.6 |
| 3 | 5.87 | 170.4 |

Across repeat medians: mean 5.95 ms, std 0.358 ms, variance 0.1280 ms^2, CV 6.01 %, range 5.64 - 6.34 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 8.08 | 12.81 | 25.85 | 29.03 | 9.13 |

FPS = 123.8. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 960, conf 0.25, iou 0.7 (default), max_det 300 (default), device cuda:0, fp16
- GPU activity before: no other compute apps, util samples [0, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.40, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 3138732 params, 19.69 GFLOPs @960 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 960)
- weights: `/home/whis/projects/roadscan/runs/A5_960_v8n_s0/weights/best.pt`
- sha256: `b15f691eaf710c7678bb7c0d480266313f565f102f0ee5431dc79f6c557497bd`
- timestamp: 2026-11-29T20:25:33+03:00
