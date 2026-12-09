# Speed benchmark: A5_960_v8n_s0_fp32

**Headline: 5.84 ms/image median (171.2 FPS), fp32, batch 1, imgsz 960.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.84 | 6.86 | 8.16 | 11.55 | 3.45 |
| preprocess (Ultralytics) | 1.20 | 1.24 | 1.48 | 1.54 | 0.22 |
| inference (Ultralytics) | 3.92 | 4.87 | 6.16 | 9.10 | 3.15 |
| postprocess (Ultralytics) | 0.61 | 0.59 | 0.98 | 1.07 | 0.47 |

FPS = 1000 / median end-to-end = **171.2**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.77 | 173.4 |
| 2 | 5.96 | 167.8 |
| 3 | 5.82 | 171.9 |

Across repeat medians: mean 5.85 ms, std 0.100 ms, variance 0.0100 ms^2, CV 1.71 %, range 5.77 - 5.96 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.21 | 10.71 | 21.42 | 24.36 | 6.74 |

FPS = 138.7. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 960, conf 0.25, NMS iou 0.6, max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [1, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.47, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 3138732 params, 19.69 GFLOPs @960 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 960)
- weights: `/home/whis/projects/roadscan/runs/A5_960_v8n_s0/weights/best.pt`
- sha256: `b15f691eaf710c7678bb7c0d480266313f565f102f0ee5431dc79f6c557497bd`
- timestamp: 2026-12-09T21:44:03+03:00
