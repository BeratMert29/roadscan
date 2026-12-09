# Speed benchmark: A5_v8n_s0_fp16

**Headline: 5.80 ms/image median (172.3 FPS), fp16, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.80 | 6.50 | 7.75 | 8.41 | 3.13 |
| preprocess (Ultralytics) | 0.71 | 0.69 | 0.87 | 0.95 | 0.18 |
| inference (Ultralytics) | 4.39 | 5.11 | 6.30 | 6.74 | 2.95 |
| postprocess (Ultralytics) | 0.41 | 0.56 | 0.95 | 1.01 | 0.38 |

FPS = 1000 / median end-to-end = **172.3**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.92 | 168.8 |
| 2 | 6.04 | 165.5 |
| 3 | 5.25 | 190.5 |

Across repeat medians: mean 5.74 ms, std 0.429 ms, variance 0.1841 ms^2, CV 7.48 %, range 5.25 - 6.04 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.64 | 11.26 | 22.56 | 25.55 | 7.50 |

FPS = 130.8. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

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
- model: 3138732 params, 8.75 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_v8n_s0/weights/best.pt`
- sha256: `745dc8d18a64d46145675eca9726bdb17c12827bf467a6c9a94402fcf8ce862e`
- timestamp: 2026-12-09T21:35:41+03:00
