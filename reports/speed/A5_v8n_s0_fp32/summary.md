# Speed benchmark: A5_v8n_s0_fp32

**Headline: 5.59 ms/image median (178.8 FPS), fp32, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.59 | 6.94 | 7.34 | 21.47 | 4.74 |
| preprocess (Ultralytics) | 0.70 | 0.67 | 0.83 | 0.90 | 0.17 |
| inference (Ultralytics) | 4.24 | 5.50 | 6.04 | 19.63 | 4.23 |
| postprocess (Ultralytics) | 0.60 | 0.63 | 0.91 | 1.01 | 0.67 |

FPS = 1000 / median end-to-end = **178.8**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 6.33 | 158.0 |
| 2 | 5.29 | 189.1 |
| 3 | 5.08 | 196.9 |

Across repeat medians: mean 5.57 ms, std 0.669 ms, variance 0.4474 ms^2, CV 12.02 %, range 5.08 - 6.33 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 6.61 | 10.13 | 21.22 | 23.23 | 6.89 |

FPS = 151.3. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 640, conf 0.25, iou 0.7 (default), max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [0, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.40, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 3138732 params, 8.75 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_v8n_s0/weights/best.pt`
- sha256: `745dc8d18a64d46145675eca9726bdb17c12827bf467a6c9a94402fcf8ce862e`
- timestamp: 2026-11-29T04:29:44+03:00
