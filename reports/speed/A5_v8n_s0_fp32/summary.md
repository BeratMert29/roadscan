# Speed benchmark: A5_v8n_s0_fp32

**Headline: 5.26 ms/image median (190.0 FPS), fp32, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.26 | 6.37 | 7.44 | 14.59 | 3.80 |
| preprocess (Ultralytics) | 0.71 | 0.70 | 0.89 | 0.98 | 0.25 |
| inference (Ultralytics) | 3.90 | 4.96 | 6.00 | 12.80 | 3.50 |
| postprocess (Ultralytics) | 0.60 | 0.57 | 0.90 | 0.97 | 0.47 |

FPS = 1000 / median end-to-end = **190.0**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.14 | 194.6 |
| 2 | 5.34 | 187.2 |
| 3 | 5.20 | 192.3 |

Across repeat medians: mean 5.23 ms, std 0.104 ms, variance 0.0108 ms^2, CV 1.98 %, range 5.14 - 5.34 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.12 | 10.76 | 22.24 | 25.69 | 7.46 |

FPS = 140.5. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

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
- model: 3138732 params, 8.75 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_v8n_s0/weights/best.pt`
- sha256: `745dc8d18a64d46145675eca9726bdb17c12827bf467a6c9a94402fcf8ce862e`
- timestamp: 2026-12-09T21:35:13+03:00
