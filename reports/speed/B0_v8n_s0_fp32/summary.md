# Speed benchmark: B0_v8n_s0_fp32

**Headline: 5.42 ms/image median (184.6 FPS), fp32, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.42 | 5.96 | 7.11 | 7.62 | 2.48 |
| preprocess (Ultralytics) | 0.70 | 0.68 | 0.84 | 0.90 | 0.17 |
| inference (Ultralytics) | 4.02 | 4.58 | 5.56 | 6.02 | 2.31 |
| postprocess (Ultralytics) | 0.63 | 0.56 | 0.90 | 0.96 | 0.40 |

FPS = 1000 / median end-to-end = **184.6**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.23 | 191.2 |
| 2 | 5.00 | 199.9 |
| 3 | 6.29 | 159.0 |

Across repeat medians: mean 5.51 ms, std 0.687 ms, variance 0.4717 ms^2, CV 12.47 %, range 5.00 - 6.29 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.10 | 10.35 | 20.97 | 24.20 | 6.92 |

FPS = 140.9. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 640, conf 0.25, iou 0.7 (default), max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [1, 0, 1, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.40, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 3138732 params, 8.75 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/B0_v8n_s0/weights/best.pt`
- sha256: `2e10e8601ab2bf97c54c0307c0cfcbddf5bc8a813db4cb141382e30801ca15c7`
- timestamp: 2026-11-29T01:32:33+03:00
