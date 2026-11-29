# Speed benchmark: A5_960_v8n_s0_fp32

**Headline: 5.52 ms/image median (181.2 FPS), fp32, batch 1, imgsz 960.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.52 | 6.58 | 7.70 | 10.46 | 3.53 |
| preprocess (Ultralytics) | 1.13 | 1.17 | 1.34 | 1.45 | 0.17 |
| inference (Ultralytics) | 3.66 | 4.70 | 5.47 | 8.48 | 3.23 |
| postprocess (Ultralytics) | 0.64 | 0.57 | 0.92 | 1.03 | 0.49 |

FPS = 1000 / median end-to-end = **181.2**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.45 | 183.6 |
| 2 | 5.81 | 172.2 |
| 3 | 5.51 | 181.5 |

Across repeat medians: mean 5.59 ms, std 0.192 ms, variance 0.0370 ms^2, CV 3.44 %, range 5.45 - 5.81 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.39 | 12.49 | 24.96 | 27.37 | 8.99 |

FPS = 135.3. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 960, conf 0.25, iou 0.7 (default), max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [0, 0, 0, 0, 0]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.40, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 3138732 params, 19.69 GFLOPs @960 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 960)
- weights: `/home/whis/projects/roadscan/runs/A5_960_v8n_s0/weights/best.pt`
- sha256: `b15f691eaf710c7678bb7c0d480266313f565f102f0ee5431dc79f6c557497bd`
- timestamp: 2026-11-29T20:25:02+03:00
