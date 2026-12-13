# Speed benchmark: A5_v8s_s0_fp32

**Headline: 5.47 ms/image median (182.8 FPS), fp32, batch 1, imgsz 640.**

## What is timed

Wall-clock of one full `model.predict(image)` call on a frame already decoded in memory (native resolution), between `torch.cuda.synchronize()` calls. Includes preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.

## Latency (ms per image, pooled over repeats)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end (headline) | 5.47 | 5.78 | 7.12 | 7.34 | 2.03 |
| preprocess (Ultralytics) | 0.71 | 0.68 | 0.84 | 0.89 | 0.17 |
| inference (Ultralytics) | 3.99 | 4.39 | 5.33 | 6.02 | 1.82 |
| postprocess (Ultralytics) | 0.63 | 0.58 | 0.94 | 0.99 | 0.39 |

FPS = 1000 / median end-to-end = **182.8**.

## Variation across repeats

| repeat | median ms | FPS |
|---|---|---|
| 1 | 5.03 | 198.7 |
| 2 | 6.17 | 162.1 |
| 3 | 5.68 | 176.0 |

Across repeat medians: mean 5.63 ms, std 0.570 ms, variance 0.3246 ms^2, CV 10.12 %, range 5.03 - 6.17 ms.

## Secondary: from file path (disk read + JPEG decode included)

| measure | median | mean | p90 | p95 | std |
|---|---|---|---|---|---|
| end-to-end incl. read+decode | 7.12 | 10.55 | 21.55 | 27.61 | 7.94 |

FPS = 140.4. An untimed file-path pass runs first, so the OS page cache is warm and disk time is optimistic. Not comparable with the headline number.

## Configuration

- images: 300 of 5746 val images, evenly spaced over the sorted list (`data/processed/rdd4_v1/val/images`)
- per-source counts: {'China_Drone': 19, 'China_MotorBike': 15, 'Czech': 22, 'India': 61, 'Japan': 81, 'Norway': 64, 'United_States': 38}
- image size by area (WxH): min 512x512, median 640x640, max 4040x2035
- warm-up: 50 extra calls + one full untimed pass over all images (plus one untimed file-path pass); repeats: 3
- batch 1, imgsz 640, conf 0.25, NMS iou 0.6, max_det 300 (default), device cuda:0, fp32
- GPU activity before: no other compute apps, util samples [2, 2, 2, 2, 1]
- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): none

## Environment

- GPU: NVIDIA GeForce RTX 4070 SUPER (driver 621.47, CUDA 12.8)
- torch 2.11.0+cu128, ultralytics 8.4.220, python 3.12.15
- model: 11137148 params, 28.65 GFLOPs @640 (params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz 640)
- weights: `/home/whis/projects/roadscan/runs/A5_v8s_s0/weights/best.pt`
- sha256: `4dad6052611c53451729b3eea162d66f1c98920d01704aa693520fdd1bfaf9a2`
- timestamp: 2026-12-13T12:24:49+03:00
