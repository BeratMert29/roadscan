# Speed benchmark method

`scripts/benchmark_speed.py` measures inference latency the same way for every model, so numbers are
comparable only with runs made by this script.

- **Image set:** N (default 300) val images, evenly spaced over the val list sorted by file stem
  (`unique(round(linspace(0, len-1, N)))`, no RNG), so all sources and frame sizes appear. Test is never
  used. Per-source counts and min/median/max frame size are written to the outputs.
- **Fixed settings:** batch 1, imgsz = the model's training size (`--imgsz`, default 640), conf 0.25, NMS iou 0.6 (`--nms-iou`, same as evaluate.py; 0.7 before 2026-12-09), max_det 300,
  `cuda:0`. Frames are decoded into memory (OpenCV, BGR, native resolution) before timing.
- **Timed region:** one full `model.predict(frame)` call, `time.perf_counter()` bracketed by
  `torch.cuda.synchronize()`. Includes letterbox resize, BGR->RGB/tensor conversion, host-to-device copy,
  fp16 cast, forward pass, NMS, box rescaling, copy to CPU, Results construction.
- **Excluded:** disk read, JPEG decode, drawing/saving, camera or transfer latency.
- **Per-stage numbers:** Ultralytics' own `results[0].speed` (preprocess/inference/postprocess), reported
  separately; they need not sum to the headline because predict() Python overhead is only in the headline.
- **Warm-up (discarded):** `--warmup` extra calls, then one full untimed pass over the whole image set so
  every distinct minimal-rect input shape has been seen (CUDA context, cuDNN autotune, fusing, allocator).
- **fp16:** `--half` passes `quantize=16` to `predict` (Ultralytics 8.4; fp32 uses `quantize=32`).
- **Repeats and stats:** the pass is repeated R times (default 3). Median, mean, p90, p95, std, min, max
  are computed on the pooled per-image times; spread across repeats comes from per-repeat medians (mean,
  std, variance, CV).
- **FPS:** 1000 / median end-to-end ms (pooled).
- **File-path pass (secondary):** same settings but passing file paths, so each call also pays disk read
  and JPEG decode. An extra untimed file-path pass runs first, so the OS page cache is warm and disk time
  is optimistic. Not comparable with the headline. Skip with `--no-file-pass`.
- **GPU-busy guard:** before touching CUDA, nvidia-smi is sampled (compute apps, utilization > 10%). If
  busy the script refuses to run unless `--allow-busy-gpu`; results are then marked
  `UNRELIABLE: GPU shared`. Foreign compute processes are also checked after each repeat and at the end.
- **Model info:** params and GFLOPs of the unfused fp32 model at imgsz 640, read before the first predict.
- **Outputs:** `reports/speed/<name>/` with `speed.json`, `summary.md`, `per_image_ms.csv`.
