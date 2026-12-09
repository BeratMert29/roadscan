"""Inference-speed benchmark for Ultralytics detection models (RoadScan)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "data" / "processed" / "rdd4_v1" / "val" / "images"
OUT_ROOT = ROOT / "reports" / "speed"

IMGSZ = 640
CONF = 0.25
NMS_IOU = 0.6
DEVICE = "cuda:0"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
STAGES = ("preprocess", "inference", "postprocess")
BUSY_UTIL_PCT = 10


def _smi(*query: str) -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", *query], capture_output=True, text=True, timeout=20, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def gpu_activity(samples: int = 5, interval: float = 0.4) -> dict:
    apps = _smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
    utils = []
    for i in range(samples):
        lines = _smi("--query-gpu=utilization.gpu", "--format=csv,noheader,nounits")
        if lines:
            utils.append(int(float(lines[0])))
        if i < samples - 1:
            time.sleep(interval)
    busy = bool(apps) or (bool(utils) and max(utils) > BUSY_UTIL_PCT)
    return {"compute_apps": apps, "utilization_samples_pct": utils, "busy": busy}


def foreign_compute_apps() -> list[str]:
    me = str(os.getpid())
    return [
        ln for ln in _smi("--query-compute-apps=pid,process_name", "--format=csv,noheader")
        if ln.split(",")[0].strip() != me
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment(model, weights: Path, imgsz: int) -> dict:
    import torch
    import ultralytics

    drv = _smi("--query-gpu=driver_version", "--format=csv,noheader")
    info_note = ""
    try:
        from ultralytics.utils.torch_utils import get_flops

        params = sum(p.numel() for p in model.model.parameters())
        gflops = get_flops(model.model, imgsz)
    except Exception as e:
        print(f"WARNING: could not read model info: {e}")
        params, gflops = None, None
    if not gflops:
        gflops = None
        info_note = "GFLOPs unavailable (get_flops returned 0/failed)"
    else:
        gflops = round(float(gflops), 2)
        info_note = f"params/GFLOPs of the unfused fp32 model, computed before the first predict, at imgsz {imgsz}"
    return {
        "gpu": torch.cuda.get_device_name(0),
        "nvidia_driver": drv[0] if drv else None,
        "torch_cuda": torch.version.cuda,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "python": platform.python_version(),
        "model_params": params,
        "model_gflops": gflops,
        "model_gflops_imgsz": imgsz,
        "model_info_note": info_note,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def time_pass(model, inputs: list, half: bool, imgsz: int,
              nms_iou: float = NMS_IOU) -> tuple[np.ndarray, np.ndarray]:
    import torch

    e2e = np.empty(len(inputs))
    stages = np.empty((len(inputs), len(STAGES)))
    for i, x in enumerate(inputs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(
            x, imgsz=imgsz, conf=CONF, iou=nms_iou, quantize=16 if half else 32, device=DEVICE, batch=1,
            verbose=False,
        )
        torch.cuda.synchronize()
        e2e[i] = (time.perf_counter() - t0) * 1000.0
        sp = res[0].speed
        stages[i] = [sp[s] for s in STAGES]
    return e2e, stages


def stats(a: np.ndarray) -> dict:
    return {
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def summarize(e2e: np.ndarray, stages: np.ndarray) -> dict:
    meds = np.median(e2e, axis=1)
    out = {
        "end_to_end_ms": stats(e2e.ravel()),
        "stages_ms": {s: stats(stages[:, :, k].ravel()) for k, s in enumerate(STAGES)},
        "fps_from_median": 1000.0 / float(np.median(e2e)),
        "per_repeat_median_ms": [float(m) for m in meds],
        "per_repeat_fps": [float(1000.0 / m) for m in meds],
        "repeat_median_spread": {
            "mean": float(meds.mean()),
            "std": float(meds.std(ddof=1)) if len(meds) > 1 else None,
            "variance": float(meds.var(ddof=1)) if len(meds) > 1 else None,
            "cv_pct": float(100 * meds.std(ddof=1) / meds.mean()) if len(meds) > 1 else None,
            "min": float(meds.min()),
            "max": float(meds.max()),
        },
    }
    return out


def fmt(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def stat_row(label: str, s: dict) -> str:
    return (
        f"| {label} | {fmt(s['median'])} | {fmt(s['mean'])} | {fmt(s['p90'])} | "
        f"{fmt(s['p95'])} | {fmt(s['std'])} |"
    )


def build_summary(rec: dict) -> str:
    cfg, env, res = rec["config"], rec["environment"], rec["results"]
    head = res["preloaded"]
    lines = [f"# Speed benchmark: {rec['name']}", ""]
    if rec["reliability"] != "OK":
        lines += [f"**{rec['reliability']}** - do not use these numbers in the report.", ""]
    lines += [
        f"**Headline: {head['end_to_end_ms']['median']:.2f} ms/image median "
        f"({head['fps_from_median']:.1f} FPS), {cfg['precision']}, batch 1, imgsz {cfg['imgsz']}.**",
        "",
        "## What is timed",
        "",
        "Wall-clock of one full `model.predict(image)` call on a frame already decoded in "
        "memory (native resolution), between `torch.cuda.synchronize()` calls. Includes "
        "preprocessing (letterbox resize, colour/tensor conversion, host-to-device copy), "
        "the forward pass, and postprocessing (NMS, box rescaling, copy to CPU). Excludes disk "
        "read, JPEG decoding, drawing/saving, and camera latency. Warm-up calls are discarded.",
        "",
        "## Latency (ms per image, pooled over repeats)",
        "",
        "| measure | median | mean | p90 | p95 | std |",
        "|---|---|---|---|---|---|",
        stat_row("end-to-end (headline)", head["end_to_end_ms"]),
    ]
    for s in STAGES:
        lines.append(stat_row(f"{s} (Ultralytics)", head["stages_ms"][s]))
    sp = head["repeat_median_spread"]
    lines += [
        "",
        f"FPS = 1000 / median end-to-end = **{head['fps_from_median']:.1f}**.",
        "",
        "## Variation across repeats",
        "",
        "| repeat | median ms | FPS |",
        "|---|---|---|",
    ]
    for i, (m, f) in enumerate(zip(head["per_repeat_median_ms"], head["per_repeat_fps"]), 1):
        lines.append(f"| {i} | {m:.2f} | {f:.1f} |")
    lines += [
        "",
        f"Across repeat medians: mean {fmt(sp['mean'])} ms, std {fmt(sp['std'], 3)} ms, "
        f"variance {fmt(sp['variance'], 4)} ms^2, CV {fmt(sp['cv_pct'])} %, "
        f"range {fmt(sp['min'])} - {fmt(sp['max'])} ms.",
        "",
    ]
    if "from_file" in res:
        ff = res["from_file"]
        lines += [
            "## Secondary: from file path (disk read + JPEG decode included)",
            "",
            "| measure | median | mean | p90 | p95 | std |",
            "|---|---|---|---|---|---|",
            stat_row("end-to-end incl. read+decode", ff["end_to_end_ms"]),
            "",
            f"FPS = {ff['fps_from_median']:.1f}. An untimed file-path pass runs first, so the OS page cache is warm and disk time is "
            "optimistic. Not comparable with the headline number.",
            "",
        ]
    lines += [
        "## Configuration",
        "",
        f"- images: {cfg['n_images']} of {cfg['image_set']['val_total']} val images, evenly spaced "
        f"over the sorted list (`{cfg['image_dir']}`)",
        f"- per-source counts: {cfg['image_set']['per_source_counts']}",
        f"- image size by area (WxH): min {cfg['image_set']['size_min_wxh']}, "
        f"median {cfg['image_set']['size_median_wxh']}, max {cfg['image_set']['size_max_wxh']}",
        f"- warm-up: {cfg['warmup']} extra calls + one full untimed pass over all images "
        f"(plus one untimed file-path pass); repeats: {cfg['repeats']}",
        f"- batch 1, imgsz {cfg['imgsz']}, conf {cfg['conf']}, NMS iou {cfg['iou']}, "
        f"max_det {cfg['max_det']} (default), device {cfg['device']}, {cfg['precision']}",
        f"- GPU activity before: {rec['gpu_activity_before']['compute_apps'] or 'no other compute apps'}, "
        f"util samples {rec['gpu_activity_before']['utilization_samples_pct']}",
        f"- foreign GPU processes seen during/after the run (sampled once per repeat and at the end): "
        f"{rec['foreign_gpu_processes_during_run'] or 'none'}",
        "",
        "## Environment",
        "",
        f"- GPU: {env['gpu']} (driver {env['nvidia_driver']}, CUDA {env['torch_cuda']})",
        f"- torch {env['torch']}, ultralytics {env['ultralytics']}, python {env['python']}",
        f"- model: {env['model_params']} params, {env['model_gflops']} GFLOPs @{env['model_gflops_imgsz']} "
        f"({env['model_info_note']})",
        f"- weights: `{env['weights']}`",
        f"- sha256: `{env['weights_sha256']}`",
        f"- timestamp: {env['timestamp']}",
        "",
    ]
    return "\n".join(lines)


def write_outputs(out_dir: Path, rec: dict, names: list[str], e2e, stages, e2e_file) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed.json").write_text(json.dumps(rec, indent=2) + "\n")
    (out_dir / "summary.md").write_text(build_summary(rec))
    with (out_dir / "per_image_ms.csv").open("w", newline="") as f:
        w = csv.writer(f)
        header = ["repeat", "index", "image", "end_to_end_ms", *[f"{s}_ms" for s in STAGES]]
        if e2e_file is not None:
            header.append("from_file_end_to_end_ms")
        w.writerow(header)
        for r in range(e2e.shape[0]):
            for i, name in enumerate(names):
                row = [r + 1, i, name, f"{e2e[r, i]:.4f}", *[f"{v:.4f}" for v in stages[r, i]]]
                if e2e_file is not None:
                    row.append(f"{e2e_file[r, i]:.4f}")
                w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--name", required=True, help="output folder name under reports/speed/")
    ap.add_argument("--half", action="store_true", help="fp16 inference (default fp32)")
    ap.add_argument("--imgsz", type=int, default=IMGSZ, help="inference size; use the training size of the model (default 640)")
    ap.add_argument("--nms-iou", type=float, default=NMS_IOU, help=f"NMS IoU (default {NMS_IOU}, same as evaluate.py)")
    ap.add_argument("--n", type=int, default=300, help="number of val images (default 300)")
    ap.add_argument("--warmup", type=int, default=50, help="discarded warm-up calls (default 50)")
    ap.add_argument("--repeats", type=int, default=3, help="timed passes (default 3)")
    ap.add_argument("--no-file-pass", action="store_true", help="skip the from-file-path pass")
    ap.add_argument("--allow-busy-gpu", action="store_true", help="run even if the GPU is shared")
    ap.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    args = ap.parse_args()

    weights = args.weights if args.weights.is_absolute() else ROOT / args.weights
    if not weights.is_file():
        sys.exit(f"weights not found: {weights}")
    out_dir = OUT_ROOT / args.name
    if out_dir.exists() and not args.overwrite:
        sys.exit(f"{out_dir} exists; pass --overwrite to replace it")
    if args.n < 1 or args.repeats < 1 or args.warmup < 0:
        sys.exit("--n and --repeats must be >= 1, --warmup >= 0")

    before = gpu_activity()
    if before["busy"]:
        msg = (
            f"GPU is in use: compute apps={before['compute_apps']}, "
            f"utilization samples={before['utilization_samples_pct']}%"
        )
        if not args.allow_busy_gpu:
            sys.exit(f"{msg}\nRefusing to run; pass --allow-busy-gpu to measure anyway (UNRELIABLE).")
        print(f"WARNING: {msg}\nContinuing: results will be marked UNRELIABLE: GPU shared.")

    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available")

    paths = sorted((p for p in VAL_DIR.iterdir() if p.suffix.lower() in IMG_EXTS), key=lambda p: p.stem)
    total = len(paths)
    idx = np.unique(np.round(np.linspace(0, total - 1, min(args.n, total))).astype(int))
    paths = [paths[i] for i in idx]
    if len(paths) < args.n:
        print(f"WARNING: only {len(paths)} val images available")
    print(f"Decoding {len(paths)} images into memory ...")
    frames = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            sys.exit(f"could not decode {p}")
        frames.append(img)
    names = [p.name for p in paths]
    sources: dict[str, int] = {}
    for p in paths:
        src = re.sub(r"_\d+$", "", p.stem)
        sources[src] = sources.get(src, 0) + 1
    wh = np.array([(f.shape[1], f.shape[0]) for f in frames])
    areas = wh[:, 0] * wh[:, 1]
    def _wh(i: int) -> str:
        return f"{wh[i, 0]}x{wh[i, 1]}"
    order = np.argsort(areas, kind="stable")
    image_set = {
        "selection": "evenly spaced over sorted val list: unique(round(linspace(0, len-1, N)))",
        "val_total": total,
        "per_source_counts": dict(sorted(sources.items())),
        "size_min_wxh": _wh(order[0]),
        "size_median_wxh": _wh(order[len(order) // 2]),
        "size_max_wxh": _wh(order[-1]),
        "size_min_max_width": [int(wh[:, 0].min()), int(wh[:, 0].max())],
        "size_min_max_height": [int(wh[:, 1].min()), int(wh[:, 1].max())],
    }
    str_paths = [str(p) for p in paths]

    model = YOLO(str(weights))
    precision = "fp16" if args.half else "fp32"
    env = environment(model, weights, args.imgsz)
    kw = dict(imgsz=args.imgsz, conf=CONF, iou=args.nms_iou, quantize=16 if args.half else 32, device=DEVICE, batch=1, verbose=False)
    print(f"Warm-up: {args.warmup} calls + 1 full pass over {len(frames)} images ({precision}) ...")
    for i in range(args.warmup):
        model.predict(frames[i % len(frames)], **kw)
    for f in frames:
        model.predict(f, **kw)
    if not args.no_file_pass:
        for sp_ in str_paths:
            model.predict(sp_, **kw)
    torch.cuda.synchronize()

    e2e = np.empty((args.repeats, len(frames)))
    stg = np.empty((args.repeats, len(frames), len(STAGES)))
    e2e_f = None if args.no_file_pass else np.empty((args.repeats, len(frames)))
    stg_f = None if args.no_file_pass else np.empty((args.repeats, len(frames), len(STAGES)))
    foreign: list[dict] = []
    for r in range(args.repeats):
        e2e[r], stg[r] = time_pass(model, frames, args.half, args.imgsz, args.nms_iou)
        msg = f"repeat {r + 1}/{args.repeats}: median {np.median(e2e[r]):.2f} ms"
        if e2e_f is not None:
            e2e_f[r], stg_f[r] = time_pass(model, str_paths, args.half, args.imgsz, args.nms_iou)
            msg += f" | from file: median {np.median(e2e_f[r]):.2f} ms"
        print(msg)
        fa = foreign_compute_apps()
        if fa:
            foreign.append({"after_repeat": r + 1, "apps": fa})

    time.sleep(1.0)
    fa = foreign_compute_apps()
    if fa:
        foreign.append({"after_repeat": "end", "apps": fa})
    shared = before["busy"] or bool(foreign)
    reliability = "UNRELIABLE: GPU shared" if shared else "OK"

    results = {"preloaded": summarize(e2e, stg)}
    if e2e_f is not None:
        results["from_file"] = summarize(e2e_f, stg_f)
    rec = {
        "name": args.name,
        "reliability": reliability,
        "config": {
            "image_dir": str(VAL_DIR.relative_to(ROOT)),
            "split": "val",
            "n_images": len(frames),
            "image_set": image_set,
            "first_image": names[0],
            "last_image": names[-1],
            "warmup": args.warmup,
            "repeats": args.repeats,
            "batch": 1,
            "imgsz": args.imgsz,
            "conf": CONF,
            "iou": args.nms_iou,
            "max_det": 300,
            "device": DEVICE,
            "precision": precision,
            "half": args.half,
            "timing": "perf_counter around model.predict(), torch.cuda.synchronize() before and after",
            "headline_includes": "preprocess + inference + postprocess (NMS) on a pre-decoded frame",
            "headline_excludes": "disk read, JPEG decode, drawing/saving, camera latency",
        },
        "gpu_activity_before": before,
        "foreign_gpu_processes_during_run": foreign,
        "environment": env,
        "results": results,
    }
    write_outputs(out_dir, rec, names, e2e, stg, e2e_f)

    h = results["preloaded"]
    print(
        f"\n{args.name} [{precision}] {reliability}\n"
        f"end-to-end median {h['end_to_end_ms']['median']:.2f} ms  "
        f"({h['fps_from_median']:.1f} FPS), p95 {h['end_to_end_ms']['p95']:.2f} ms\n"
        f"wrote {out_dir.relative_to(ROOT)}/{{speed.json,summary.md,per_image_ms.csv}}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
