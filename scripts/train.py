"""Train an Ultralytics detector with a named augmentation preset."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "rdd4_v1" / "data.yaml"

COMMON = dict(
    imgsz=640,
    batch=16,
    epochs=100,
    patience=0,
    optimizer="SGD",
    lr0=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    cos_lr=False,
    workers=8,
    deterministic=True,
    amp=True,
    plots=True,
)

AUG_OFF = dict(
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.0, bgr=0.0,
    mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
)

FAMILIES: dict[str, dict] = {
    "hsv": dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4),
    "geo": dict(translate=0.1, scale=0.5),
    "flip": dict(fliplr=0.5),
    "mosaic": dict(mosaic=1.0, close_mosaic=10),
}

A5_AUG = {k: v for fam in FAMILIES.values() for k, v in fam.items()}

PRESETS: dict[str, dict] = {
    "B0": {},
    "A5_default": dict(A5_AUG),
    "A5_960": dict(A5_AUG, imgsz=960),
    "A5_d40rs": dict(A5_AUG),
    **{f"A5_no_{f}": {**A5_AUG, **{k: AUG_OFF[k] for k in fam}} for f, fam in FAMILIES.items()},
    **{f"B0_plus_{f}": dict(fam) for f, fam in FAMILIES.items()},
}

PRESET_DATA: dict[str, Path] = {
    "A5_d40rs": ROOT / "data" / "processed" / "rdd4_v1_d40rs" / "data.yaml",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--fraction", type=float, default=1.0, help="train subset fraction (smoke tests only)")
    ap.add_argument("--cache", default=False, help="False | ram | disk")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from its last.pt")
    args = ap.parse_args()

    out = ROOT / "runs" / args.name
    if args.resume:
        last = out / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} not found.")
        if torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) == -1:
            raise SystemExit(f"{args.name} already finished; nothing to resume.")
        start = time.time()
        record_start(out, args, None, None, resumed=True)
        YOLO(str(last)).train(resume=True)
        record_end(out, time.time() - start)
        return
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --name or pass --resume.")

    data = PRESET_DATA.get(args.preset, DATA)
    if not data.exists():
        raise SystemExit(f"{data} not found; build it first (see docs/data.md).")
    cfg = {**COMMON, **AUG_OFF, **PRESETS[args.preset]}
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    cfg.update(seed=args.seed, fraction=args.fraction, cache=args.cache)

    start = time.time()
    model = YOLO(args.model)

    def on_train_start(trainer) -> None:
        if Path(trainer.save_dir).resolve() != out.resolve():
            raise SystemExit(f"Ultralytics chose {trainer.save_dir} instead of {out}; refusing to continue.")
        record_start(out, args, cfg, data, resumed=False)

    model.add_callback("on_train_start", on_train_start)
    model.train(data=str(data), project=str(ROOT / "runs"), name=args.name, exist_ok=False, **cfg)
    record_end(out, time.time() - start)


def record_start(out: Path, args: argparse.Namespace, cfg: dict | None, data: Path | None, resumed: bool) -> None:
    path = out / "roadscan_run.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    if cfg is not None:
        info.update(preset=args.preset, model=args.model, data=str(data or DATA), settings=cfg)
    else:
        info.setdefault("preset", args.preset)
        info.setdefault("settings", "see args.yaml")
    info.setdefault("sessions", []).append(dict(started=datetime.now().isoformat(timespec="seconds"), resumed=resumed))
    info["env"] = dict(python=platform.python_version(), torch=torch.__version__,
                       ultralytics=ultralytics.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    path.write_text(json.dumps(info, indent=2, default=str))


def record_end(out: Path, seconds: float) -> None:
    path = out / "roadscan_run.json"
    info = json.loads(path.read_text()) if path.exists() else {"sessions": [{}]}
    info.setdefault("sessions", [{}])[-1].update(finished=datetime.now().isoformat(timespec="seconds"),
                                                 hours=round(seconds / 3600, 3))
    path.write_text(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
