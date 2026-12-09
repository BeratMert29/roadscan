"""Accuracy evaluation of an Ultralytics detector on one split of rdd4_v1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "processed" / "rdd4_v1" / "data.yaml"
DEFAULT_OUT_ROOT = ROOT / "reports" / "eval"

PRED_CONF = 0.001
NMS_IOU = 0.6
MAX_DET = 300
PRED_LETTERBOX = "rect_per_image"
CONF_GRID = np.round(np.arange(0.01, 0.9501, 0.01), 2)
VAL_SELECTED = "selected_on_val_max_micro_f1"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class EvaluationError(RuntimeError):
    pass


def yolo_to_xyxy(labels: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.float64).reshape(-1, 5)
    cls = labels[:, 0].astype(np.int64)
    cx, cy, w, h = (labels[:, i] for i in range(1, 5))
    boxes = np.stack(
        [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height],
        axis=1,
    )
    return cls, boxes


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def match_predictions(
    gt_cls: np.ndarray,
    gt_boxes: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    pred_boxes: np.ndarray,
    iou_thr: float,
) -> np.ndarray:
    n = len(pred_conf)
    is_tp = np.zeros(n, dtype=bool)
    if n == 0 or len(gt_cls) == 0:
        return is_tp
    order = np.argsort(-np.asarray(pred_conf, dtype=np.float64), kind="stable")
    iou = box_iou(np.asarray(pred_boxes)[order], gt_boxes)
    iou[np.asarray(pred_cls)[order][:, None] != np.asarray(gt_cls)[None, :]] = -1.0
    taken = np.zeros(len(gt_cls), dtype=bool)
    for rank, idx in enumerate(order):
        row = np.where(taken, -1.0, iou[rank])
        j = int(np.argmax(row))
        if row[j] >= iou_thr:
            taken[j] = True
            is_tp[idx] = True
    return is_tp


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": p, "recall": r, "f1": f1}


def _select(conf: np.ndarray, thr: float) -> np.ndarray:
    return np.asarray(conf, dtype=np.float32) >= np.float32(thr)


def counts_at_threshold(
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    pred_is_tp: np.ndarray,
    gt_per_class: np.ndarray,
    thr: float,
) -> dict[str, dict[str, float]]:
    keep = _select(pred_conf, thr)
    nc = len(gt_per_class)
    out: dict[str, dict[str, float]] = {}
    tp_tot = fp_tot = 0
    for c in range(nc):
        m = keep & (np.asarray(pred_cls) == c)
        tp = int(np.count_nonzero(pred_is_tp[m]))
        fp = int(np.count_nonzero(m)) - tp
        fn = int(gt_per_class[c]) - tp
        out[str(c)] = prf(tp, fp, fn)
        tp_tot += tp
        fp_tot += fp
    out["overall"] = prf(tp_tot, fp_tot, int(np.sum(gt_per_class)) - tp_tot)
    return out


def image_level_metrics(
    pred_img: np.ndarray,
    pred_conf: np.ndarray,
    pred_is_tp: np.ndarray,
    gt_per_image: np.ndarray,
    thr: float,
    image_mask: np.ndarray | None = None,
) -> dict[str, float]:
    n = len(gt_per_image)
    keep = _select(pred_conf, thr)
    n_pred = np.bincount(np.asarray(pred_img)[keep], minlength=n)
    n_tp = np.bincount(np.asarray(pred_img)[keep & np.asarray(pred_is_tp, dtype=bool)], minlength=n)
    mask = np.ones(n, dtype=bool) if image_mask is None else np.asarray(image_mask, dtype=bool)
    empty = mask & (np.asarray(gt_per_image) == 0)
    defective = mask & (np.asarray(gt_per_image) > 0)
    n_empty, n_def = int(empty.sum()), int(defective.sum())
    false_alarm = int((empty & (n_pred > 0)).sum())
    flagged = int((defective & (n_pred > 0)).sum())
    hit = int((defective & (n_tp > 0)).sum())
    return {
        "n_empty_images": n_empty,
        "n_empty_with_prediction": false_alarm,
        "false_alarm_rate": false_alarm / n_empty if n_empty else float("nan"),
        "n_defective_images": n_def,
        "n_defective_flagged": flagged,
        "defective_flagged_rate": flagged / n_def if n_def else float("nan"),
        "n_defective_with_tp": hit,
        "defective_tp_rate": hit / n_def if n_def else float("nan"),
    }


def threshold_sweep(
    pred_img: np.ndarray,
    pred_cls: np.ndarray,
    pred_conf: np.ndarray,
    pred_is_tp: np.ndarray,
    gt_per_class: np.ndarray,
    gt_per_image: np.ndarray,
    grid: Sequence[float] = tuple(CONF_GRID),
) -> list[dict[str, float]]:
    rows = []
    for thr in grid:
        res = counts_at_threshold(pred_cls, pred_conf, pred_is_tp, gt_per_class, float(thr))
        img = image_level_metrics(pred_img, pred_conf, pred_is_tp, gt_per_image, float(thr))
        row: dict[str, float] = {"conf": float(thr), **res["overall"]}
        for c in range(len(gt_per_class)):
            row[f"f1_class{c}"] = res[str(c)]["f1"]
        row["false_alarm_rate"] = img["false_alarm_rate"]
        rows.append(row)
    return rows


def select_best_conf(sweep: Iterable[dict[str, float]]) -> float:
    rows = list(sweep)
    f1 = np.array([r["f1"] for r in rows])
    return float(rows[int(np.argmax(f1))]["conf"])


def resolve_threshold_policy(
    split: str,
    conf: float | None,
    conf_from: Path | None,
    weights_sha256: str,
    run_cfg: dict | None = None,
) -> tuple[float | None, str, list[str]]:
    warnings: list[str] = []
    if split == "test":
        if conf is not None and conf_from is not None:
            raise EvaluationError("Give either --conf or --conf-from, not both.")
        if conf is None and conf_from is None:
            raise EvaluationError(
                "The test split needs a confidence chosen on val: pass --conf-from <val metrics.json>."
            )
    if conf_from is not None:
        data = json.loads(Path(conf_from).read_text())
        cfg, op = data.get("config", {}), data.get("operating_point", {})
        if cfg.get("split") != "val" or op.get("conf_source") != VAL_SELECTED:
            raise EvaluationError(f"{conf_from} does not hold a confidence selected on val.")
        if cfg.get("weights_sha256") != weights_sha256:
            raise EvaluationError(f"{conf_from} was produced for different weights (SHA-256 mismatch).")
        if cfg.get("partial"):
            raise EvaluationError(f"{conf_from} is a PARTIAL val evaluation; run the full val split.")
        for key, want in (run_cfg or {}).items():
            have = cfg.get(key)
            if key == "data":
                same = have is not None and Path(have).resolve() == Path(want).resolve()
            else:
                same = have == want
            if not same:
                raise EvaluationError(f"{conf_from}: {key} was {have!r} on val but is {want!r} now.")
        return float(op["conf"]), f"from_val_metrics:{conf_from}", warnings
    if conf is not None:
        if split == "test":
            warnings.append(
                "LOUD WARNING: confidence was given manually (--conf) on the test split; it is not "
                "guaranteed to come from val."
            )
        return float(conf), "manual", warnings
    return None, VAL_SELECTED, warnings


def out_root_escape(root: Path, target: Path) -> bool:
    return not target.resolve().is_relative_to(root.resolve())


def validate_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or ".." in name:
        raise EvaluationError(f"Invalid --name {name!r}: use letters, digits, '.', '_', '-' only.")
    return name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_label_file(path: Path, nc: int) -> np.ndarray:
    if not path.exists():
        raise EvaluationError(f"Missing label file: {path}")
    rows = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise EvaluationError(f"{path}:{ln}: expected 5 fields, got {len(parts)}")
        row = [float(x) for x in parts]
        if not (0 <= int(row[0]) < nc and int(row[0]) == row[0]):
            raise EvaluationError(f"{path}:{ln}: bad class id {parts[0]}")
        rows.append(row)
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def raw_class_counts(path: Path, nc: int) -> np.ndarray:
    counts = np.zeros(nc, dtype=np.int64)
    for line in path.read_text().splitlines():
        if line.split():
            counts[int(line.split()[0])] += 1
    return counts


def list_split_images(split_dir: Path, limit: int | None) -> list[Path]:
    imgs = sorted((p for p in (split_dir / "images").iterdir() if p.suffix.lower() in IMG_EXTS),
                  key=lambda p: p.stem)
    return imgs[:limit] if limit else imgs


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    with open(path, newline="") as f:
        return {row["stem"]: row for row in csv.DictReader(f)}


def run_predictions(model, images: list[Path], imgsz: int, device: str | None, nms_iou: float = NMS_IOU,
                    augment: bool = False):
    img_idx: list[np.ndarray] = []
    cls_l: list[np.ndarray] = []
    conf_l: list[np.ndarray] = []
    box_l: list[np.ndarray] = []
    sizes = np.zeros((len(images), 2), dtype=np.int64)
    seen = np.zeros(len(images), dtype=bool)
    abs_paths = [str(p.absolute()) for p in images]
    index = {p.stem: i for i, p in enumerate(images)}
    if len(index) != len(images):
        raise EvaluationError("Duplicate image stems in the split; cannot key predictions by stem.")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "sources.txt"
        source.write_text("\n".join(abs_paths) + "\n", encoding="utf-8")
        stream = model.predict(
            source=str(source), stream=True, batch=1, imgsz=imgsz, conf=PRED_CONF, rect=True,
            iou=nms_iou, max_det=MAX_DET, augment=augment, device=device, verbose=False,
        )
        for r in stream:
            i = index.get(Path(r.path).stem)
            if i is None:
                raise EvaluationError(f"Prediction for unknown image {r.path}")
            if seen[i]:
                raise EvaluationError(f"Duplicate prediction entry for {r.path}")
            seen[i] = True
            h, w = r.orig_shape
            sizes[i] = (w, h)
            b = r.boxes
            n = len(b)
            img_idx.append(np.full(n, i, dtype=np.int64))
            cls_l.append(b.cls.cpu().numpy().astype(np.int64))
            conf_l.append(b.conf.cpu().numpy().astype(np.float32))
            box_l.append(b.xyxy.cpu().numpy().astype(np.float32))
    if not seen.all():
        missing = [images[i].stem for i in np.flatnonzero(~seen)[:5]]
        raise EvaluationError(f"{int((~seen).sum())} images have no prediction entry, e.g. {missing}")
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dtype=dt)  # noqa: E731
    table = {
        "img": cat(img_idx, (0,), np.int64),
        "cls": cat(cls_l, (0,), np.int64),
        "conf": cat(conf_l, (0,), np.float32),
        "xyxy": cat(box_l, (0, 4), np.float32),
    }
    order = np.argsort(table["img"], kind="stable")
    return sizes, {k: v[order] for k, v in table.items()}


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.symlink_to(src)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def run_ultralytics_val(model, data_yaml: Path, split: str, images: list[Path], limit: int | None,
                        out_dir: Path, imgsz: int, batch: int, device: str | None, workers: int,
                        names: list[str], nms_iou: float = NMS_IOU, augment: bool = False) -> dict:
    import yaml

    cfg = yaml.safe_load(data_yaml.read_text())
    base = Path(cfg["path"])
    if limit:
        sub = out_dir / "_subset"
        (sub / "images").mkdir(parents=True)
        (sub / "labels").mkdir(parents=True)
        for p in images:
            link_or_copy(p.resolve(), sub / "images" / p.name)
            link_or_copy((p.parent.parent / "labels" / f"{p.stem}.txt").resolve(), sub / "labels" / f"{p.stem}.txt")
        cfg[split] = "images"
        cfg["path"] = str(sub)
        data_arg = out_dir / "_subset" / "data.yaml"
        data_arg.write_text(yaml.safe_dump(cfg))
    else:
        cfg["path"] = str(base)
        data_arg = data_yaml
    res = model.val(
        data=str(data_arg), split=split, imgsz=imgsz, batch=batch, conf=PRED_CONF, iou=nms_iou,
        augment=augment, device=device, workers=workers, plots=True, verbose=False,
        project=str(out_dir), name="ultralytics_val", exist_ok=True,
    )
    if limit:
        shutil.rmtree(out_dir / "_subset")
    box = res.box
    idx = [int(i) for i in box.ap_class_index]
    per_class = {}
    for k, c in enumerate(idx):
        per_class[names[c]] = {"ap50": float(box.all_ap[k, 0]), "ap50_95": float(box.all_ap[k].mean())}
    nt = getattr(res, "nt_per_class", None)
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": per_class,
        "precision_recall_at_internal_f1_conf": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "note": "Ultralytics P/R at its internal F1-optimal confidence on this split; "
                    "not the operating point used below.",
        },
        "n_instances_per_class": None if nt is None else {names[i]: int(nt[i]) for i in range(len(names))},
    }


def md_table(header: list[str], rows: list[list[object]]) -> str:
    def fmt(x: object) -> str:
        if isinstance(x, float):
            return "n/a" if np.isnan(x) else f"{x:.4f}"
        return str(x)

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_sweep(rows: list[dict], conf: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["conf"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    for key, label in (("precision", "precision"), ("recall", "recall"), ("f1", "F1 (micro)"),
                       ("false_alarm_rate", "image false-alarm rate")):
        ax.plot(x, [r[key] for r in rows], label=label, ls="--" if key == "false_alarm_rate" else "-")
    ax.axvline(conf, color="k", lw=0.8, ls=":", label=f"conf = {conf:.2f}")
    ax.set_xlabel("confidence threshold")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_summary(m: dict, names: list[str]) -> str:
    cfg, uv, op = m["config"], m["ultralytics"], m["operating_point"]
    out = [f"# Evaluation: {cfg['name']} ({cfg['split']})", ""]
    if cfg["partial"]:
        out += [f"> **PARTIAL RESULT**: only the first {cfg['limit']} images (sorted by stem). "
                "Development use only.", ""]
    for w in m["warnings"]:
        out += [f"> **{w}**", ""]
    out += [
        f"- weights: `{cfg['weights']}` (SHA-256 `{cfg['weights_sha256'][:16]}...`)",
        f"- images: {m['counts']['n_images']} ({m['counts']['n_empty_images']} defect-free), "
        f"boxes: {m['counts']['n_boxes']}",
        f"- imgsz {cfg['imgsz']}, matching IoU >= {cfg['iou_match']}, "
        f"confidence **{op['conf']:.2f}** ({op['conf_source']})",
        "", f"## COCO-style metrics (Ultralytics `model.val`, conf 0.001, NMS IoU {cfg['nms_iou']}"
        f"{', TTA' if cfg.get('augment') else ''})", "",
        f"mAP50 = **{uv['map50']:.4f}**, mAP50-95 = **{uv['map50_95']:.4f}**", "",
        md_table(["class", "AP50", "AP50-95"],
                 [[n, v["ap50"], v["ap50_95"]] for n, v in uv["per_class"].items()]), "",
        "Ultralytics P/R at its internal F1-optimal confidence (not our operating point): "
        f"P = {uv['precision_recall_at_internal_f1_conf']['precision']:.4f}, "
        f"R = {uv['precision_recall_at_internal_f1_conf']['recall']:.4f}", "",
        f"## Operating point (conf {op['conf']:.2f}, IoU match {cfg['iou_match']})", "",
    ]
    hdr = ["class", "TP", "FP", "FN", "precision", "recall", "F1"]
    rows = [[n, *(op["per_class"][n][k] for k in ("tp", "fp", "fn", "precision", "recall", "f1"))]
            for n in names + ["overall"]]
    out += [md_table(hdr, rows), "", "## Image level", ""]
    il = op["image_level"]
    out += [
        md_table(
            ["group", "images", "with prediction", "rate", "with TP", "TP rate"],
            [["defect-free (false alarm)", il["n_empty_images"], il["n_empty_with_prediction"],
              il["false_alarm_rate"], "-", "-"],
             ["defective", il["n_defective_images"], il["n_defective_flagged"],
              il["defective_flagged_rate"], il["n_defective_with_tp"], il["defective_tp_rate"]]]),
        "", "## Per source", "",
        md_table(["source", "images", "TP", "FP", "FN", "precision", "recall", "F1", "false-alarm rate"],
                 [[s, v["n_images"], v["tp"], v["fp"], v["fn"], v["precision"], v["recall"], v["f1"],
                   v["false_alarm_rate"]] for s, v in op["per_source"].items()]),
        "", f"Sweep: conf grid {m['sweep']['grid_min']}..{m['sweep']['grid_max']} step "
        f"{m['sweep']['grid_step']}" + (
            f"; best micro F1 {m['sweep']['best_f1']:.4f} at conf {m['sweep']['best_conf']:.2f}."
            if "best_conf" in m["sweep"] else " (informational only; conf was fixed from val)."), "",
    ]
    return "\n".join(out)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--name", required=True, help="run name; output goes to <out-root>/<name>/<split>")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="model.val batch; own predictions always use batch 1")
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=NMS_IOU,
                    help=f"NMS IoU for model.val and own predictions (default {NMS_IOU}, chosen on val)")
    ap.add_argument("--augment", action="store_true", help="test-time augmentation (Ultralytics augment=True)")
    ap.add_argument("--conf", type=float, default=None, help="fixed operating confidence (manual)")
    ap.add_argument("--conf-from", type=Path, default=None, help="val metrics.json to take conf from")
    ap.add_argument("--limit", type=int, default=None, help="dev only: first N images by stem (val only)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    try:
        return run(args, t0)
    except EvaluationError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace, t0: float) -> int:
    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO

    if args.split == "test" and args.limit:
        raise EvaluationError("--limit is not allowed on the test split.")
    if not args.weights.exists():
        raise EvaluationError(f"Weights not found: {args.weights}")
    validate_name(args.name)
    out_dir = args.out_root / args.name / (f"{args.split}_partial" if args.limit else args.split)
    if out_root_escape(args.out_root, out_dir):
        raise EvaluationError(f"{out_dir} is outside {args.out_root}")
    if out_dir.exists() and not args.overwrite:
        raise EvaluationError(f"{out_dir} exists; pass --overwrite to replace it.")

    weights_sha = sha256_file(args.weights)
    conf_fixed, conf_source, warnings = resolve_threshold_policy(
        args.split, args.conf, args.conf_from, weights_sha,
        run_cfg={"iou_match": args.iou_match, "imgsz": args.imgsz, "data": str(args.data),
                 "nms_iou": args.nms_iou, "augment": args.augment, "max_det": MAX_DET,
                 "pred_letterbox": PRED_LETTERBOX})
    if out_dir.exists() and args.split == "test":
        with open(out_dir.parent / "test_history.log", "a") as f:
            f.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} "
                    f"overwrite weights_sha256={weights_sha} conf={conf_fixed} source={conf_source}\n")
    for w in warnings:
        print(w, file=sys.stderr)

    data_cfg = yaml.safe_load(args.data.read_text())
    data_dir = Path(data_cfg["path"])
    ds_names = [data_cfg["names"][i] for i in range(int(data_cfg["nc"]))]
    nc = len(ds_names)
    split_dir = data_dir / Path(data_cfg[args.split]).parent
    images = list_split_images(split_dir, args.limit)
    if not images:
        raise EvaluationError(f"No images in {split_dir}")
    stems = [p.stem for p in images]
    manifest = load_manifest(data_dir / "manifest.csv")
    for s in stems:
        if s not in manifest:
            raise EvaluationError(f"{s} missing from manifest.csv")
        if manifest[s]["split"] != args.split:
            raise EvaluationError(f"{s}: manifest split {manifest[s]['split']} != {args.split}")

    model = YOLO(str(args.weights))
    model_names = [model.names[i] for i in sorted(model.names)]
    if model_names != ds_names:
        raise EvaluationError(f"Class names differ: model {model_names} vs dataset {ds_names}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    t = time.time()
    uv = run_ultralytics_val(model, args.data, args.split, images, args.limit, out_dir, args.imgsz,
                             args.batch, args.device, args.workers, ds_names, args.nms_iou, args.augment)
    t_val = time.time() - t

    t = time.time()
    sizes, preds = run_predictions(model, images, args.imgsz, args.device, args.nms_iou, args.augment)
    t_pred = time.time() - t

    from PIL import Image

    gt_cls, gt_box, gt_per_image = [], [], np.zeros(len(images), dtype=np.int64)
    gt_per_class = np.zeros(nc, dtype=np.int64)
    raw_per_class = np.zeros(nc, dtype=np.int64)
    manifest_per_class = np.zeros(nc, dtype=np.int64)
    size_mismatch = 0
    for i, p in enumerate(images):
        lab = p.parent.parent / "labels" / f"{p.stem}.txt"
        c, b = yolo_to_xyxy(read_label_file(lab, nc), int(sizes[i, 0]), int(sizes[i, 1]))
        gt_cls.append(c)
        gt_box.append(b)
        gt_per_image[i] = len(c)
        gt_per_class += np.bincount(c, minlength=nc)
        raw_per_class += raw_class_counts(lab, nc)
        manifest_per_class += [int(manifest[p.stem][f"n_{n}"]) for n in ds_names]
        with Image.open(p) as im:
            size_mismatch += int(im.size != (int(sizes[i, 0]), int(sizes[i, 1])))
    if not np.array_equal(gt_per_class, raw_per_class):
        raise EvaluationError(f"GT counts {gt_per_class} != raw label counts {raw_per_class}")
    if not args.limit and not np.array_equal(gt_per_class, manifest_per_class):
        raise EvaluationError(f"GT counts {gt_per_class} != manifest counts {manifest_per_class}")
    if size_mismatch:
        warnings.append(f"{size_mismatch} images: decoded size differs from file header size "
                        "(EXIF rotation); decoded size was used for the ground truth.")
    nt = uv["n_instances_per_class"]
    if nt is not None and [nt[n] for n in ds_names] != gt_per_class.tolist():
        warnings.append(f"Ultralytics instance counts {nt} differ from label-file counts "
                        f"{gt_per_class.tolist()} (it may drop duplicate label rows).")

    np.savez_compressed(
        out_dir / "predictions.npz", stems=np.array(stems), image_sizes_wh=sizes,
        img_idx=preds["img"], cls=preds["cls"], conf=preds["conf"], xyxy=preds["xyxy"],
    )
    is_tp = np.zeros(len(preds["conf"]), dtype=bool)
    starts = np.searchsorted(preds["img"], np.arange(len(images) + 1))
    for i in range(len(images)):
        s, e = starts[i], starts[i + 1]
        is_tp[s:e] = match_predictions(gt_cls[i], gt_box[i], preds["cls"][s:e], preds["conf"][s:e],
                                       preds["xyxy"][s:e], args.iou_match)

    sweep = threshold_sweep(preds["img"], preds["cls"], preds["conf"], is_tp, gt_per_class, gt_per_image)
    conf = select_best_conf(sweep) if conf_fixed is None else conf_fixed
    is_test = args.split == "test"

    res = counts_at_threshold(preds["cls"], preds["conf"], is_tp, gt_per_class, conf)
    per_class = {n: res[str(c)] for c, n in enumerate(ds_names)} | {"overall": res["overall"]}
    image_level = image_level_metrics(preds["img"], preds["conf"], is_tp, gt_per_image, conf)
    sources = np.array([manifest[s]["source"] for s in stems])
    per_source = {}
    for src in sorted(set(sources)):
        m = sources == src
        pm = m[preds["img"]]
        keep = pm & _select(preds["conf"], conf)
        tp = int(np.count_nonzero(is_tp[keep]))
        fp = int(np.count_nonzero(keep)) - tp
        fn = int(gt_per_image[m].sum()) - tp
        il = image_level_metrics(preds["img"], preds["conf"], is_tp, gt_per_image, conf, m)
        per_source[src] = {"n_images": int(m.sum()), **prf(tp, fp, fn),
                           "n_empty_images": il["n_empty_images"],
                           "n_empty_with_prediction": il["n_empty_with_prediction"],
                           "false_alarm_rate": il["false_alarm_rate"],
                           "defective_flagged_rate": il["defective_flagged_rate"],
                           "defective_tp_rate": il["defective_tp_rate"]}

    sweep_name = "conf_sweep_informational" if is_test else "conf_sweep"
    write_csv(out_dir / f"{sweep_name}.csv", sweep)
    plot_sweep(sweep, conf, out_dir / f"{sweep_name}.png")
    write_csv(out_dir / "per_class.csv", [{"class": n, **v} for n, v in per_class.items()])
    write_csv(out_dir / "per_source.csv", [{"source": s, **v} for s, v in per_source.items()])
    metrics = {
        "config": {
            "name": args.name, "split": args.split, "weights": str(args.weights),
            "weights_sha256": weights_sha, "data": str(args.data), "imgsz": args.imgsz,
            "batch": args.batch, "iou_match": args.iou_match, "val_conf": PRED_CONF,
            "nms_iou": args.nms_iou, "augment": args.augment, "max_det": MAX_DET, "pred_letterbox": PRED_LETTERBOX, "pred_batch": 1,
            "limit": args.limit,
            "partial": bool(args.limit), "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "ultralytics": ultralytics.__version__, "numpy": np.__version__},
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seconds": {"ultralytics_val": round(t_val, 1), "predict": round(t_pred, 1),
                        "total": round(time.time() - t0, 1)},
        },
        "counts": {"n_images": len(images), "n_empty_images": int((gt_per_image == 0).sum()),
                   "n_defective_images": int((gt_per_image > 0).sum()),
                   "n_boxes": int(gt_per_class.sum()),
                   "boxes_per_class": dict(zip(ds_names, map(int, gt_per_class))),
                   "n_predictions_conf_0.001": int(len(preds["conf"]))},
        "ultralytics": uv,
        "operating_point": {"conf": conf, "conf_source": conf_source, "iou_match": args.iou_match,
                            "per_class": per_class, "image_level": image_level,
                            "per_source": per_source},
        "sweep": {"grid_min": float(CONF_GRID[0]), "grid_max": float(CONF_GRID[-1]),
                  "grid_step": 0.01, "selected_on_this_split": conf_fixed is None,
                  **({} if is_test else {"best_conf": conf if conf_fixed is None else select_best_conf(sweep),
                                         "best_f1": max(r["f1"] for r in sweep)})},
        "warnings": warnings,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=True))
    (out_dir / "summary.md").write_text(build_summary(metrics, ds_names))
    print((out_dir / "summary.md").read_text())
    print(f"Wrote {out_dir} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
