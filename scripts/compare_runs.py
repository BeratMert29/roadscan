"""Compare evaluated runs: summary tables, paired image bootstrap of own mAP/F1 differences, report figures."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL_ROOT = ROOT / "reports" / "eval"
RUNS_ROOT = ROOT / "runs"
DATA_ROOT = ROOT / "data" / "processed" / "rdd4_v1"
OUT_ROOT = ROOT / "reports" / "compare"
CLASSES = ("D00", "D10", "D20", "D40")
IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
RECALL_GRID = np.linspace(0.0, 1.0, 101)

_spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).resolve().parent / "evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

SEED_RUNS = ("A5_v8n_s0", "A5_v8n_s1", "A5_v8n_s2")
FAMILIES = (("mosaic", "mosaic"), ("geo", "translate + scale"), ("hsv", "HSV colour"), ("flip", "horizontal flip"))

LABELS = {
    "B0_v8n_s0": "B0 (v8n, no augmentation)",
    "A5_v8n_s0": "A5 (v8n, default augmentation)",
    "A5_v8n_s1": "A5 seed 1",
    "A5_v8n_s2": "A5 seed 2",
    "A5_960_v8n_s0": "A5 v8n @960",
    "A5_v8s_s0_b16": "A5 YOLOv8s",
    "A5_yolo11n_s0_b16": "A5 YOLO11n",
    "A5_v8s_s0": "A5 YOLOv8s (batch 8, other PC)",
    "A5_yolo11n_s0": "A5 YOLO11n (batch 8, other PC)",
    **{f"A5_no_{f}_v8n_s0": f"A5 without {d}" for f, d in FAMILIES},
    **{f"B0_plus_{f}_v8n_s0": f"B0 + {d}" for f, d in FAMILIES},
}

GROUPS: dict[str, tuple[str, list[str]]] = {
    "augmentation": ("B0_v8n_s0", ["A5_v8n_s0"]),
    "leave_one_out": ("A5_v8n_s0", [f"A5_no_{f}_v8n_s0" for f, _ in FAMILIES]),
    "add_one": ("B0_v8n_s0", [f"B0_plus_{f}_v8n_s0" for f, _ in FAMILIES]),
    "capacity": ("A5_v8n_s0", ["A5_v8s_s0_b16", "A5_yolo11n_s0_b16", "A5_960_v8n_s0"]),
}

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
FAMILY_COLOR = {f: SERIES[i] for i, (f, _) in enumerate(FAMILIES)}
DIVERGING = ("#ec4647", "#efefef", "#257de0")


@dataclass
class Run:
    name: str
    metrics: dict
    stems: np.ndarray
    img: np.ndarray
    cls: np.ndarray
    conf: np.ndarray
    tp: np.ndarray
    order: dict[int, np.ndarray] = field(default_factory=dict)
    tp_sorted: dict[int, np.ndarray] = field(default_factory=dict)
    img_sorted: dict[int, np.ndarray] = field(default_factory=dict)
    keep: np.ndarray | None = None

    def prepare(self) -> None:
        for c in range(len(CLASSES)):
            idx = np.flatnonzero(self.cls == c)
            self.order[c] = idx[np.argsort(-self.conf[idx].astype(np.float64), kind="stable")]
            self.tp_sorted[c] = self.tp[self.order[c]].astype(np.float32)
            self.img_sorted[c] = self.img[self.order[c]]
        self.keep = self.conf.astype(np.float32) >= np.float32(self.metrics["operating_point"]["conf"])


def match_all_thresholds(gt_cls: np.ndarray, gt_boxes: np.ndarray, pred_cls: np.ndarray, pred_conf: np.ndarray,
                         pred_boxes: np.ndarray, thrs: np.ndarray) -> np.ndarray:
    n, t = len(pred_conf), len(thrs)
    is_tp = np.zeros((n, t), dtype=bool)
    if n == 0 or len(gt_cls) == 0:
        return is_tp
    order = np.argsort(-np.asarray(pred_conf, dtype=np.float64), kind="stable")
    iou = ev.box_iou(np.asarray(pred_boxes)[order], gt_boxes)
    iou[np.asarray(pred_cls)[order][:, None] != np.asarray(gt_cls)[None, :]] = -1.0
    taken = np.zeros((t, len(gt_cls)), dtype=bool)
    cols = np.arange(t)
    for rank, idx in enumerate(order):
        cand = np.where(taken, -1.0, iou[rank][None, :])
        j = np.argmax(cand, axis=1)
        hit = cand[cols, j] >= thrs
        taken[cols[hit], j[hit]] = True
        is_tp[idx] = hit
    return is_tp


def ap_101(tp_sorted: np.ndarray, w: np.ndarray, npos: float) -> np.ndarray:
    t = tp_sorted.shape[1]
    if npos <= 0:
        return np.full(t, np.nan)
    if len(w) == 0:
        return np.zeros(t)
    wt = w[:, None]
    tpc = np.cumsum(tp_sorted * wt, axis=0)
    fpc = np.cumsum((1.0 - tp_sorted) * wt, axis=0)
    denom = tpc + fpc
    prec = np.divide(tpc, denom, out=np.zeros_like(tpc), where=denom > 0)
    rec = tpc / npos
    env = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
    out = np.zeros(t)
    for k in range(t):
        idx = np.searchsorted(rec[:, k], RECALL_GRID, side="left")
        ok = idx < len(rec)
        out[k] = np.where(ok, env[np.minimum(idx, len(rec) - 1), k], 0.0).mean()
    return out


def load_gt(stems: np.ndarray, sizes: np.ndarray, split: str) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    gcls, gbox = [], []
    per_class = np.zeros((len(stems), len(CLASSES)))
    for i, stem in enumerate(stems):
        c, b = ev.yolo_to_xyxy(ev.read_label_file(DATA_ROOT / split / "labels" / f"{stem}.txt", len(CLASSES)),
                               int(sizes[i, 0]), int(sizes[i, 1]))
        gcls.append(c)
        gbox.append(b)
        per_class[i] = np.bincount(c, minlength=len(CLASSES))
    return gcls, gbox, per_class


def load_run(name: str, split: str, gt: dict) -> Run | None:
    d = EVAL_ROOT / name / split
    if not (d / "metrics.json").is_file() or not (d / "predictions.npz").is_file():
        return None
    metrics = json.loads((d / "metrics.json").read_text())
    if metrics["config"].get("partial"):
        raise SystemExit(f"{d} is a partial evaluation; compare only full-split runs.")
    z = np.load(d / "predictions.npz", allow_pickle=False)
    stems = z["stems"].astype(str)
    if "stems" not in gt:
        gt["stems"] = stems
        gt["cls"], gt["box"], gt["per_class"] = load_gt(stems, z["image_sizes_wh"], split)
    elif not np.array_equal(gt["stems"], stems):
        raise SystemExit(f"{name}: image list differs from the other runs.")
    img, cls, conf, xyxy = z["img_idx"], z["cls"].astype(np.int64), z["conf"], z["xyxy"]
    starts = np.searchsorted(img, np.arange(len(stems) + 1))
    tp = np.zeros((len(conf), len(IOU_THRS)), dtype=bool)
    for i in range(len(stems)):
        s, e = starts[i], starts[i + 1]
        if e > s:
            tp[s:e] = match_all_thresholds(gt["cls"][i], gt["box"][i], cls[s:e], conf[s:e], xyxy[s:e], IOU_THRS)
    run = Run(name, metrics, stems, img, cls, conf, tp.astype(np.float64))
    run.prepare()
    return run


def own_metrics(run: Run, gt_per_class: np.ndarray, w_img: np.ndarray) -> dict[str, np.ndarray | float]:
    npos = w_img @ gt_per_class
    ap = np.zeros((len(CLASSES), len(IOU_THRS)))
    for c in range(len(CLASSES)):
        ap[c] = ap_101(run.tp_sorted[c], w_img[run.img_sorted[c]].astype(np.float32), npos[c])
    wd = w_img[run.img] * run.keep
    tp = float(wd @ run.tp[:, 0])
    fp = float(wd.sum()) - tp
    fn = float(npos.sum()) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    return {"ap50_95": ap.mean(axis=1), "ap50": ap[:, 0], "map50_95": float(ap.mean()), "map50": float(ap[:, 0].mean()),
            "f1": f1}


def bootstrap(runs: dict[str, Run], gt_per_class: np.ndarray, n_boot: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n = len(gt_per_class)
    names = list(runs)
    out = {k: {"map50_95": np.zeros(n_boot), "f1": np.zeros(n_boot), "d40": np.zeros(n_boot)} for k in names}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        for k in names:
            m = own_metrics(runs[k], gt_per_class, w)
            out[k]["map50_95"][b] = m["map50_95"]
            out[k]["f1"][b] = m["f1"]
            out[k]["d40"][b] = m["ap50_95"][3]
    return out


def read_curve(name: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = RUNS_ROOT / name / "results.csv"
    if not path.is_file():
        return None
    with open(path, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    return (np.array([int(float(r["epoch"])) for r in rows]),
            np.array([float(r["metrics/mAP50-95(B)"]) for r in rows]))


def summarize_run(run: Run, own: dict) -> dict:
    u = run.metrics["ultralytics"]
    op = run.metrics["operating_point"]
    pc = op["per_class"]
    tp = sum(pc[c]["tp"] for c in CLASSES)
    fp = sum(pc[c]["fp"] for c in CLASSES)
    fn = sum(pc[c]["fn"] for c in CLASSES)
    curve = read_curve(run.name)
    best_ep = int(curve[0][int(np.argmax(curve[1]))]) if curve else None
    return {
        "run": run.name, "label": LABELS.get(run.name, run.name),
        "map50": u["map50"], "map50_95": u["map50_95"],
        **{f"ap50_95_{c}": u["per_class"][c]["ap50_95"] for c in CLASSES},
        "conf": op["conf"], "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn), "d40_f1": pc["D40"]["f1"],
        "false_alarm": op["image_level"]["false_alarm_rate"],
        "own_map50_95": own["map50_95"], "own_map50": own["map50"], "best_epoch": best_ep,
        "per_source_f1": {s: v["f1"] for s, v in op.get("per_source", {}).items()},
        "epochs": int(curve[0][-1]) if curve else None,
    }


def seed_noise(rows: dict[str, dict], split: str = "val") -> dict | None:
    have = [rows[s] for s in SEED_RUNS if s in rows]
    if len(have) < 2:
        return None
    res = {"n": len(have), "runs": [r["run"] for r in have], "split": split}
    for key in ("map50_95", "own_map50_95", "f1", "ap50_95_D40"):
        v = np.array([r[key] for r in have])
        res[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "range": float(v.max() - v.min()),
                    "values": v.tolist()}
    return res


def compare(groups: dict, rows: dict, boot: dict, noise: dict | None) -> list[dict]:
    out = []
    for group, (ref, cands) in groups.items():
        for cand in cands:
            rec = {"group": group, "reference": ref, "candidate": cand, "label": LABELS.get(cand, cand)}
            if ref not in rows or cand not in rows:
                rec["status"] = "pending"
                out.append(rec)
                continue
            r, c = rows[ref], rows[cand]
            rec.update(status="done",
                       d_map50_95=c["map50_95"] - r["map50_95"], d_map50=c["map50"] - r["map50"],
                       d_own_map50_95=c["own_map50_95"] - r["own_map50_95"], d_f1=c["f1"] - r["f1"],
                       **{f"d_ap50_95_{k}": c[f"ap50_95_{k}"] - r[f"ap50_95_{k}"] for k in CLASSES})
            for key in ("map50_95", "f1", "d40"):
                diff = boot[cand][key] - boot[ref][key]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                rec[f"ci_{key}"] = (float(lo), float(hi))
            ci_excl = rec["ci_map50_95"][0] > 0 or rec["ci_map50_95"][1] < 0
            same_sign = np.sign(rec["d_own_map50_95"]) == np.sign(rec["d_map50_95"])
            if not same_sign:
                rec["verdict"] = "not distinguishable (sources disagree)"
            elif noise is None or noise["n"] < 3:
                rec["verdict"] = "CI excludes 0; seed band pending" if ci_excl else "not distinguishable"
            else:
                beyond = abs(rec["d_own_map50_95"]) > noise["own_map50_95"]["range"]
                rec["verdict"] = "distinguishable" if (ci_excl and beyond) else "not distinguishable"
            out.append(rec)
    return out


def pts(x: float) -> str:
    return f"{100 * x:+.1f}"


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_summary(path: Path, split: str, rows: dict, comps: list[dict], noise: dict | None, n_boot: int,
                  agreement: list[tuple[str, float, float]]) -> None:
    parts = [f"# Run comparison ({split})", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/compare_runs.py`. "
             "Method and decision rule: `docs/experiments.md`.", "",
             "## Runs", "",
             "mAP from Ultralytics `model.val`; P/R/F1/false alarms from evaluate.py's own matching at the run's val "
             "confidence.", ""]
    parts.append(md_table(
        ["run", "mAP50", "mAP50-95", *[f"{c} AP50-95" for c in CLASSES], "conf", "P", "R", "F1", "D40 F1",
         "false alarm", "best ep"],
        [[r["run"], f"{r['map50']:.4f}", f"{r['map50_95']:.4f}", *[f"{r[f'ap50_95_{c}']:.3f}" for c in CLASSES],
          f"{r['conf']:.2f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.4f}", f"{r['d40_f1']:.3f}",
          f"{100 * r['false_alarm']:.1f}%", r["best_epoch"]] for r in rows.values()]))
    parts += ["", "## Seed noise (A5 YOLOv8n)", ""]
    if noise is None:
        parts.append("Pending: fewer than two A5 seeds evaluated.")
    else:
        if noise["split"] != split:
            parts += [f"Measured on {noise['split']} (seeds are evaluated on val only) and applied to these deltas.", ""]
        parts.append(md_table(["metric", "seeds", "mean", "std", "range (max-min)"],
                              [[k, noise["n"], f"{v['mean']:.4f}", f"{v['std']:.4f}", f"{v['range']:.4f}"]
                               for k, v in noise.items() if isinstance(v, dict)]))
    parts += ["", f"## Comparisons (paired bootstrap over images, {n_boot} resamples, 95% percentile CI)", "",
              "Deltas in mAP points (x100). `own` = mAP recomputed from evaluate.py predictions (per-image letterbox, "
              "one class per box, COCO 101-point AP); the CI is on the own-mAP delta.", ""]
    body = []
    for c in comps:
        if c["status"] != "done":
            body.append([c["group"], c["reference"], c["candidate"], "pending", "", "", "", "", "", ""])
            continue
        body.append([c["group"], c["reference"], c["candidate"], pts(c["d_map50_95"]), pts(c["d_own_map50_95"]),
                     f"[{pts(c['ci_map50_95'][0])}, {pts(c['ci_map50_95'][1])}]", pts(c["d_ap50_95_D40"]),
                     pts(c["d_f1"]), f"[{pts(c['ci_f1'][0])}, {pts(c['ci_f1'][1])}]", c["verdict"]])
    parts.append(md_table(["group", "reference", "candidate", "d mAP50-95", "d own", "own 95% CI", "d D40 AP50-95",
                           "d F1", "F1 95% CI", "verdict"], body))
    sources = sorted({s for r in rows.values() for s in r["per_source_f1"]})
    if sources:
        parts += ["", "## F1 per source (own matching, run's val confidence)", "",
                  md_table(["run", *sources], [[r["run"], *[f"{r['per_source_f1'].get(s, float('nan')):.3f}" for s in sources]]
                                               for r in rows.values()])]
    if agreement:
        parts += ["", "## Ultralytics vs own mAP50-95", "",
                  md_table(["run", "Ultralytics", "own", "own - Ultralytics"],
                           [[n, f"{u:.4f}", f"{o:.4f}", pts(o - u)] for n, u, o in agreement])]
    path.write_text("\n".join(parts) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v) for k, v in r.items()})


def style_axes(ax) -> None:
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def fig_overview(path: Path, rows: dict, noise: dict | None) -> bool:
    order = [n for n in ("B0_v8n_s0", "A5_v8n_s0", "A5_960_v8n_s0", "A5_yolo11n_s0_b16", "A5_v8s_s0_b16") if n in rows]
    if len(order) < 2:
        return False
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(order) + 1.4), dpi=200)
    y = np.arange(len(order))[::-1]
    for yi, n in zip(y, order):
        v = 100 * rows[n]["map50_95"]
        ax.plot([0, v], [yi, yi], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)
        ax.scatter([v], [yi], s=70, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
        label = f"{v:.1f}"
        if n == "A5_v8n_s0" and noise:
            vals = 100 * np.array(noise["map50_95"]["values"])
            ax.plot([vals.min(), vals.max()], [yi, yi], color=SERIES[0], linewidth=6, alpha=0.35,
                    solid_capstyle="round", zorder=2)
            label = f"{v:.1f}  (seeds {vals.min():.1f}-{vals.max():.1f})"
        ax.text(v + 0.4, yi, label, va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [LABELS.get(n, n) for n in order], fontsize=9, color=INK)
    ax.set_xlim(0, 100 * max(rows[n]["map50_95"] for n in order) + 7)
    ax.set_xlabel("val mAP50-95 (points)")
    ax.set_title("Validation mAP50-95 by run", loc="left", fontsize=11, color=INK)
    style_axes(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_ablation(path: Path, comps: list[dict], noise: dict | None) -> bool:
    panels = [(g, t) for g, t in (("leave_one_out", "Removing one family from A5 (vs A5 seed 0)"),
                                  ("add_one", "Adding one family to B0 (vs B0)"))
              if any(c["group"] == g and c["status"] == "done" for c in comps)]
    if not panels:
        return False
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 3.4), dpi=200, squeeze=False)
    band = 100 * noise["own_map50_95"]["range"] if noise and noise["n"] >= 3 else None
    for ax, (group, title) in zip(axes[0], panels):
        items = [c for c in comps if c["group"] == group]
        y = np.arange(len(items))[::-1]
        if band is not None:
            ax.axvspan(-band, band, color=GRID, alpha=0.9, zorder=0)
            ax.text(band, y.max() + 0.6, " seed range", fontsize=8, color=INK2, va="center")
        ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
        lo_all, hi_all = [0.0], [0.0]
        for yi, c in zip(y, items):
            fam = c["candidate"].split("_")[2]
            if c["status"] != "done":
                ax.text(0, yi, "  pending", va="center", fontsize=8, color=INK2)
                continue
            d = 100 * c["d_own_map50_95"]
            lo, hi = (100 * v for v in c["ci_map50_95"])
            lo_all.append(lo)
            hi_all.append(hi)
            ax.plot([lo, hi], [yi, yi], color=FAMILY_COLOR[fam], linewidth=2, solid_capstyle="round", zorder=2)
            ax.scatter([d], [yi], s=64, color=FAMILY_COLOR[fam], edgecolor="white", linewidth=2, zorder=3)
            ax.text(hi + 0.15, yi, f"{d:+.1f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [dict(FAMILIES)[c["candidate"].split("_")[2]] for c in items], fontsize=9, color=INK)
        span = max(abs(min(lo_all)), abs(max(hi_all)), band or 0) + 1.2
        ax.set_xlim(-span, span)
        ax.set_ylim(-0.7, len(items) - 0.1)
        ax.set_xlabel("delta own mAP50-95 (points), 95% bootstrap CI")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        style_axes(ax)
        ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_curves(path: Path, rows: dict) -> bool:
    panels = [
        ("Augmentation", [("B0_v8n_s0", INK2, "--"), ("A5_v8n_s0", INK, "-"), ("A5_v8n_s1", INK, ":"),
                          ("A5_v8n_s2", INK, "-.")]),
        ("A5 minus one family", [("A5_v8n_s0", INK, "-")] +
         [(f"A5_no_{f}_v8n_s0", FAMILY_COLOR[f], "-") for f, _ in FAMILIES]),
        ("B0 plus one family", [("B0_v8n_s0", INK2, "--")] +
         [(f"B0_plus_{f}_v8n_s0", FAMILY_COLOR[f], "-") for f, _ in FAMILIES]),
        ("Capacity", [("A5_v8n_s0", INK, "-"), ("A5_v8s_s0_b16", SERIES[4], "-"), ("A5_yolo11n_s0_b16", SERIES[5], "-")]),
    ]
    curves = {n: read_curve(n) for _, ser in panels for n, _, _ in ser}
    if sum(c is not None for c in curves.values()) < 2:
        return False
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=200, sharex=True, sharey=True)
    for ax, (title, ser) in zip(axes.flat, panels):
        ends = []
        for name, color, ls in ser:
            cur = curves[name]
            if cur is None:
                continue
            ax.plot(cur[0], 100 * cur[1], color=color, linestyle=ls, linewidth=2 if ls == "-" else 1.6)
            ends.append([100 * cur[1][-1], name, color])
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 1.1)
        for yv, name, color in ends:
            short = LABELS.get(name, name).replace("A5 without ", "- ").replace("B0 + ", "+ ")
            short = short.replace(" (v8n, no augmentation)", "").replace(" (v8n, default augmentation)", " s0")
            ax.text(101.5, yv, short, fontsize=7.5, color=INK, va="center")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("val mAP50-95 (points)")
    axes[0, 0].set_xlim(0, 100)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_per_class(path: Path, comps: list[dict]) -> bool:
    items = [c for c in comps if c["status"] == "done" and c["group"] in ("leave_one_out", "add_one", "capacity")]
    if not items:
        return False
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    m = np.array([[100 * c[f"d_ap50_95_{k}"] for k in CLASSES] for c in items])
    lim = max(1.0, float(np.abs(m).max()))
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(items) + 1.5), dpi=200)
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    ax.imshow(m, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:+.1f}", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=9, color=INK)
    ax.set_yticks(range(len(items)), [f"{c['label']}  vs {c['reference'].split('_')[0]}" for c in items],
                  fontsize=8.5, color=INK)
    ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(items)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("delta AP50-95 per class (points, Ultralytics)", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--name", default="study", help="output folder under reports/compare/")
    ap.add_argument("--extra", nargs="*", default=["A5_v8s_s0", "A5_yolo11n_s0"],
                    help="additional runs listed in the table only")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selected", default=None,
                    help="final model chosen on val (docs/experiments.md); adds the comparison B0 -> selected")
    ap.add_argument("--no-figures", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    groups = dict(GROUPS)
    if args.selected:
        groups["selected_vs_baseline"] = ("B0_v8n_s0", [args.selected])
    wanted = list(dict.fromkeys([*SEED_RUNS, "B0_v8n_s0",
                                 *(n for ref, cands in groups.values() for n in (ref, *cands)), *args.extra]))
    gt: dict = {}
    runs: dict[str, Run] = {}
    for name in wanted:
        r = load_run(name, args.split, gt)
        if r is not None:
            runs[name] = r
            print(f"loaded {name}", flush=True)
    if not runs:
        print(f"No evaluated runs found for split {args.split}.", file=sys.stderr)
        return 1
    ones = np.ones(len(gt["stems"]))
    own = {n: own_metrics(r, gt["per_class"], ones) for n, r in runs.items()}
    rows = {n: summarize_run(r, own[n]) for n, r in runs.items()}
    if args.split == "val":
        noise = seed_noise(rows)
    else:
        val_gt: dict = {}
        val_rows = {}
        for name in SEED_RUNS:
            r = load_run(name, "val", val_gt)
            if r is not None:
                val_rows[name] = summarize_run(r, own_metrics(r, val_gt["per_class"], np.ones(len(val_gt["stems"]))))
        noise = seed_noise(val_rows, "val")
    needed = {n for ref, cands in groups.values() for n in (ref, *cands) if n in runs}
    print(f"bootstrap: {args.bootstrap} resamples over {len(ones)} images, {len(needed)} runs", flush=True)
    boot = bootstrap({n: runs[n] for n in needed}, gt["per_class"], args.bootstrap, args.seed)
    comps = compare(groups, rows, boot, noise)
    agreement = [(n, rows[n]["map50_95"], rows[n]["own_map50_95"]) for n in rows]

    out = OUT_ROOT / args.name / args.split
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", list(rows.values()))
    write_csv(out / "comparisons.csv", comps)
    (out / "seed_noise.json").write_text(json.dumps(noise, indent=2))
    (out / "config.json").write_text(json.dumps(dict(split=args.split, bootstrap=args.bootstrap, seed=args.seed,
                                                     selected=args.selected,
                                                     iou_thresholds=IOU_THRS.tolist(), runs=list(runs),
                                                     created=datetime.now().isoformat(timespec="seconds")), indent=2))
    write_summary(out / "summary.md", args.split, rows, comps, noise, args.bootstrap, agreement)
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        made = [p.name for p, ok in ((out / "overview.png", fig_overview(out / "overview.png", rows, noise)),
                                     (out / "ablation_delta.png", fig_ablation(out / "ablation_delta.png", comps, noise)),
                                     (out / "learning_curves.png", fig_curves(out / "learning_curves.png", rows)),
                                     (out / "per_class_delta.png", fig_per_class(out / "per_class_delta.png", comps)))
                if ok]
        print("figures:", ", ".join(made) or "none yet")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
