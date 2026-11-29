#!/usr/bin/env python3
"""Independent verification of a processed YOLO object-detection dataset."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLITS = ("train", "val", "test")
TARGET_SHARE = {"train": 70.0, "val": 15.0, "test": 15.0}
SHARE_TOLERANCE_PP = 5.0
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
RAW_TO_NEW = {0: 0, 1: 1, 2: 2, 4: 3}
RAW_OTHER = 3
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_YAML = {
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 4,
    "names": CLASS_NAMES,
}
MANIFEST_COLS = [
    "stem", "source", "orig_split", "split", "group", "sha256", "phash",
    "n_D00", "n_D10", "n_D20", "n_D40", "n_dropped_other",
]
DROPPED_COLS = ["stem", "source", "orig_split", "reason", "kept_stem"]
LABEL_TOL = 1e-5
MAX_EXAMPLES = 10

Box = tuple[int, float, float, float, float]


@dataclass
class CheckResult:
    num: str
    name: str
    errors: list[str] = field(default_factory=list)
    n_errors: int = 0
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.n_errors == 0


class Checker:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []

    def record(self, num: str, name: str, errors: list[str], note: str = "") -> CheckResult:
        res = CheckResult(num, name, errors[:MAX_EXAMPLES * 2], len(errors), note)
        self.results.append(res)
        status = "PASS" if res.ok else "FAIL"
        extra = f" ({note})" if note else ""
        print(f"[{status}] {num}. {name}{extra}")
        if not res.ok:
            print(f"        {res.n_errors} problem(s); first {min(MAX_EXAMPLES, res.n_errors)}:")
            for e in errors[:MAX_EXAMPLES]:
                print(f"        - {e}")
        sys.stdout.flush()
        return res

    @property
    def failed(self) -> bool:
        return any(not r.ok for r in self.results)


def _hash_job(job: tuple[str, bool]) -> tuple[str, str | None, int | None, str | None]:
    path, want_phash = job
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        sha = h.hexdigest()
    except OSError as exc:
        return path, None, None, f"read error: {exc}"
    if not want_phash:
        return path, sha, None, None
    try:
        import imagehash
        from PIL import Image

        with Image.open(path) as im:
            ph = imagehash.phash(im)
        return path, sha, int(str(ph), 16), None
    except Exception as exc:  # noqa: BLE001
        return path, sha, None, f"pHash error: {type(exc).__name__}: {exc}"


def run_hashing(
    jobs: list[tuple[str, bool]], workers: int
) -> dict[str, tuple[str | None, int | None, str | None]]:
    out: dict[str, tuple[str | None, int | None, str | None]] = {}
    if not jobs:
        return out
    if workers <= 1:
        for j in jobs:
            p, s, ph, e = _hash_job(j)
            out[p] = (s, ph, e)
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (p, s, ph, e) in enumerate(ex.map(_hash_job, jobs, chunksize=64), 1):
            out[p] = (s, ph, e)
            if i % 5000 == 0:
                print(f"    hashed {i}/{len(jobs)}")
                sys.stdout.flush()
    return out


def parse_raw_label(text: str) -> tuple[list[Box], int]:
    boxes: list[Box] = []
    bad = 0
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            bad += 1
            continue
        try:
            cls = int(parts[0])
            xc, yc, w, h = (float(p) for p in parts[1:])
        except ValueError:
            bad += 1
            continue
        vals = (xc, yc, w, h)
        if (
            not all(math.isfinite(v) for v in vals)
            or cls not in (0, 1, 2, 3, 4)
            or not all(0.0 <= v <= 1.0 for v in vals)
            or w <= 0
            or h <= 0
        ):
            bad += 1
            continue
        boxes.append((cls, xc, yc, w, h))
    return boxes, bad


def parse_processed_label(text: str) -> tuple[list[Box], list[str]]:
    boxes: list[Box] = []
    errs: list[str] = []
    for ln, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            errs.append(f"line {ln}: blank line")
            continue
        if len(parts) != 5:
            errs.append(f"line {ln}: {len(parts)} fields (need 5): {line!r}")
            continue
        try:
            cls = int(parts[0])
            xc, yc, w, h = (float(p) for p in parts[1:])
        except ValueError:
            errs.append(f"line {ln}: non-numeric: {line!r}")
            continue
        if not all(math.isfinite(v) for v in (xc, yc, w, h)):
            errs.append(f"line {ln}: non-finite value: {line!r}")
        elif not 0 <= cls <= 3:
            errs.append(f"line {ln}: class {cls} not in 0..3")
        elif not (0 <= xc <= 1 and 0 <= yc <= 1):
            errs.append(f"line {ln}: center outside [0,1]: {line!r}")
        elif not (0 < w <= 1 and 0 < h <= 1):
            errs.append(f"line {ln}: w/h outside (0,1]: {line!r}")
        else:
            boxes.append((cls, xc, yc, w, h))
    return boxes, errs


def expected_from_raw(raw_boxes: list[Box]) -> list[Box]:
    return [(RAW_TO_NEW[c], x, y, w, h) for c, x, y, w, h in raw_boxes if c in RAW_TO_NEW]


def multiset_equal(a: list[Box], b: list[Box], tol: float = LABEL_TOL) -> bool:
    if len(a) != len(b):
        return False
    pool = sorted(b)
    for box in sorted(a):
        for i, cand in enumerate(pool):
            if cand[0] == box[0] and all(abs(cand[k] - box[k]) <= tol for k in range(1, 5)):
                pool.pop(i)
                break
        else:
            return False
    return True


def source_of(stem: str) -> str:
    return re.sub(r"_\d+$", "", stem)


@dataclass
class SplitFiles:
    images: dict[str, list[Path]] = field(default_factory=lambda: defaultdict(list))
    labels: dict[str, list[Path]] = field(default_factory=lambda: defaultdict(list))
    unexpected: list[str] = field(default_factory=list)


def scan_split(split_dir: Path, strict: bool) -> SplitFiles:
    sf = SplitFiles()
    img_dir, lab_dir = split_dir / "images", split_dir / "labels"
    if img_dir.is_dir():
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                sf.images[p.stem].append(p)
            else:
                sf.unexpected.append(str(p))
    if lab_dir.is_dir():
        for p in sorted(lab_dir.iterdir()):
            if p.is_file() and p.suffix == ".txt":
                sf.labels[p.stem].append(p)
            elif not (p.is_file() and p.suffix == ".cache"):
                sf.unexpected.append(str(p))
    if strict and split_dir.is_dir():
        for p in sorted(split_dir.iterdir()):
            if p.name in ("images", "labels") and p.is_dir():
                continue
            if p.is_file() and p.suffix == ".cache":
                continue
            sf.unexpected.append(str(p))
    return sf


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape, 8)
    return _POP8[b].sum(axis=-1, dtype=np.uint8)


@dataclass
class PairStats:
    cross_le: dict[int, int]
    within_zero: int
    examples: list[tuple[int, str, str, str, str]]


def pair_stats(
    hashes: np.ndarray,
    split_codes: np.ndarray,
    stems: list[str],
    thresholds: list[int],
    example_limit: int,
    base_threshold: int,
    chunk: int = 512,
) -> PairStats:
    n = len(hashes)
    cross_le = {t: 0 for t in thresholds}
    within_zero = 0
    examples: list[tuple[int, str, str, str, str]] = []
    tmax = max(thresholds)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = popcount64(hashes[s:e, None] ^ hashes[None, s:])
        ii = np.arange(s, e)[:, None]
        jj = np.arange(s, n)[None, :]
        upper = jj > ii
        cross = split_codes[s:e, None] != split_codes[None, s:]
        close = (d <= tmax) & upper
        if not close.any():
            continue
        within_zero += int(((d == 0) & upper & ~cross).sum())
        cmask = close & cross
        for t in thresholds:
            cross_le[t] += int((cmask & (d <= t)).sum())
        if len(examples) < example_limit:
            ri, ci = np.nonzero(cmask & (d <= base_threshold))
            for r, c in zip(ri.tolist(), ci.tolist()):
                a, b = s + r, s + c
                examples.append(
                    (int(d[r, c]), stems[a], str(split_codes[a]), stems[b], str(split_codes[b]))
                )
                if len(examples) >= example_limit:
                    break
    return PairStats(cross_le, within_zero, examples)


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        cells = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("processed", type=Path)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--phash-threshold", type=int, default=8)
    ap.add_argument("--source-thresholds", default="",
                    help="comma list SRC=N,... overriding --phash-threshold per source")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    proc: Path = args.processed.resolve()
    raw: Path = args.raw.resolve()
    thr: int = args.phash_threshold
    src_thr: dict[str, int] = {}
    for item in filter(None, (x.strip() for x in args.source_thresholds.split(","))):
        k, sep, v = item.partition("=")
        if not sep or not v.strip().lstrip("-").isdigit():
            ap.error(f"bad --source-thresholds entry: {item!r}")
        src_thr[k.strip()] = int(v)

    def thr_of(src: str) -> int:
        return src_thr.get(src, thr)

    ck = Checker()
    warns: list[str] = []
    md: list[str] = [f"# Dataset verification report\n\n- processed: `{proc}`\n- raw: `{raw}`\n"
                     f"- pHash threshold: {thr} (per-source overrides: {src_thr or 'none'})\n"]

    if not proc.is_dir() or not raw.is_dir():
        print(f"ERROR: missing directory (processed={proc.is_dir()}, raw={raw.is_dir()})")
        return 1

    print("Scanning raw ...")
    raw_files = {s: scan_split(raw / s, strict=False) for s in SPLITS}
    raw_img: dict[str, tuple[str, Path]] = {}
    raw_dup_stems: list[str] = []
    raw_lab: dict[str, Path] = {}
    for s in SPLITS:
        for stem, paths in raw_files[s].images.items():
            if stem in raw_img or len(paths) > 1:
                raw_dup_stems.append(stem)
            raw_img.setdefault(stem, (s, paths[0]))
        for stem, paths in raw_files[s].labels.items():
            raw_lab.setdefault(stem, paths[0])
    print(f"  raw images: {len(raw_img)}")
    if raw_dup_stems:
        warns.append(f"raw stems not unique across splits/extensions: {len(raw_dup_stems)} "
                     f"(e.g. {raw_dup_stems[:3]})")

    print("Scanning processed ...")
    pf = {s: scan_split(proc / s, strict=True) for s in SPLITS}

    errs: list[str] = []
    yml_path = proc / "data.yaml"
    if not yml_path.is_file():
        errs.append("data.yaml missing")
    else:
        try:
            cfg = yaml.safe_load(yml_path.read_text())
        except yaml.YAMLError as exc:
            cfg = None
            errs.append(f"data.yaml unparsable: {exc}")
        if isinstance(cfg, dict):
            expected_keys = {"path", *EXPECTED_YAML}
            if set(cfg) != expected_keys:
                errs.append(f"keys {sorted(cfg)} != expected {sorted(expected_keys)}")
            for k, v in EXPECTED_YAML.items():
                if k in cfg and cfg[k] != v:
                    errs.append(f"{k}: {cfg[k]!r} != {v!r}")
            pth = cfg.get("path")
            if not isinstance(pth, str) or not os.path.isabs(pth):
                errs.append(f"path must be an absolute string, got {pth!r}")
            elif not Path(pth).is_dir():
                errs.append(f"path does not exist: {pth}")
            else:
                if Path(pth).resolve() != proc:
                    errs.append(f"path {pth} does not point at {proc}")
                for k in SPLITS:
                    if isinstance(cfg.get(k), str) and not (Path(pth) / cfg[k]).is_dir():
                        errs.append(f"{k} dir does not exist: {Path(pth) / cfg[k]}")
        elif cfg is not None:
            errs.append("data.yaml is not a mapping")
    ck.record("1", "data.yaml keys/values/paths", errs)

    errs = []
    for s in SPLITS:
        if not (proc / s / "images").is_dir():
            errs.append(f"{s}/images missing")
        if not (proc / s / "labels").is_dir():
            errs.append(f"{s}/labels missing")
    stem_split: dict[str, list[str]] = defaultdict(list)
    for s in SPLITS:
        f = pf[s]
        for stem, paths in f.images.items():
            if len(paths) > 1:
                errs.append(f"{s}: stem {stem} has {len(paths)} image files")
            stem_split[stem].append(s)
            if stem not in f.labels:
                errs.append(f"{s}: image {stem} has no label file")
        for stem, paths in f.labels.items():
            if stem not in f.images:
                errs.append(f"{s}: label {stem}.txt has no image")
        for u in f.unexpected:
            errs.append(f"unexpected file/dir: {u}")
    for stem, ss in stem_split.items():
        if len(ss) > 1:
            errs.append(f"stem {stem} appears in multiple splits: {ss}")
    for p in sorted(proc.iterdir()):
        if p.name not in {"data.yaml", "manifest.csv", "dropped.csv", "verification_report.md", "split_summary.md",
                          *SPLITS}:
            warns.append(f"unexpected entry in processed root: {p.name}")
    ck.record("2", "image/label pairing, unique stems, no unexpected files", errs,
              note=f"{len(stem_split)} images")

    disk: dict[str, tuple[str, Path, Path | None]] = {}
    for s in SPLITS:
        for stem, paths in pf[s].images.items():
            lab = pf[s].labels.get(stem)
            disk.setdefault(stem, (s, paths[0], lab[0] if lab else None))

    print("Reading labels ...")
    proc_boxes: dict[str, list[Box]] = {}
    err3: list[str] = []
    err4: list[str] = []
    raw_dropped_other: dict[str, int] = {}
    n_malformed_total = 0
    for stem, (s, _img, lab) in disk.items():
        if lab is None:
            continue
        boxes, le = parse_processed_label(read_text(lab))
        proc_boxes[stem] = boxes
        err3.extend(f"{s}/{stem}: {e}" for e in le)
        rl = raw_lab.get(stem)
        if stem not in raw_img:
            err4.append(f"{s}/{stem}: no raw image with this stem")
            continue
        if rl is None:
            rboxes, bad = [], 0
            warns.append(f"raw label missing for {stem}; treated as empty")
        else:
            rboxes, bad = parse_raw_label(read_text(rl))
        n_malformed_total += bad
        raw_dropped_other[stem] = sum(1 for b in rboxes if b[0] == RAW_OTHER)
        exp = expected_from_raw(rboxes)
        if not le and not multiset_equal(boxes, exp):
            err4.append(
                f"{s}/{stem}: label differs from raw (expected {len(exp)} boxes, "
                f"got {len(boxes)}); expected classes {sorted(Counter(b[0] for b in exp).items())}, "
                f"got {sorted(Counter(b[0] for b in boxes).items())}"
                + (f"; expected {sorted(exp)} got {sorted(boxes)}" if len(exp) + len(boxes) <= 6 else "")
            )
        elif le:
            err4.append(f"{s}/{stem}: skipped fidelity compare (invalid label)")
    ck.record("3", "label validity (5 fields, class 0..3, ranges, finite)", err3)
    ck.record("4", "label fidelity vs raw (drop malformed + class 3, remap 4->3)", err4,
              note=f"{n_malformed_total} malformed raw lines dropped across kept images")

    proc_jobs = [(str(p), True) for _, (_s, p, _l) in disk.items()]
    raw_jobs = [(str(raw_img[st][1]), False) for st in disk if st in raw_img]
    dropped_df: pd.DataFrame | None = None
    drop_path = proc / "dropped.csv"
    if drop_path.is_file():
        try:
            dropped_df = pd.read_csv(drop_path, dtype=str, keep_default_na=False)
        except Exception as exc:  # noqa: BLE001
            dropped_df = None
            warns.append(f"dropped.csv unreadable: {exc}")
    drop_jobs: list[tuple[str, bool]] = []
    if dropped_df is not None and "stem" in dropped_df:
        drop_jobs = [(str(raw_img[st][1]), True) for st in dropped_df["stem"] if st in raw_img]
    print(f"Hashing {len(proc_jobs)} processed + {len(raw_jobs)} raw + {len(drop_jobs)} dropped "
          f"images with {args.workers} worker(s) ...")
    hres = run_hashing(proc_jobs + raw_jobs + drop_jobs, args.workers)

    errs = []
    proc_sha: dict[str, str] = {}
    proc_ph: dict[str, int] = {}
    unreadable: list[str] = []
    for stem, (s, p, _l) in disk.items():
        psha, pph, perr = hres[str(p)]
        if perr:
            unreadable.append(f"{s}/{stem}: {perr}")
        if psha:
            proc_sha[stem] = psha
        if pph is not None:
            proc_ph[stem] = pph
        if stem not in raw_img:
            continue
        rsha = hres[str(raw_img[stem][1])][0]
        if rsha != psha:
            errs.append(f"{s}/{stem}: sha256 differs from raw {raw_img[stem][1].name}")
    ck.record("5", "image fidelity (SHA-256 equals raw file)", errs + unreadable)

    errs = []
    dropped_stems: set[str] = set()
    if dropped_df is None:
        if not drop_path.is_file():
            errs.append("dropped.csv missing")
    else:
        miss = [c for c in DROPPED_COLS if c not in dropped_df.columns]
        if miss:
            errs.append(f"dropped.csv missing columns {miss}")
        else:
            dl = dropped_df["stem"].tolist()
            dropped_stems = set(dl)
            for st, c in Counter(dl).items():
                if c > 1:
                    errs.append(f"dropped.csv: stem {st} listed {c} times")
            for row in dropped_df.itertuples(index=False):
                if row.stem not in raw_img:
                    errs.append(f"dropped {row.stem}: not a raw image")
                if row.stem in disk:
                    errs.append(f"dropped {row.stem}: also present in processed/{disk[row.stem][0]}")
                if row.kept_stem not in disk:
                    errs.append(f"dropped {row.stem}: kept_stem {row.kept_stem!r} not in processed")
                if row.stem in raw_img and row.orig_split != raw_img[row.stem][0]:
                    errs.append(f"dropped {row.stem}: orig_split {row.orig_split} != "
                                f"{raw_img[row.stem][0]}")
    for stem, (s, _p) in raw_img.items():
        if stem not in disk and stem not in dropped_stems:
            errs.append(f"raw {s}/{stem}: neither processed nor in dropped.csv")
    for stem in disk:
        if stem not in raw_img:
            errs.append(f"processed {stem}: not in raw")
    ck.record("6", "accounting (every raw image processed xor dropped; kept_stem valid)", errs,
              note=f"raw={len(raw_img)} processed={len(disk)} dropped={len(dropped_stems)}")

    by_sha: dict[str, list[str]] = defaultdict(list)
    for stem, sh in proc_sha.items():
        by_sha[sh].append(stem)
    errs = []
    for sh, stems in by_sha.items():
        sp = {disk[st][0] for st in stems}
        if len(sp) > 1:
            errs.append(f"sha {sh[:12]}: {[(st, disk[st][0]) for st in stems[:4]]}")
    ck.record("7", "no exact (SHA-256) duplicates across splits", errs)
    n_dup_groups = sum(1 for v in by_sha.values() if len(v) > 1)

    print("Pairwise pHash analysis ...")
    split_code = {s: i for i, s in enumerate(SPLITS)}
    src_stems: dict[str, list[str]] = defaultdict(list)
    for stem in proc_ph:
        src_stems[source_of(stem)].append(stem)
    cross_tot = {0: 0, 2: 0, 4: 0}
    within_zero_tot = 0
    all_examples: list[tuple[int, str, str, str, str]] = []
    per_source: list[dict[str, object]] = []
    for src, stems in sorted(src_stems.items()):
        t0 = thr_of(src)
        h = np.array([proc_ph[s] for s in stems], dtype=np.uint64)
        codes = np.array([split_code[disk[s][0]] for s in stems], dtype=np.int8)
        ps = pair_stats(h, codes, stems, [t0, t0 + 2, t0 + 4], 50, t0)
        for off in cross_tot:
            cross_tot[off] += ps.cross_le[t0 + off]
        within_zero_tot += ps.within_zero
        per_source.append({"source": src, "images": len(stems), "threshold": t0,
                           "pairs <= thr": ps.cross_le[t0], "<= thr+2": ps.cross_le[t0 + 2],
                           "<= thr+4": ps.cross_le[t0 + 4], "within-split d=0": ps.within_zero})
        all_examples.extend(ps.examples)
        print(f"  {src}: n={len(stems)} thr={t0} cross<=thr: {ps.cross_le[t0]}")
    errs = [
        f"d={d}: {a} ({SPLITS[int(sa)]}) <-> {b} ({SPLITS[int(sb)]})"
        for d, a, sa, b, sb in sorted(all_examples)
    ]
    if cross_tot[0] > len(errs):
        errs.append(f"... {cross_tot[0]} cross-split pairs in total")
    res = ck.record("8", "no cross-split same-source pHash pairs within the source threshold",
                    errs if cross_tot[0] else [],
                    note=f"{cross_tot[0]} pairs; thresholds default {thr}, overrides {src_thr or 'none'}")
    if cross_tot[0]:
        res.n_errors = cross_tot[0]
    if unreadable:
        warns.append(f"{len(unreadable)} image(s) unreadable for pHash (see check 5)")

    errs = []
    man_path = proc / "manifest.csv"
    manifest: pd.DataFrame | None = None
    if not man_path.is_file():
        errs.append("manifest.csv missing")
    else:
        manifest = pd.read_csv(man_path, dtype=str, keep_default_na=False)
        miss = [c for c in MANIFEST_COLS if c not in manifest.columns]
        if miss:
            errs.append(f"manifest.csv missing columns {miss}")
            manifest = None
    if manifest is not None:
        ms = manifest["stem"].tolist()
        for st, c in Counter(ms).items():
            if c > 1:
                errs.append(f"manifest: stem {st} listed {c} times")
        for st in set(ms) - set(disk):
            errs.append(f"manifest stem {st} not on disk")
        for st in set(disk) - set(ms):
            errs.append(f"on-disk stem {st} missing from manifest")
        grp_splits: dict[str, set[str]] = defaultdict(set)
        for r in manifest.to_dict("records"):
            st = r["stem"]
            if st not in disk:
                continue
            s = disk[st][0]
            if r["split"] != s:
                errs.append(f"{st}: manifest split {r['split']} != disk {s}")
            if r["source"] != source_of(st):
                errs.append(f"{st}: manifest source {r['source']} != {source_of(st)}")
            if st in raw_img and r["orig_split"] != raw_img[st][0]:
                errs.append(f"{st}: manifest orig_split {r['orig_split']} != {raw_img[st][0]}")
            cnt = Counter(b[0] for b in proc_boxes.get(st, []))
            for ci, cn in enumerate(CLASS_NAMES):
                try:
                    mv = int(r[f"n_{cn}"])
                except ValueError:
                    mv = -1
                if mv != cnt.get(ci, 0):
                    errs.append(f"{st}: n_{cn} manifest {r[f'n_{cn}']} != disk {cnt.get(ci, 0)}")
            try:
                mo = int(r["n_dropped_other"])
            except ValueError:
                mo = -1
            if st in raw_dropped_other and mo != raw_dropped_other[st]:
                errs.append(f"{st}: n_dropped_other manifest {r['n_dropped_other']} != "
                            f"raw class-3 count {raw_dropped_other[st]}")
            if st in proc_sha and r["sha256"].lower() != proc_sha[st]:
                errs.append(f"{st}: manifest sha256 != recomputed")
            if st in proc_ph:
                try:
                    ok = int(r["phash"], 16) == proc_ph[st]
                except ValueError:
                    ok = False
                if not ok:
                    errs.append(f"{st}: manifest phash {r['phash']!r} != recomputed "
                                f"{proc_ph[st]:016x}")
            grp_splits[r["group"]].add(s)
        for g, ss in grp_splits.items():
            if len(ss) > 1:
                errs.append(f"group {g} spans splits {sorted(ss)}")
    ck.record("9", "manifest consistency (split/source/orig_split/counts/hashes/groups)", errs)

    rows = []
    for stem, (s, _p, _l) in disk.items():
        cnt = Counter(b[0] for b in proc_boxes.get(stem, []))
        rows.append({"stem": stem, "split": s, "source": source_of(stem),
                     "empty": int(sum(cnt.values()) == 0),
                     **{f"n_{n}": cnt.get(i, 0) for i, n in enumerate(CLASS_NAMES)}})
    df = pd.DataFrame(rows)
    soft_md: list[str] = []
    if not df.empty:
        total = len(df)
        g = df.groupby("split")
        tab = pd.DataFrame({
            "images": g.size(),
            "pct_total": g.size() / total * 100,
            "empty_pct": g["empty"].mean() * 100,
            **{f"n_{n}": g[f"n_{n}"].sum() for n in CLASS_NAMES},
        }).reindex(list(SPLITS)).fillna(0)
        tab["images"] = tab["images"].astype(int)
        tab.index.name = "split"
        soft_md.append("## Per-split summary\n\n" + md_table(tab))

        def share_table(counts: pd.DataFrame, label: str) -> pd.DataFrame:
            counts = counts.reindex(columns=list(SPLITS)).fillna(0)
            pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
            out = counts.astype(int).copy()
            for s in SPLITS:
                out[f"{s}_%"] = pct[s].fillna(0)
            out.index.name = label
            for key, row in pct.iterrows():
                for s in SPLITS:
                    v = row[s]
                    if not np.isnan(v) and abs(v - TARGET_SHARE[s]) > SHARE_TOLERANCE_PP:
                        warns.append(f"{label} {key}: {s} share {v:.1f}% deviates from "
                                     f"{TARGET_SHARE[s]:.0f}% by >{SHARE_TOLERANCE_PP:.0f}pp")
            return out

        cls_counts = pd.DataFrame({s: [df.loc[df.split == s, f"n_{n}"].sum() for n in CLASS_NAMES]
                                   for s in SPLITS}, index=CLASS_NAMES)
        soft_md.append("## Boxes per class: split shares\n\n" + md_table(share_table(cls_counts, "class")))
        src_counts = df.groupby(["source", "split"]).size().unstack(fill_value=0)
        soft_md.append("## Images per source: split shares\n\n" + md_table(share_table(src_counts, "source")))
        known = {"China_Drone", "China_MotorBike", "Czech", "India", "Japan", "Norway",
                 "United_States"}
        if set(df.source) - known:
            warns.append(f"unknown sources: {sorted(set(df.source) - known)}")

    ps_df = pd.DataFrame(per_source)
    if not ps_df.empty:
        tot = {"source": "TOTAL", "images": int(ps_df["images"].sum()), "threshold": "-",
               "pairs <= thr": cross_tot[0], "<= thr+2": cross_tot[2], "<= thr+4": cross_tot[4],
               "within-split d=0": within_zero_tot}
        ps_df = pd.concat([ps_df, pd.DataFrame([tot])], ignore_index=True)
    soft_md.append(
        "## pHash near-leakage (same source, cross-split pairs, per-source thresholds)\n\n"
        + md_table(ps_df, index=False)
        + f"\n\nWithin-split same-source pairs at distance 0: **{within_zero_tot}**\n"
          f"\nSHA-256 duplicate groups inside processed (same split): "
          f"{sum(1 for v in by_sha.values() if len({disk[s][0] for s in v}) == 1 and len(v) > 1)} "
          f"(of {n_dup_groups} groups with >1 file)\n"
    )

    if dropped_df is not None and not dropped_df.empty and set(DROPPED_COLS) <= set(dropped_df.columns):
        far = same_sha = checked = 0
        far_ex: list[str] = []
        for r in dropped_df.itertuples(index=False):
            if r.stem not in raw_img or r.kept_stem not in disk:
                continue
            ds, dph, _e = hres.get(str(raw_img[r.stem][1]), (None, None, None))
            kph = proc_ph.get(r.kept_stem)
            if dph is None or kph is None:
                continue
            checked += 1
            same_sha += int(ds == proc_sha.get(r.kept_stem))
            d = int(popcount64(np.uint64(dph) ^ np.uint64(kph)))
            if d > thr_of(r.source):
                far += 1
                far_ex.append(f"{r.stem}->{r.kept_stem} (d={d})")
        soft_md.append(
            f"## Dropped images\n\n{len(dropped_df)} rows; reasons: "
            f"{dict(Counter(dropped_df['reason']))}\n\n{checked} checked against kept_stem: "
            f"{same_sha} byte-identical, {far} with pHash distance > own-source threshold."
        )
        if far:
            warns.append(f"{far} dropped image(s) are NOT near-duplicates of their kept_stem "
                         f"(e.g. {far_ex[:3]})")

    print("\n=== Summary ===")
    for r in ck.results:
        print(f"  [{'PASS' if r.ok else 'FAIL'}] {r.num}. {r.name}")
    if warns:
        print(f"\n{len(warns)} warning(s):")
        for w in warns[:40]:
            print(f"  WARN {w}")
        if len(warns) > 40:
            print(f"  ... {len(warns) - 40} more (see report)")
    for block in soft_md:
        print("\n" + block)

    md.append("## Hard checks\n\n| # | check | result | problems |\n|---|---|---|---|")
    for r in ck.results:
        md.append(f"| {r.num} | {r.name} | {'PASS' if r.ok else 'FAIL'} | {r.n_errors} |")
    for r in ck.results:
        if not r.ok:
            md.append(f"\n### Check {r.num} failures (first {len(r.errors)})\n")
            md.extend(f"- {e}" for e in r.errors)
    md.append("\n## Warnings\n")
    md.extend([f"- WARN {w}" for w in warns] or ["- none"])
    md.append("")
    md.extend(s + "\n" for s in soft_md)
    verdict = "FAIL" if ck.failed else "PASS"
    md.append(f"\n**Overall: {verdict}**\n")
    (proc / "verification_report.md").write_text("\n".join(md))
    print(f"\nOverall: {verdict}  (report: {proc / 'verification_report.md'})")
    return 1 if ck.failed else 0


if __name__ == "__main__":
    sys.exit(main())
