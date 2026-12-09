"""Build the leakage-free 4-class RoadScan dataset from the raw RDD2022 Kaggle export."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

RAW_SPLITS = ("train", "val", "test")
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
NAMES = ["D00", "D10", "D20", "D40"]
CLASS_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
DROPPED_RAW_CLASS = 3
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRACKED_FILES = ("manifest.csv", "dropped.csv", "split_summary.md", "verification_report.md")
MANIFEST_COLS = ["stem", "source", "orig_split", "split", "group", "sha256", "phash",
                 *[f"n_{n}" for n in NAMES], "n_dropped_other"]
SOURCE_THRESHOLDS = {
    "China_Drone": 12, "China_MotorBike": 12, "United_States": 12,
    "India": 10, "Japan": 10,
    "Norway": 8, "Czech": 8,
}


@dataclass
class Sample:
    stem: str
    path: Path
    orig_split: str
    source: str
    lines: list[str] = field(default_factory=list)
    n_cls: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    n_other: int = 0
    n_malformed: int = 0
    sha256: str = ""
    phash: int = 0


def source_of(stem: str) -> str:
    return re.sub(r"_\d+$", "", stem)


def parse_label(path: Path) -> tuple[list[str], list[int], int, int]:
    lines, counts, other, bad = [], [0, 0, 0, 0], 0, 0
    if not path.exists():
        return lines, counts, other, bad
    for raw in path.read_text().splitlines():
        parts = raw.split()
        if not parts:
            continue
        try:
            if len(parts) != 5:
                raise ValueError
            c = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError:
            bad += 1
            continue
        if c == DROPPED_RAW_CLASS:
            other += 1
            continue
        if c not in CLASS_MAP:
            bad += 1
            continue
        new = CLASS_MAP[c]
        counts[new] += 1
        lines.append(" ".join([str(new), *parts[1:]]))
    return lines, counts, other, bad


def hash_image(path: str) -> tuple[str, int]:
    data = Path(path).read_bytes()
    with Image.open(path) as im:
        ph = int(str(imagehash.phash(im)), 16)
    return hashlib.sha256(data).hexdigest(), ph


def scan(raw: Path, workers: int | None) -> list[Sample]:
    samples = []
    for split in RAW_SPLITS:
        for img in sorted((raw / split / "images").iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            s = Sample(img.stem, img, split, source_of(img.stem))
            s.lines, s.n_cls, s.n_other, s.n_malformed = parse_label(raw / split / "labels" / f"{img.stem}.txt")
            samples.append(s)
    stems = [s.stem for s in samples]
    if len(set(stems)) != len(stems):
        raise SystemExit("Duplicate image stems across raw splits; cannot key by stem.")
    with ProcessPoolExecutor(workers) as ex:
        for s, (sha, ph) in zip(samples, ex.map(hash_image, [str(s.path) for s in samples], chunksize=128)):
            s.sha256, s.phash = sha, ph
    return samples


def near_pairs(samples: list[Sample], thresholds: dict[str, int], default: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hashes = np.array([s.phash for s in samples], dtype=np.uint64)
    sources = np.array([s.source for s in samples])
    I, J, D = [], [], []
    for src in np.unique(sources):
        idx = np.nonzero(sources == src)[0]
        h = hashes[idx]
        max_dist = thresholds.get(str(src), default)
        for a0 in range(0, len(idx), 1024):
            d = np.bitwise_count(h[a0:a0 + 1024, None] ^ h[None, :])
            a, b = np.nonzero(d <= max_dist)
            keep = a + a0 < b
            I.append(idx[a[keep] + a0]); J.append(idx[b[keep]]); D.append(d[a[keep], b[keep]])
    return np.concatenate(I), np.concatenate(J), np.concatenate(D)


def components(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    g = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def sha_pairs(samples: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    first: dict[str, int] = {}
    I, J = [], []
    for k, s in enumerate(samples):
        if s.sha256 in first:
            I.append(first[s.sha256]); J.append(k)
        else:
            first[s.sha256] = k
    return np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)


def dedupe(samples: list[Sample], pi, pj, pd_) -> tuple[list[Sample], list[dict]]:
    si, sj = sha_pairs(samples)
    zero = pd_ == 0
    comp = components(len(samples), np.concatenate([pi[zero], si]), np.concatenate([pj[zero], sj]))
    kept, dropped = [], []
    by_comp: dict[int, list[int]] = {}
    for k, c in enumerate(comp):
        by_comp.setdefault(c, []).append(k)
    for members in by_comp.values():
        members.sort(key=lambda k: (-sum(samples[k].n_cls), samples[k].stem))
        keep = samples[members[0]]
        kept.append(keep)
        for k in members[1:]:
            s = samples[k]
            reason = "sha256_duplicate" if s.sha256 == keep.sha256 else "phash0_duplicate"
            dropped.append(dict(stem=s.stem, source=s.source, orig_split=s.orig_split,
                                reason=reason, kept_stem=keep.stem))
    kept.sort(key=lambda s: s.stem)
    return kept, dropped


def assign_groups(samples: list[Sample], groups: np.ndarray, seed: int) -> dict[int, str]:
    sources = sorted({s.source for s in samples})
    feat_names = ["images"] + [f"src:{x}" for x in sources] + [f"box:{n}" for n in NAMES] + ["empty", "img:D40"]
    weights = np.array([4.0] + [1.0] * len(sources) + [1.0] * len(NAMES) + [1.0, 2.0])
    F: dict[int, np.ndarray] = {}
    for s, g in zip(samples, groups):
        v = np.zeros(len(feat_names))
        v[0] = 1
        v[1 + sources.index(s.source)] = 1
        v[1 + len(sources):1 + len(sources) + 4] = s.n_cls
        v[-2] = sum(s.n_cls) == 0
        v[-1] = s.n_cls[3] > 0
        F[g] = F.get(g, 0) + v
    total = sum(F.values())
    scale = np.maximum(total, 1.0)
    target = {sp: total * RATIOS[sp] for sp in SPLITS}
    cur = {sp: np.zeros_like(total) for sp in SPLITS}

    order = list(F)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -F[g][0])
    assignment = {}
    for g in order:
        v = F[g]
        best, best_cost = None, math.inf
        for sp in SPLITS:
            before = ((cur[sp] - target[sp]) / scale) ** 2
            after = ((cur[sp] + v - target[sp]) / scale) ** 2
            cost = float(np.sum(weights * (after - before)))
            if cost < best_cost:
                best, best_cost = sp, cost
        assert best is not None
        assignment[g] = best
        cur[best] += v
    return assignment


def place(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_lf(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def index_raw(raw: Path) -> dict[str, tuple[Path, str]]:
    found: dict[str, tuple[Path, str]] = {}
    for split in RAW_SPLITS:
        folder = raw / split / "images"
        if not folder.is_dir():
            raise SystemExit(f"Raw folder missing: {folder}")
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            if img.stem in found:
                raise SystemExit(f"Duplicate image stem in raw data: {img.stem}")
            found[img.stem] = (img, split)
    return found


def check_manifest_against_raw(manifest: pd.DataFrame, dropped: pd.DataFrame, raw_index: dict[str, tuple[Path, str]],
                               workers: int | None) -> tuple[list[str], dict[str, list[str]]]:
    errors: list[str] = []
    labels: dict[str, list[str]] = {}
    stems = manifest["stem"].tolist()
    if len(set(stems)) != len(stems):
        errors.append("manifest has duplicate stems")
    dropped_stems = set(dropped["stem"])
    if dropped_stems & set(stems):
        errors.append(f"{len(dropped_stems & set(stems))} stems are both kept and dropped")
    missing = (set(stems) | dropped_stems) - set(raw_index)
    extra = set(raw_index) - set(stems) - dropped_stems
    if missing:
        errors.append(f"{len(missing)} manifest/dropped images not in raw data, e.g. {sorted(missing)[:3]}")
    if extra:
        errors.append(f"{len(extra)} raw images not in manifest/dropped, e.g. {sorted(extra)[:3]}")
    if errors:
        return errors, labels
    rows = manifest.to_dict("records")
    for r in rows:
        if raw_index[r["stem"]][1] != r["orig_split"]:
            errors.append(f"{r['stem']}: raw split {raw_index[r['stem']][1]} != manifest orig_split {r['orig_split']}")
        if r["split"] not in SPLITS:
            errors.append(f"{r['stem']}: unknown split {r['split']!r}")
        lines, counts, other, _ = parse_label(raw_index[r["stem"]][0].parents[1] / "labels" / f"{r['stem']}.txt")
        labels[r["stem"]] = lines
        want = [int(r[f"n_{n}"]) for n in NAMES]
        if counts != want or other != int(r["n_dropped_other"]):
            errors.append(f"{r['stem']}: label counts {counts}+{other} != manifest {want}+{r['n_dropped_other']}")
    paths = [str(raw_index[r["stem"]][0]) for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        for r, sha in zip(rows, ex.map(sha256_file, paths, chunksize=128)):
            if sha != r["sha256"].lower():
                errors.append(f"{r['stem']}: SHA-256 differs from manifest")
    return errors, labels


def build_from_manifest(args: argparse.Namespace) -> None:
    mpath = args.from_manifest.resolve()
    dpath = args.dropped.resolve() if args.dropped else mpath.with_name("dropped.csv")
    out = args.out.resolve()
    if not mpath.is_file() or not dpath.is_file():
        raise SystemExit(f"Need both {mpath} and {dpath}.")
    tracked = {n: (mpath.parent / n).read_bytes() for n in TRACKED_FILES if (mpath.parent / n).is_file()}
    if out != mpath.parent:
        tracked.pop("verification_report.md", None)
    tracked["manifest.csv"] = mpath.read_bytes()
    tracked["dropped.csv"] = dpath.read_bytes()
    manifest = pd.read_csv(mpath, dtype=str, keep_default_na=False)
    dropped = pd.read_csv(dpath, dtype=str, keep_default_na=False)
    missing_cols = [c for c in MANIFEST_COLS if c not in manifest.columns]
    if missing_cols:
        raise SystemExit(f"{mpath} lacks columns {missing_cols}")
    if out.exists() and not args.overwrite and any((out / sp).exists() for sp in SPLITS):
        raise SystemExit(f"{out} already holds image folders; pass --overwrite to rebuild.")

    print(f"Reading raw data {args.raw} ...")
    raw_index = index_raw(args.raw)
    print(f"  raw images: {len(raw_index)} | manifest: {len(manifest)} | dropped: {len(dropped)}")
    print("Checking SHA-256, per-class counts and accounting against the manifest ...")
    errors, labels = check_manifest_against_raw(manifest, dropped, raw_index, args.workers)
    if errors:
        print(f"\nERROR: raw data does not match the manifest ({len(errors)} problem(s)). First 10:")
        for e in errors[:10]:
            print(f"  - {e}")
        raise SystemExit("Wrong or corrupted dataset download; nothing was built.")

    tmp = out.with_name(out.name + "_building")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sp in SPLITS:
        (tmp / sp / "images").mkdir(parents=True)
        (tmp / sp / "labels").mkdir(parents=True)
    for r in manifest.to_dict("records"):
        src = raw_index[r["stem"]][0]
        place(src, tmp / r["split"] / "images" / f"{r['stem']}{src.suffix.lower()}")
        lines = labels[r["stem"]]
        write_lf(tmp / r["split"] / "labels" / f"{r['stem']}.txt", "\n".join(lines) + ("\n" if lines else ""))
    for name, data in tracked.items():
        (tmp / name).write_bytes(data)
    cfg = dict(path=str(out), train="train/images", val="val/images", test="test/images",
               nc=len(NAMES), names=NAMES)
    write_lf(tmp / "data.yaml", yaml.safe_dump(cfg, sort_keys=False))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    counts = manifest.groupby("split").size().reindex(SPLITS)
    print(f"Wrote {out} from manifest: " + ", ".join(f"{sp} {int(counts[sp])}" for sp in SPLITS))


def summary_tables(df: pd.DataFrame) -> str:
    out = []
    t = df.groupby("split").agg(images=("stem", "size"), empty=("n_boxes", lambda x: int((x == 0).sum())),
                                **{n: (f"n_{n}", "sum") for n in NAMES}).reindex(SPLITS)
    t.insert(1, "share_%", (100 * t.images / t.images.sum()).round(1))
    t["empty_%"] = (100 * t["empty"] / t["images"]).round(1)
    out += ["## Split overview", "", t.to_markdown(), ""]
    cls = t[NAMES]
    out += ["## Class box share per split (%)", "", (100 * cls / cls.sum()).round(1).T.to_markdown(), ""]
    src = pd.crosstab(df.source, df.split).reindex(columns=SPLITS)
    out += ["## Source image share per split (%)", "",
            (100 * src.div(src.sum(axis=1), axis=0)).round(1).assign(images=src.sum(axis=1)).to_markdown(), ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/RDD_SPLIT"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/rdd4_v1"))
    ap.add_argument("--phash-threshold", type=int, default=8, help="fallback for sources not in SOURCE_THRESHOLDS")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--from-manifest", type=Path, default=None,
                    help="rebuild exactly the split recorded in this manifest.csv (no pHash grouping)")
    ap.add_argument("--dropped", type=Path, default=None, help="dropped.csv for --from-manifest (default: next to the manifest)")
    args = ap.parse_args()

    if args.from_manifest:
        build_from_manifest(args)
        return
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"{args.out} exists; pass --overwrite to rebuild.")

    print("Scanning and hashing raw images ...")
    samples = scan(args.raw, args.workers)
    print(f"  raw images: {len(samples)} | malformed label lines dropped: {sum(s.n_malformed for s in samples)}"
          f" | class-3 boxes dropped: {sum(s.n_other for s in samples)}")

    pi, pj, pd_ = near_pairs(samples, {}, 0)
    kept, dropped = dedupe(samples, pi, pj, pd_)
    print(f"  identical copies dropped: {len(dropped)} -> kept {len(kept)}")

    pi, pj, pd_ = near_pairs(kept, SOURCE_THRESHOLDS, args.phash_threshold)
    si, sj = sha_pairs(kept)
    groups = components(len(kept), np.concatenate([pi, si]), np.concatenate([pj, sj]))
    sizes = np.bincount(groups)
    print(f"  groups: {len(sizes)} | multi-image groups: {int((sizes > 1).sum())}"
          f" covering {int(sizes[sizes > 1].sum())} images | largest: {sorted(sizes)[-3:]}")

    assignment = assign_groups(kept, groups, args.seed)

    tmp = args.out.with_name(args.out.name + "_building")
    if tmp.exists():
        shutil.rmtree(tmp)
    for sp in SPLITS:
        (tmp / sp / "images").mkdir(parents=True)
        (tmp / sp / "labels").mkdir(parents=True)
    rows = []
    for s, g in zip(kept, groups):
        sp = assignment[g]
        place(s.path, tmp / sp / "images" / f"{s.stem}{s.path.suffix.lower()}")
        (tmp / sp / "labels" / f"{s.stem}.txt").write_text("\n".join(s.lines) + ("\n" if s.lines else ""))
        rows.append(dict(stem=s.stem, source=s.source, orig_split=s.orig_split, split=sp, group=int(g),
                         sha256=s.sha256, phash=f"{s.phash:016x}",
                         **{f"n_{n}": s.n_cls[k] for k, n in enumerate(NAMES)}, n_dropped_other=s.n_other))
    df = pd.DataFrame(rows)
    df.to_csv(tmp / "manifest.csv", index=False)
    pd.DataFrame(dropped, columns=["stem", "source", "orig_split", "reason", "kept_stem"]).to_csv(
        tmp / "dropped.csv", index=False)

    cfg = dict(path=str(args.out.resolve()), train="train/images", val="val/images", test="test/images",
               nc=len(NAMES), names=NAMES)
    (tmp / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    df["n_boxes"] = df[[f"n_{n}" for n in NAMES]].sum(axis=1)
    md = [f"# rdd4_v1 split summary", "",
          f"- raw images: {len(samples)}; identical copies dropped: {len(dropped)}; kept: {len(kept)}",
          f"- grouping: same-source pHash distance <= per-source threshold {SOURCE_THRESHOLDS}"
          f" (fallback {args.phash_threshold}) or identical SHA-256;"
          f" {len(sizes)} groups, largest {int(sizes.max())}",
          f"- class-3 boxes removed: {sum(s.n_other for s in samples)};"
          f" malformed label lines removed: {sum(s.n_malformed for s in samples)}",
          f"- seed: {args.seed}", "", summary_tables(df)]
    (tmp / "split_summary.md").write_text("\n".join(md))

    if args.out.exists():
        shutil.rmtree(args.out)
    tmp.rename(args.out)
    print("\n".join(md[6:]))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
