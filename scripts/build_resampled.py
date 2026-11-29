"""Build a train-only resampled view of rdd4_v1 where images containing one class are repeated (symlinks)."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "rdd4_v1"


def class_present(label: Path, cls: int) -> bool:
    for line in label.read_text().splitlines():
        parts = line.split()
        if parts and int(parts[0]) == cls:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=SRC.parent / "rdd4_v1_d40rs")
    ap.add_argument("--cls", type=int, default=3, help="class id whose images are repeated (3 = D40)")
    ap.add_argument("--copies", type=int, default=2, help="total occurrences of each such image per epoch")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src, out = args.src.resolve(), args.out.resolve()
    if out == src or out.parent != src.parent:
        raise SystemExit("--out must be a sibling directory of --src (e.g. data/processed/rdd4_v1_d40rs)")
    if args.copies < 2:
        raise SystemExit("--copies must be >= 2")
    cfg = yaml.safe_load((src / "data.yaml").read_text())
    names = [cfg["names"][i] for i in range(int(cfg["nc"]))]
    if not 0 <= args.cls < len(names):
        raise SystemExit(f"--cls {args.cls} out of range for {names}")
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite")
        if not (out / "resample_summary.md").is_file():
            raise SystemExit(f"{out} has no resample_summary.md (not created by this script); refusing to delete it")
        shutil.rmtree(out)

    img_dir, lab_dir = src / "train" / "images", src / "train" / "labels"
    images = sorted(p for p in img_dir.iterdir() if p.is_file())
    with open(src / "manifest.csv", newline="") as f:
        manifest = {r["stem"]: int(r[f"n_{names[args.cls]}"]) for r in csv.DictReader(f) if r["split"] == "train"}
    if sorted(manifest) != [p.stem for p in images]:
        raise SystemExit("manifest train stems differ from train/images")

    o_img, o_lab = out / "train" / "images", out / "train" / "labels"
    o_img.mkdir(parents=True)
    o_lab.mkdir(parents=True)
    repeated, boxes = [], [0] * len(names)
    for p in images:
        lab = lab_dir / f"{p.stem}.txt"
        if not lab.exists():
            raise SystemExit(f"missing label {lab}")
        hit = class_present(lab, args.cls)
        if hit != (manifest[p.stem] > 0):
            raise SystemExit(f"{p.stem}: label file and manifest disagree on class {args.cls}")
        copies = args.copies if hit else 1
        if hit:
            repeated.append(p.stem)
        for k in range(copies):
            stem = p.stem if k == 0 else f"{p.stem}__r{k}"
            (o_img / f"{stem}{p.suffix}").symlink_to(p.resolve())
            (o_lab / f"{stem}.txt").symlink_to(lab.resolve())
            for line in lab.read_text().splitlines():
                if line.split():
                    boxes[int(line.split()[0])] += 1

    links = sorted(o_img.iterdir())
    expected = len(images) + (args.copies - 1) * len(repeated)
    if len(links) != expected:
        raise SystemExit(f"{len(links)} image links, expected {expected}")
    for q in links:
        lq = o_lab / f"{q.stem}.txt"
        if not (q.resolve().is_file() and lq.resolve().is_file()):
            raise SystemExit(f"broken link for {q.name}")
        if q.resolve().stem != lq.resolve().stem:
            raise SystemExit(f"{q.name}: image and label point to different stems")

    data = {"path": str(out), "train": "train/images", "val": str(src / cfg["val"]),
            "test": str(src / cfg["test"]), "nc": len(names), "names": names}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    base = [0] * len(names)
    for p in images:
        for line in (lab_dir / f"{p.stem}.txt").read_text().splitlines():
            if line.split():
                base[int(line.split()[0])] += 1
    rows = "\n".join(f"| {n} | {b} | {e} | {b / sum(base) * 100:.1f} | {e / sum(boxes) * 100:.1f} |"
                     for n, b, e in zip(names, base, boxes))
    (out / "resample_summary.md").write_text(
        f"# {out.name}\n\n"
        f"- source: `{src}` (train only; val/test point to the source)\n"
        f"- images containing {names[args.cls]} appear {args.copies}x per epoch: {len(repeated)} images\n"
        f"- train entries per epoch: {expected} (source {len(images)})\n"
        f"- all entries are symlinks to the source files; nothing is copied or modified\n\n"
        f"| class | boxes/epoch source | boxes/epoch resampled | share source % | share resampled % |\n"
        f"|---|---|---|---|---|\n{rows}\n")
    print((out / "resample_summary.md").read_text())


if __name__ == "__main__":
    main()
