"""Tests for build_dataset.py --from-manifest on a tiny synthetic raw dataset."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "build_dataset", Path(__file__).resolve().parent.parent / "scripts" / "build_dataset.py")
bd = importlib.util.module_from_spec(_spec)
sys.modules["build_dataset"] = bd
_spec.loader.exec_module(bd)

LABELS = {
    "Japan_000001": "0 0.5 0.5 0.2 0.2\n3 0.1 0.1 0.1 0.1\n4 0.3 0.3 0.1 0.1\nbroken line\n",
    "Japan_000002": "",
    "Norway_000001": "2 0.5 0.5 0.5 0.5\n1 0.2 0.2 0.1 0.1\n",
    "Norway_000002": "4 0.5 0.5 0.2 0.2\n",
}
PLACEMENT = {
    "Japan_000001": ("train", "val"),
    "Japan_000002": ("val", "test"),
    "Norway_000001": ("test", "train"),
    "Norway_000002": ("train", "train"),
}
DROPPED = {"Japan_000003": ("train", "Japan_000001")}


def make_raw(root: Path) -> None:
    for i, (stem, (raw_split, _)) in enumerate(list(PLACEMENT.items()) + [("Japan_000003", ("train", None))]):
        img_dir = root / raw_split / "images"
        lab_dir = root / raw_split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), (10 * i, 20, 30)).save(img_dir / f"{stem}.jpg")
        (lab_dir / f"{stem}.txt").write_text(LABELS.get(stem, LABELS["Japan_000001"]))


def make_manifest(raw: Path, dest: Path) -> None:
    rows = []
    for stem, (raw_split, split) in PLACEMENT.items():
        sha = hashlib.sha256((raw / raw_split / "images" / f"{stem}.jpg").read_bytes()).hexdigest()
        _, counts, other, _ = bd.parse_label(raw / raw_split / "labels" / f"{stem}.txt")
        rows.append(dict(stem=stem, source=bd.source_of(stem), orig_split=raw_split, split=split, group=0,
                         sha256=sha, phash="0000000000000000",
                         **{f"n_{n}": counts[k] for k, n in enumerate(bd.NAMES)}, n_dropped_other=other))
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "manifest.csv", index=False)
    pd.DataFrame([dict(stem=s, source=bd.source_of(s), orig_split=o, reason="sha256_duplicate", kept_stem=k)
                  for s, (o, k) in DROPPED.items()]).to_csv(dest / "dropped.csv", index=False)
    (dest / "split_summary.md").write_text("summary\n")
    (dest / "verification_report.md").write_text("old report with /another/path\n")


@pytest.fixture
def env(tmp_path):
    raw = tmp_path / "raw"
    make_raw(raw)
    meta = tmp_path / "proc"
    make_manifest(raw, meta)
    return raw, meta, tmp_path


def run(raw, out, manifest, *extra):
    argv = ["build_dataset.py", "--raw", str(raw), "--out", str(out), "--from-manifest", str(manifest),
            "--workers", "1", *extra]
    old = sys.argv
    sys.argv = argv
    try:
        bd.main()
    finally:
        sys.argv = old


def test_build_places_images_and_transforms_labels(env):
    raw, meta, tmp = env
    out = tmp / "out"
    run(raw, out, meta / "manifest.csv")
    for stem, (_, split) in PLACEMENT.items():
        assert (out / split / "images" / f"{stem}.jpg").is_file()
        assert (out / split / "labels" / f"{stem}.txt").is_file()
    assert not (out / "train" / "images" / "Japan_000003.jpg").exists()
    assert (out / "val/labels/Japan_000001.txt").read_text() == "0 0.5 0.5 0.2 0.2\n3 0.3 0.3 0.1 0.1\n"
    assert (out / "val/labels/Japan_000001.txt").read_bytes().count(b"\r") == 0
    assert (out / "test/labels/Japan_000002.txt").read_text() == ""
    cfg = yaml.safe_load((out / "data.yaml").read_text())
    assert cfg["path"] == str(out.resolve()) and cfg["names"] == bd.NAMES
    assert (out / "manifest.csv").read_bytes() == (meta / "manifest.csv").read_bytes()
    assert (out / "dropped.csv").read_bytes() == (meta / "dropped.csv").read_bytes()
    assert not (out / "verification_report.md").exists()


def test_in_place_keeps_tracked_files_byte_identical(env):
    raw, meta, _ = env
    before = {n: (meta / n).read_bytes() for n in bd.TRACKED_FILES}
    run(raw, meta, meta / "manifest.csv")
    assert {n: (meta / n).read_bytes() for n in bd.TRACKED_FILES} == before
    assert (meta / "val/images/Japan_000001.jpg").is_file()
    assert not (meta.parent / "proc_building").exists()


def test_refuses_existing_build_without_overwrite(env):
    raw, meta, _ = env
    run(raw, meta, meta / "manifest.csv")
    with pytest.raises(SystemExit, match="overwrite"):
        run(raw, meta, meta / "manifest.csv")
    run(raw, meta, meta / "manifest.csv", "--overwrite")


def test_sha_mismatch_aborts_and_builds_nothing(env):
    raw, meta, tmp = env
    Image.new("RGB", (16, 16), (99, 99, 99)).save(raw / "train" / "images" / "Norway_000002.jpg")
    with pytest.raises(SystemExit, match="corrupted"):
        run(raw, tmp / "out", meta / "manifest.csv")
    assert not (tmp / "out").exists() and not (tmp / "out_building").exists()


def test_label_count_mismatch_aborts(env):
    raw, meta, tmp = env
    (raw / "train" / "labels" / "Norway_000002.txt").write_text("4 0.5 0.5 0.2 0.2\n4 0.1 0.1 0.1 0.1\n")
    with pytest.raises(SystemExit):
        run(raw, tmp / "out", meta / "manifest.csv")


def test_extra_raw_image_aborts(env, capsys):
    raw, meta, tmp = env
    Image.new("RGB", (16, 16)).save(raw / "train" / "images" / "Japan_000099.jpg")
    with pytest.raises(SystemExit):
        run(raw, tmp / "out", meta / "manifest.csv")
    assert "not in manifest/dropped" in capsys.readouterr().out
