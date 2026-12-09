"""Tests for the pure helpers in scripts/run_pipeline.py."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "run_pipeline", Path(__file__).resolve().parent.parent / "scripts" / "run_pipeline.py")
rp = importlib.util.module_from_spec(_spec)
sys.modules["run_pipeline"] = rp
_spec.loader.exec_module(rp)


def make_zip(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)


def test_safe_extract_ok(tmp_path):
    make_zip(tmp_path / "a.zip", {"RDD_SPLIT/train/images/a.jpg": b"x", "RDD_SPLIT/val/images/": b""})
    n = rp.safe_extract(tmp_path / "a.zip", tmp_path / "out", lambda m: None)
    assert n == 1 and (tmp_path / "out/RDD_SPLIT/train/images/a.jpg").read_bytes() == b"x"


@pytest.mark.parametrize("bad", ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt", "\\evil.txt"])
def test_safe_extract_rejects_traversal(tmp_path, bad):
    make_zip(tmp_path / "a.zip", {"ok.txt": b"1", bad: b"x"})
    with pytest.raises(ValueError):
        rp.safe_extract(tmp_path / "a.zip", tmp_path / "out", lambda m: None)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "out" / "ok.txt").exists()


def test_find_dataset_root(tmp_path):
    for sp in rp.SPLITS:
        (tmp_path / "RDD_SPLIT" / sp / "images").mkdir(parents=True)
    assert rp.find_dataset_root(tmp_path) == tmp_path / "RDD_SPLIT"
    assert rp.find_dataset_root(tmp_path / "RDD_SPLIT") == tmp_path / "RDD_SPLIT"
    assert rp.find_dataset_root(tmp_path / "RDD_SPLIT" / "train") is None


def test_read_progress(tmp_path):
    p = tmp_path / "results.csv"
    assert rp.read_progress(p) is None
    p.write_text("epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.2,0.1\n2,0.4,0.3\n")
    assert rp.read_progress(p) == (2, 0.4, 0.3)
    p.write_text("epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n1,0.2,0.1\n2,0.4")
    assert rp.read_progress(p) == (1, 0.2, 0.1)


def test_planned_epochs_and_eta(tmp_path):
    assert rp.planned_epochs(tmp_path, 100) == 100
    (tmp_path / "args.yaml").write_text("task: detect\nepochs: 37\n")
    assert rp.planned_epochs(tmp_path, 100) == 37
    assert rp.eta_text(None, 10.0, 3, 100) == "ETA ?"
    assert rp.eta_text((0.0, 1), 100.0, 3, 10) == "ETA 0:05:50"


def test_parse_verify():
    out = ("[PASS] 1. a\n[FAIL] 8. cross\n        2 problem(s)\n        - x\n[FAIL] 9. manifest\n"
           "        - s: manifest phash 'ab' != recomputed cd\n[PASS] 10. z\n")
    failed, nine = rp.parse_verify(out)
    assert failed == {"8", "9"} and len(nine) == 1 and "phash" in nine[0]


def test_fmt_dur():
    assert rp.fmt_dur(3725) == "1:02:05"
