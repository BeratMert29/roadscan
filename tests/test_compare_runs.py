"""Unit tests for the metric helpers in scripts/compare_runs.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "compare_runs", Path(__file__).resolve().parent.parent / "scripts" / "compare_runs.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["compare_runs"] = cr
_spec.loader.exec_module(cr)


def random_image(rng, n_gt, n_pred):
    xy = rng.uniform(0, 80, (n_gt, 2))
    gt_boxes = np.hstack([xy, xy + rng.uniform(5, 30, (n_gt, 2))])
    gt_cls = rng.integers(0, 4, n_gt)
    src = rng.integers(0, max(n_gt, 1), n_pred)
    jitter = rng.normal(0, 3, (n_pred, 4))
    pred_boxes = (gt_boxes[src] if n_gt else np.zeros((n_pred, 4)) + [0, 0, 10, 10]) + jitter
    pred_boxes[:, 2:] = np.maximum(pred_boxes[:, 2:], pred_boxes[:, :2] + 1)
    pred_cls = np.where(rng.random(n_pred) < 0.8, gt_cls[src] if n_gt else 0, rng.integers(0, 4, n_pred))
    conf = np.round(rng.random(n_pred), 2)
    return gt_cls, gt_boxes, pred_cls, conf, pred_boxes


@pytest.mark.parametrize("seed", range(20))
def test_multi_threshold_matching_equals_single_threshold(seed):
    rng = np.random.default_rng(seed)
    g, gb, pc, conf, pb = random_image(rng, int(rng.integers(0, 8)), int(rng.integers(0, 15)))
    multi = cr.match_all_thresholds(g, gb, pc, conf, pb, cr.IOU_THRS)
    for k, t in enumerate(cr.IOU_THRS):
        np.testing.assert_array_equal(multi[:, k], cr.ev.match_predictions(g, gb, pc, conf, pb, float(t)))


def test_ap_perfect_and_empty():
    tp = np.ones((5, 2))
    np.testing.assert_allclose(cr.ap_101(tp, np.ones(5), 5.0), [1.0, 1.0])
    np.testing.assert_allclose(cr.ap_101(np.zeros((0, 2)), np.zeros(0), 3.0), [0.0, 0.0])
    assert np.isnan(cr.ap_101(tp, np.ones(5), 0.0)).all()


def test_ap_half_recall_and_ranking():
    tp = np.array([[1.0], [0.0]])
    ap_good = cr.ap_101(tp, np.ones(2), 2.0)[0]
    ap_bad = cr.ap_101(tp[::-1], np.ones(2), 2.0)[0]
    assert ap_good == pytest.approx(51 / 101)
    assert ap_bad == pytest.approx(51 / 101 * 0.5)


def test_ap_reference_implementation():
    rng = np.random.default_rng(3)
    tp = (rng.random((200, 1)) < 0.4).astype(float)
    npos = 120.0
    got = cr.ap_101(tp, np.ones(200), npos)[0]
    tpc = np.cumsum(tp[:, 0])
    prec = tpc / np.arange(1, 201)
    rec = tpc / npos
    ref = np.mean([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in cr.RECALL_GRID])
    assert got == pytest.approx(ref)


def test_weights_equal_duplication():
    rng = np.random.default_rng(5)
    tp = (rng.random((50, 3)) < 0.5).astype(float)
    w = rng.integers(0, 3, 50).astype(float)
    dup = np.repeat(tp, w.astype(int), axis=0)
    np.testing.assert_allclose(cr.ap_101(tp, w, 40.0), cr.ap_101(dup, np.ones(len(dup)), 40.0))


def make_run(img, cls, conf, tp, conf_thr=0.5):
    run = cr.Run("x", {"operating_point": {"conf": conf_thr}}, np.array(["a", "b"]), np.asarray(img),
                 np.asarray(cls), np.asarray(conf, dtype=np.float32), np.asarray(tp, dtype=float))
    run.prepare()
    return run


def test_own_metrics_f1_and_image_weights():
    tp = np.zeros((3, 10))
    tp[0] = 1
    tp[2, :5] = 1
    run = make_run([0, 0, 1], [0, 0, 3], [0.9, 0.6, 0.4], tp)
    gt = np.array([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
    m = cr.own_metrics(run, gt, np.ones(2))
    assert m["f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 1))
    assert m["ap50_95"][0] == pytest.approx(1.0)
    assert m["ap50_95"][3] == pytest.approx(0.5)
    assert np.isnan(m["ap50_95"][1])
    only_b = cr.own_metrics(run, gt, np.array([0.0, 1.0]))
    assert np.isnan(only_b["ap50_95"][0]) and only_b["ap50_95"][3] == pytest.approx(0.5)


def row(name, ultra, own, f1=0.5):
    return {"run": name, "map50_95": ultra, "own_map50_95": own, "map50": ultra * 2, "f1": f1,
            **{f"ap50_95_{c}": ultra for c in cr.CLASSES}}


def boot_const(value, spread=0.001, n=200, seed=0):
    rng = np.random.default_rng(seed)
    v = value + rng.normal(0, spread, n)
    return {"map50_95": v, "f1": v, "d40": v}


def test_seed_noise_needs_two_seeds_and_reports_range():
    rows = {"A5_v8n_s0": row("A5_v8n_s0", 0.26, 0.245)}
    assert cr.seed_noise(rows) is None
    rows["A5_v8n_s1"] = row("A5_v8n_s1", 0.262, 0.249)
    rows["A5_v8n_s2"] = row("A5_v8n_s2", 0.257, 0.243)
    n = cr.seed_noise(rows)
    assert n["n"] == 3 and n["split"] == "val"
    assert n["own_map50_95"]["range"] == pytest.approx(0.006)
    assert n["map50_95"]["range"] == pytest.approx(0.005)


def test_compare_verdicts():
    noise = {"n": 3, "own_map50_95": {"range": 0.006}}
    rows = {"ref": row("ref", 0.26, 0.245), "big": row("big", 0.30, 0.285), "small": row("small", 0.264, 0.249),
            "flip": row("flip", 0.25, 0.26)}
    boot = {"ref": boot_const(0.245), "big": boot_const(0.285, seed=1), "small": boot_const(0.249, seed=2),
            "flip": boot_const(0.26, seed=3)}
    groups = {"g": ("ref", ["big", "small", "flip", "missing"])}
    res = {c["candidate"]: c for c in cr.compare(groups, rows, boot, noise)}
    assert res["big"]["verdict"] == "distinguishable"
    assert res["big"]["d_map50_95"] == pytest.approx(0.04)
    assert res["big"]["ci_map50_95"][0] > 0
    assert res["small"]["verdict"] == "not distinguishable"
    assert res["small"]["ci_map50_95"][0] > 0
    assert res["flip"]["verdict"] == "not distinguishable (sources disagree)"
    assert res["missing"]["status"] == "pending"
    two_seeds = {c["candidate"]: c for c in cr.compare(groups, rows, boot, {"n": 2, "own_map50_95": {"range": 0.0}})}
    assert two_seeds["small"]["verdict"] == "CI excludes 0; seed band pending"
    assert cr.compare(groups, rows, boot, None)[0]["verdict"] == "CI excludes 0; seed band pending"


def test_bootstrap_is_paired():
    tp = np.zeros((4, 10))
    tp[[0, 2]] = 1
    a = make_run([0, 0, 1, 1], [0, 0, 0, 0], [0.9, 0.8, 0.9, 0.8], tp)
    b = make_run([0, 0, 1, 1], [0, 0, 0, 0], [0.9, 0.8, 0.9, 0.8], tp)
    gt = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=float)
    out = cr.bootstrap({"a": a, "b": b}, gt, 50, seed=1)
    np.testing.assert_array_equal(out["a"]["map50_95"], out["b"]["map50_95"])
