"""Unit tests for the pure metric functions in scripts/evaluate.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "evaluate", Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

B = np.array([[0, 0, 10, 10]], dtype=float)


def match(gt_cls, gt_boxes, p_cls, p_conf, p_boxes, thr=0.5):
    return ev.match_predictions(np.array(gt_cls, dtype=int), np.array(gt_boxes, dtype=float).reshape(-1, 4),
                                np.array(p_cls, dtype=int), np.array(p_conf, dtype=float),
                                np.array(p_boxes, dtype=float).reshape(-1, 4), thr)


def test_perfect_match():
    assert match([0], B, [0], [0.9], B).tolist() == [True]


def test_duplicate_predictions_one_tp_one_fp():
    tp = match([0], B, [0, 0], [0.9, 0.8], np.vstack([B, B]))
    assert tp.tolist() == [True, False]


def test_class_mismatch_is_fp_and_fn():
    tp = match([0], B, [1], [0.9], B)
    assert tp.tolist() == [False]
    res = ev.counts_at_threshold(np.array([1]), np.array([0.9], dtype=np.float32), tp, np.array([1, 0]), 0.5)
    assert (res["overall"]["tp"], res["overall"]["fp"], res["overall"]["fn"]) == (0, 1, 1)


def test_iou_just_below_and_above_threshold():
    assert match([0], B, [0], [0.9], [[0, 0, 4.99, 10]]).tolist() == [False]
    assert match([0], B, [0], [0.9], [[0, 0, 5.0, 10]]).tolist() == [True]
    assert match([0], B, [0], [0.9], [[0, 0, 5.01, 10]]).tolist() == [True]


def test_confidence_order_decides_match():
    tp = match([0], B, [0, 0], [0.3, 0.9], [[0, 0, 10, 10], [0, 0, 6, 10]])
    assert tp.tolist() == [False, True]


def test_greedy_takes_best_free_gt():
    gt = [[0, 0, 10, 10], [0, 0, 6, 10]]
    tp = match([0, 0], gt, [0, 0], [0.9, 0.8], [[0, 0, 10, 10], [0, 0, 10, 10]])
    assert tp.tolist() == [True, True]


def test_empty_gt_and_empty_preds():
    assert match([], np.zeros((0, 4)), [0], [0.9], B).tolist() == [False]
    assert match([0], B, [], [], np.zeros((0, 4))).tolist() == []
    res = ev.counts_at_threshold(np.array([], dtype=int), np.array([], dtype=np.float32),
                                 np.array([], dtype=bool), np.array([2, 0]), 0.5)
    assert (res["overall"]["tp"], res["overall"]["fp"], res["overall"]["fn"]) == (0, 0, 2)
    assert res["overall"]["f1"] == 0.0


def test_yolo_to_pixels():
    cls, boxes = ev.yolo_to_xyxy(np.array([[3, 0.5, 0.5, 0.2, 0.4], [1, 0.1, 0.9, 0.2, 0.2]]), 200, 100)
    assert cls.tolist() == [3, 1]
    np.testing.assert_allclose(boxes[0], [80, 30, 120, 70])
    np.testing.assert_allclose(boxes[1], [0, 80, 40, 100])
    assert ev.yolo_to_xyxy(np.zeros((0, 5)), 10, 10)[1].shape == (0, 4)


def test_threshold_filter_is_prefix_of_low_conf_matching():
    conf = np.array([0.9, 0.3], dtype=np.float32)
    tp = np.array([False, True])
    res = ev.counts_at_threshold(np.array([0, 0]), conf, tp, np.array([1]), 0.5)
    assert (res["overall"]["tp"], res["overall"]["fp"], res["overall"]["fn"]) == (0, 1, 1)
    res = ev.counts_at_threshold(np.array([0, 0]), conf, tp, np.array([1]), 0.2)
    assert (res["overall"]["tp"], res["overall"]["fp"], res["overall"]["fn"]) == (1, 1, 0)


def test_image_level_counts():
    gt = np.array([0, 0, 2, 1, 1])
    img = np.array([0, 2, 3, 1])
    conf = np.array([0.9, 0.8, 0.7, 0.1], dtype=np.float32)
    tp = np.array([False, True, False, False])
    r = ev.image_level_metrics(img, conf, tp, gt, 0.5)
    assert (r["n_empty_images"], r["n_empty_with_prediction"], r["false_alarm_rate"]) == (2, 1, 0.5)
    assert (r["n_defective_images"], r["n_defective_flagged"], r["n_defective_with_tp"]) == (3, 2, 1)
    assert r["defective_tp_rate"] == pytest.approx(1 / 3)
    sub = ev.image_level_metrics(img, conf, tp, gt, 0.5, np.array([1, 1, 0, 0, 0], dtype=bool))
    assert (sub["n_empty_images"], sub["n_empty_with_prediction"], sub["n_defective_images"]) == (2, 1, 0)


def test_sweep_picks_max_f1_conf():
    img = np.array([0, 0, 1, 1])
    cls = np.zeros(4, dtype=int)
    conf = np.array([0.9, 0.5, 0.3, 0.3], dtype=np.float32)
    tp = np.array([True, True, False, False])
    rows = ev.threshold_sweep(img, cls, conf, tp, np.array([2]), np.array([1, 1]))
    assert ev.select_best_conf(rows) == pytest.approx(0.31)
    assert max(r["f1"] for r in rows) == pytest.approx(1.0)


def test_policy_test_requires_val_conf(tmp_path):
    with pytest.raises(ev.EvaluationError):
        ev.resolve_threshold_policy("test", None, None, "abc")
    good = tmp_path / "m.json"
    good.write_text(json.dumps({"config": {"split": "val", "weights_sha256": "abc"},
                                "operating_point": {"conf": 0.27, "conf_source": ev.VAL_SELECTED}}))
    assert ev.resolve_threshold_policy("test", None, good, "abc")[0] == 0.27
    with pytest.raises(ev.EvaluationError):
        ev.resolve_threshold_policy("test", None, good, "other-weights")
    bad = tmp_path / "t.json"
    bad.write_text(json.dumps({"config": {"split": "test", "weights_sha256": "abc"},
                               "operating_point": {"conf": 0.2, "conf_source": "manual"}}))
    with pytest.raises(ev.EvaluationError):
        ev.resolve_threshold_policy("test", None, bad, "abc")
    conf, src, warns = ev.resolve_threshold_policy("test", 0.3, None, "abc")
    assert conf == 0.3 and src == "manual" and "LOUD" in warns[0]
    assert ev.resolve_threshold_policy("val", None, None, "abc")[0] is None


def test_prefix_property_randomized():
    rng = np.random.default_rng(0)
    levels = np.array([0.001, 0.05, 0.1, 0.25, 0.5, 0.5, 0.9], dtype=np.float32)
    for _ in range(300):
        ng, npred = rng.integers(0, 6), rng.integers(0, 15)

        def boxes(n):
            xy = rng.uniform(0, 30, (n, 2))
            return np.hstack([xy, xy + rng.uniform(5, 25, (n, 2))])

        gt_c, gt_b = rng.integers(0, 3, ng), boxes(ng)
        p_c, p_b = rng.integers(0, 3, npred), boxes(npred)
        p_conf = rng.choice(levels, npred)
        full = ev.match_predictions(gt_c, gt_b, p_c, p_conf, p_b, 0.5)
        for t in (0.01, 0.1, 0.25, 0.5, 0.9):
            keep = p_conf >= np.float32(t)
            sub = ev.match_predictions(gt_c, gt_b, p_c[keep], p_conf[keep], p_b[keep], 0.5)
            assert sub.tolist() == full[keep].tolist()


def _val_file(tmp_path, **cfg_over):
    cfg = {"split": "val", "weights_sha256": "abc", "partial": False, "iou_match": 0.5, "imgsz": 640,
           "data": "d.yaml", "nms_iou": 0.6, "augment": False, "max_det": 300,
           "pred_letterbox": ev.PRED_LETTERBOX} | cfg_over
    f = tmp_path / "v.json"
    f.write_text(json.dumps({"config": cfg, "operating_point": {"conf": 0.2, "conf_source": ev.VAL_SELECTED}}))
    return f


RUN_CFG = {"iou_match": 0.5, "imgsz": 640, "data": "d.yaml", "nms_iou": 0.6, "augment": False, "max_det": 300,
           "pred_letterbox": ev.PRED_LETTERBOX}


def test_policy_partial_val_refused(tmp_path):
    with pytest.raises(ev.EvaluationError, match="PARTIAL"):
        ev.resolve_threshold_policy("test", None, _val_file(tmp_path, partial=True), "abc", RUN_CFG)


@pytest.mark.parametrize("key,bad", [("iou_match", 0.6), ("imgsz", 800), ("nms_iou", 0.5), ("nms_iou", 0.7),
                                     ("augment", True), ("augment", None),
                                     ("max_det", 100), ("data", "other.yaml"),
                                     ("pred_letterbox", None), ("pred_letterbox", "square")])
def test_policy_setting_mismatch_refused(tmp_path, key, bad):
    f = _val_file(tmp_path, **{key: bad})
    with pytest.raises(ev.EvaluationError, match=key):
        ev.resolve_threshold_policy("test", None, f, "abc", RUN_CFG)
    assert ev.resolve_threshold_policy("test", None, _val_file(tmp_path), "abc", RUN_CFG)[0] == 0.2


def test_policy_conf_and_conf_from_together_refused(tmp_path):
    with pytest.raises(ev.EvaluationError):
        ev.resolve_threshold_policy("test", 0.3, _val_file(tmp_path), "abc", RUN_CFG)


def test_limit_with_test_refused(tmp_path):
    args = ev.parse_args(["--weights", __file__, "--split", "test", "--name", "x", "--limit", "5",
                          "--conf", "0.3", "--out-root", str(tmp_path)])
    assert ev.main(["--weights", __file__, "--split", "test", "--name", "x", "--limit", "5",
                    "--conf", "0.3", "--out-root", str(tmp_path)]) == 1
    assert args.limit == 5


@pytest.mark.parametrize("name", ["../x", "a/b", "..", "a..b", "", ".hidden", "/abs"])
def test_bad_names_rejected(name):
    with pytest.raises(ev.EvaluationError):
        ev.validate_name(name)
    assert ev.validate_name("B0_v8n_s0") == "B0_v8n_s0"


def test_read_label_file_validation(tmp_path):
    ok = tmp_path / "a.txt"
    ok.write_text("1 0.5 0.5 0.1 0.2\n\n3 0.1 0.1 0.1 0.1\n")
    assert ev.read_label_file(ok, 4).shape == (2, 5)
    empty = tmp_path / "e.txt"
    empty.write_text("")
    assert ev.read_label_file(empty, 4).shape == (0, 5)
    for i, text in enumerate(["0 0.5 0.5 0.1\n", "4 0.5 0.5 0.1 0.1\n", "1.5 0.5 0.5 0.1 0.1\n", "a b c d e\n"]):
        bad = tmp_path / f"b{i}.txt"
        bad.write_text(text)
        with pytest.raises((ev.EvaluationError, ValueError)):
            ev.read_label_file(bad, 4)
    with pytest.raises(ev.EvaluationError):
        ev.read_label_file(tmp_path / "missing.txt", 4)
