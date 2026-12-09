# Evaluation method (`scripts/evaluate.py`)

Usage and outputs are in `CLAUDE.md`. This file records the method.

## What is computed
1. Ultralytics `model.val` (conf 0.001, NMS IoU 0.6, see "NMS IoU" below): mAP50, mAP50-95, per-class AP50 / AP50-95. Its P/R
   are taken at its own F1-optimal confidence on the evaluated split, not our operating point (stored as
   `ultralytics.precision_recall_at_internal_f1_conf`).
2. Own predictions from one `model.predict` call (conf 0.001, NMS IoU 0.6, max_det 300, one class per
   box, same imgsz, batch 1, `rect=True`), saved to `predictions.npz` in original-image pixels.
   Operating-point metrics for any threshold are recomputed from this file without running the model again.
   Batch 1 with `rect=True` gives every image its own minimal letterbox (long side to imgsz, padding only
   to a stride multiple), exactly what the prototype gets from a default single-image `predict`. Until
   2026-11-29 predictions used `rect=False` (square 640x640 padding); that changed results noticeably for
   the no-augmentation baseline (see "Letterbox sensitivity" below), so val files without
   `pred_letterbox = rect_per_image` are refused by `--conf-from`.
3. Operating-point metrics (TP/FP/FN, precision, recall, F1) per class and overall (micro), plus a
   per-source breakdown joined via `manifest.csv`.
4. Image-level metrics at the chosen confidence.

## Matching rule
Per image and class, one-to-one and greedy: predictions are visited in descending confidence (stable
for ties); each takes the unmatched same-class ground-truth box with the highest IoU if IoU >=
`--iou-match` (default 0.5) and is a TP, otherwise a FP. Unmatched ground-truth boxes are FN.

Prefix property: the matching at threshold t is a prefix of the matching at the lowest confidence,
because predictions are processed in confidence order. One matching pass at conf 0.001 therefore gives
exact counts for every threshold by filtering `conf >= t` (both sides compared as float32).

## Threshold policy
- val: the confidence on the 0.01..0.95 grid (step 0.01) with the highest overall micro F1; ties go to
  the lowest confidence.
- test: never selected on test. `--conf-from <val metrics.json>` is required (explicit `--conf` is
  allowed but recorded as a LOUD WARNING; both together are refused). The val file must have been
  selected on val and match the current run in weights SHA-256, iou_match, imgsz, data, nms_iou, augment and
  max_det. A partial val file is refused. `--limit` is refused on test.
- On test the sweep files are named `conf_sweep_informational.*` and no test-optimal conf is stored.

## Image-level definitions
- Defect-free image (no GT boxes): false alarm if it has >= 1 prediction at the threshold.
- Defective image: flagged if >= 1 prediction; hit if >= 1 TP. Rates are over defective images.

## Ultralytics mAP versus own counts
`model.val` uses rectangular batches (padding shared per batch of similar aspect ratios) and multi-label
NMS; our `model.predict` call uses per-image minimal padding and one class per box. Ultralytics mAP and
our TP/FP/FN/P/R/F1 therefore differ slightly by construction. Report each from its own source and do
not mix them (in particular not Ultralytics P/R with our counts).

## Sanity checks (abort the run)
GT box counts per class equal the raw label-file counts and the manifest counts (manifest check skipped
with `--limit`), every split image has a prediction entry, model class names equal the dataset's.

## Output files
`<out-root>/<name>/<split>/` (default `reports/eval`): metrics.json, summary.md, per_class.csv,
per_source.csv, conf_sweep.csv/png, predictions.npz, ultralytics_val/. An existing directory is refused
without `--overwrite`.
- `--limit N` (val only, development): first N images sorted by stem, written to `<split>_partial/`,
  marked partial, manifest count check skipped.
- Overwriting a test output appends a line (timestamp, weights SHA-256, conf, source) to
  `<name>/test_history.log`.

## Letterbox sensitivity (measured 2026-11-29, val)
`model.val` with `rect=True` (default) versus `rect=False` (square 640x640 padding):

| model | rect=True mAP50-95 | rect=False mAP50-95 |
|---|---|---|
| B0 (no augmentation) | 0.174 | 0.189 |
| A5 (default augmentation) | 0.259 | 0.244 |

B0 was trained only on square-padded images and loses accuracy when the padding layout changes, mostly on
wide Norway frames (own-prediction recall there 0.177 square vs 0.107 rect at conf 0.24). The measured
augmentation gain therefore depends on the pipeline (8.5 vs 5.5 points). Reported numbers use the
deployment layout (rect) on both sides: Ultralytics mAP from `model.val` defaults, operating-point counts
from per-image rect predictions.

## NMS IoU (chosen on val, 2026-12-09)
`--nms-iou` (default 0.6) is passed to both `model.val` and the own predictions. Until 2026-12-09 the
Ultralytics default 0.7 was used. A val sweep with the A5 and A5_960 weights (no retraining) showed that the
model often places several overlapping or fragmented boxes on one defect; 1,336 of A5's false positives at
the operating point were such duplicates or fragments. Results on val:

| NMS IoU | A5 mAP50-95 | A5 micro-F1 | A5_960 mAP50-95 | A5_960 micro-F1 | false-alarm (A5) |
|---|---|---|---|---|---|
| 0.8 | 0.251 | 0.501 | | | 4.8% |
| 0.7 (old) | 0.259 | 0.527 | 0.263 | 0.541 | 7.0% |
| 0.6 (chosen) | 0.260 | 0.541 | 0.265 | 0.556 | 8.5% |
| 0.5 | 0.257 | 0.546 | 0.262 | 0.563 | 8.5% |
| 0.4 | 0.252 | 0.547 | 0.257 | 0.567 | 8.5% |

0.6 keeps mAP50-95 unchanged or slightly higher and gains about 1.4 points of micro-F1; lower values gain a
little more F1 but cost mAP. The value was fixed on val before any test evaluation and applies to every model
(baseline included). Val reports of B0, A5 and A5_960 were regenerated with 0.6. `--conf-from` refuses a val
file made with a different NMS IoU or TTA setting.

## Test-time augmentation
`--augment` turns on Ultralytics TTA (flips and scales) for both `model.val` and the own predictions. On val
it raised mAP50-95 by about 0.9 points (A5) and 1.6 points (A5_960) at about 3x latency, with little F1 gain.
It is an optional high-accuracy setting, not the default; if used for a final number, choose it on val and
evaluate test with the same flag.

## Options measured on val and not adopted
- Per-class confidence thresholds: held-out gain on random 2-fold splits of val was within noise
  (micro-F1 +0.1 point on A5, zero or negative on other settings).
- Inference size above the training size: mAP drops monotonically (A5 at 960: -4 points).
- Tiled inference on Norway frames: +0.2 points mAP50-95 and higher false alarms; training at 960 gives
  most of the Norway gain at no inference cost.
- Agnostic NMS, other max_det values, multi-label own predictions: no change.
