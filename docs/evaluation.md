# Evaluation method (`scripts/evaluate.py`)

Usage and outputs are in `CLAUDE.md`. This file records the method.

## What is computed
1. Ultralytics `model.val` (conf 0.001, NMS IoU 0.7): mAP50, mAP50-95, per-class AP50 / AP50-95. Its P/R
   are taken at its own F1-optimal confidence on the evaluated split, not our operating point (stored as
   `ultralytics.precision_recall_at_internal_f1_conf`).
2. Own predictions from one `model.predict` call (conf 0.001, NMS IoU 0.7, max_det 300, one class per
   box, same imgsz), saved to `predictions.npz` in original-image pixels. Operating-point metrics for any
   threshold are recomputed from this file without running the model again.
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
  selected on val and match the current run in weights SHA-256, iou_match, imgsz, data, nms_iou and
  max_det. A partial val file is refused. `--limit` is refused on test.
- On test the sweep files are named `conf_sweep_informational.*` and no test-optimal conf is stored.

## Image-level definitions
- Defect-free image (no GT boxes): false alarm if it has >= 1 prediction at the threshold.
- Defective image: flagged if >= 1 prediction; hit if >= 1 TP. Rates are over defective images.

## Ultralytics mAP versus own counts
`model.val` uses rectangular batches and multi-label NMS; `model.predict` does not. Ultralytics mAP and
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
