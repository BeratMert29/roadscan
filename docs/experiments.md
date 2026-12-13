# Experiment plan: augmentation ablation, seed noise, capacity

Fixed on 2026-12-13, before any of the runs below were trained. Comparisons, metrics and decision rules in this
file are not changed after results come in; if something has to change, the change is added as a dated note
with its reason.

## Questions
1. How much does the default augmentation package (A5) improve YOLOv8n over no augmentation (B0), and is the
   gain larger than run-to-run noise?
2. Which augmentation family carries the gain? Two views: removing one family from A5 (contribution inside the
   recipe) and adding one family to B0 (effect on its own). Families that matter alone but not inside A5
   overlap with others.
3. Capacity: does YOLOv8s or YOLO11n beat YOLOv8n under the same recipe and machine?
4. Does the final ranking hold on the test split (evaluated once, after all choices are made)?

## Augmentation families
Values are Ultralytics defaults; every other augmentation stays off (`AUG_OFF` in `scripts/train.py`).

| family | settings |
|---|---|
| mosaic | mosaic 1.0, close_mosaic 10 (mosaic off for the last 10 epochs) |
| geo | translate 0.1, scale 0.5 |
| hsv | hsv_h 0.015, hsv_s 0.7, hsv_v 0.4 |
| flip | fliplr 0.5 |

A5 = all four. Presets: `A5_no_<family>` (A5 with that family off), `B0_plus_<family>` (B0 with only that family on).
`tests/test_run_pipeline.py` checks that each preset differs from its reference in exactly that family's keys.

## Runs
All on the RTX 4070 Super with the fixed settings in CLAUDE.md (imgsz 640, batch 16, 100 epochs, SGD lr0 0.01,
best.pt by val mAP50-95). Order is the order of `--plan ablation` in `scripts/run_pipeline.py`.

| # | run | preset | model | seed | answers |
|---|---|---|---|---|---|
| 1 | A5_v8n_s1 | A5_default | yolov8n | 1 | seed noise |
| 2 | A5_v8n_s2 | A5_default | yolov8n | 2 | seed noise |
| 3-6 | A5_no_{mosaic,geo,hsv,flip}_v8n_s0 | A5_no_* | yolov8n | 0 | Q2, leave one out |
| 7-10 | B0_plus_{mosaic,geo,hsv,flip}_v8n_s0 | B0_plus_* | yolov8n | 0 | Q2, add one |
| 11 | A5_v8s_s0_b16 | A5_default | yolov8s | 0 | Q3 |
| 12 | A5_yolo11n_s0_b16 | A5_default | yolo11n | 0 | Q3 |

Reused, already trained here: B0_v8n_s0, A5_v8n_s0 (reference and seed 0), A5_960_v8n_s0.
Kept as supplementary only (not used for any decision): A5_v8s_s0 and A5_yolo11n_s0, trained on another PC (RTX 5060
8 GB, Windows) with batch 8 instead of 16 (`train.py` was edited there; Ultralytics keeps the effective batch at 64
through gradient accumulation, so only BatchNorm statistics and hardware differ). Their val results reproduced
exactly when re-evaluated here. Runs 11 and 12 repeat them under the standard settings.

Estimated GPU time: 10 x ~2.7 h (YOLOv8n, measured) + ~4 h (YOLOv8s, estimated from the other PC) + ~3 h
(YOLO11n, estimated), about 35 h, i.e. four nights.

## Metrics
- Primary: val mAP50-95 from Ultralytics `model.val` (as in all earlier results).
- Secondary: mAP50; per-class AP50-95 with D40 reported separately; micro-F1, D40 F1 and image false-alarm rate at
  each run's val-selected confidence (evaluate.py); per-source F1 (Norway in particular); learning curves.
- Speed only for runs 11 and 12 (same architecture as YOLOv8n for the rest).

## Statistical method (`scripts/compare_runs.py`)
- **Seed noise:** the three A5 YOLOv8n seeds give a mean, standard deviation and range (max - min) per metric.
  Only A5 is repeated; the same noise level is assumed for the other configurations (stated as a limitation).
  Seeds are evaluated on val only; `--split test` applies the val seed range to the test deltas.
- **Paired bootstrap over images:** val images are resampled with replacement (1000 resamples, RNG seed 0); both
  runs of a comparison are scored on the same resample, and the 2.5/97.5 percentiles of the difference give a 95% CI.
  This measures how much the difference depends on which images are in val, not training randomness.
- Bootstrap mAP is recomputed from evaluate.py's saved predictions ("own mAP": COCO 101-point AP at IoU 0.50:0.95,
  greedy confidence-ordered matching, per-image letterbox, one class per box) because `model.val` cannot be rerun
  on resamples. F1 uses each run's val confidence, kept fixed across resamples.
- Own mAP and Ultralytics mAP differ by construction (letterbox layout, multi-label NMS, matching). Measured on
  2026-12-13: own minus Ultralytics = -1.5 (A5), +0.8 (B0), -2.0 (A5_960), -2.1 / -1.9 (other-PC v8s / 11n) points.
  The offset depends on how sensitive a model is to the padding layout (docs/evaluation.md "Letterbox
  sensitivity"), so the B0 -> A5 gain is +8.6 points by Ultralytics and +6.2 by own mAP. Both are reported.

## Decision rule
A difference between a candidate and its reference is called **distinguishable** only if all three hold:
1. the 95% bootstrap CI of the own-mAP50-95 difference excludes 0;
2. the own-mAP50-95 difference is larger in absolute value than the range of the three A5 seeds (own mAP);
3. the Ultralytics mAP50-95 difference has the same sign.

Otherwise it is reported as **not distinguishable** ("no measurable effect at this noise level"), which is a valid
result. Comparisons (reference -> candidate): B0 -> A5; A5_v8n_s0 -> each A5_no_*; B0 -> each B0_plus_*;
A5_v8n_s0 -> A5_v8s_s0_b16, A5_yolo11n_s0_b16, A5_960_v8n_s0; B0 -> selected model (`--selected`, once chosen).

Final-model rule (unchanged from CLAUDE.md, fixed 2026-11-29): rank candidates by val mAP50-95 (Ultralytics);
differences below 1 point are ties and ties go to the cheaper model (640, smaller). Candidates: A5_v8n_s0,
A5_960_v8n_s0, A5_v8s_s0_b16, A5_yolo11n_s0_b16. Ablation runs are not candidates.

## Test split
After all runs above are evaluated on val and the final model is chosen, test is evaluated exactly once for three
models: B0_v8n_s0 (baseline), A5_v8n_s0 (augmentation effect on the main model) and the selected model, each with
`--conf-from` its val metrics. Then `compare_runs.py --split test` reports the test deltas with bootstrap CIs. No
choice is made from test results; the success criterion (selected model >= +2 points mAP50-95 over B0) is read
from test.

```
for r in B0_v8n_s0 A5_v8n_s0 <selected>; do
  uv run python scripts/evaluate.py --weights runs/$r/weights/best.pt --split test --name $r \
    --conf-from reports/eval/$r/val/metrics.json
done
uv run python scripts/compare_runs.py --split test --selected <selected>
```

## Running the plan at night
```
setsid nohup uv run python scripts/run_pipeline.py --plan ablation --stop-at 08:00 \
  > runs/logs/ablation_console.log 2>&1 < /dev/null &
uv run python scripts/run_pipeline.py --plan ablation --dry-run     # what is done / next
tail -f runs/logs/pipeline_ablation.log                              # progress, GPU temperature every minute
uv run python scripts/compare_runs.py                                # tables and figures from whatever is finished
```
- The same command continues the next night: finished runs and evaluations are skipped; a run paused at the stop
  time resumes from its last finished epoch (`train.py --resume`). Every session (start, end, resumed or not) is
  recorded in `roadscan_run.json`, written before training starts.
- A resumed run is not bit-identical to an uninterrupted one: Ultralytics re-seeds at the resume epoch, so data
  order and augmentation draws differ afterwards. Where a run paused is set by the clock, not by the plan. This adds
  a little run-to-run noise of the same kind the seed runs measure; pause points are listed in `roadscan_run.json`.
- `--stop-at HH:MM` pauses after the current epoch once that local time is reached (next occurrence); exit code 4.
- The GPU guard stops training after 3 consecutive minutes above `--temp-limit` (default 85 C); exit code 3;
  rerun to continue.
- Under WSL the pipeline starts a hidden PowerShell helper that keeps Windows from sleeping on idle while it runs
  (`SetThreadExecutionState`); it does not stop a manual sleep or lid close. If the pipeline is killed with
  SIGKILL the helper stays alive until Windows restarts or it is ended in Task Manager.
- Windows/WSL updates can restart the VM at night (happened on 2026-11-29); pause Microsoft Store auto-updates
  during the study. A restart only costs the current epoch.

## Outputs
`reports/compare/study/<split>/`: `summary.md` (tables, seed noise, comparisons, verdicts, F1 per source), `runs.csv`,
`comparisons.csv`, `seed_noise.json`, `config.json`, and figures `overview.png` (val mAP50-95 per run, seed range on
A5), `ablation_delta.png` (deltas with bootstrap CI and the seed range band), `learning_curves.png` (four panels:
augmentation, leave-one-out, add-one, capacity) and `per_class_delta.png` (per-class AP50-95 deltas).
