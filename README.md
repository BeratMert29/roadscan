# RoadScan

Road-surface defect detection on RDD2022 with YOLO. Term project for VBM689 Applications of Deep Learning.

A two-page summary of the work so far, in Turkish, for the team: [PROJE_OZETI.md](PROJE_OZETI.md).

A detector outputs a class, a bounding box and a confidence for four defect types:

| id | code | defect |
|---|---|---|
| 0 | D00 | longitudinal crack |
| 1 | D10 | transverse crack |
| 2 | D20 | alligator crack |
| 3 | D40 | pothole |

The main model is YOLOv8n (COCO-pretrained). The study measures how data augmentation affects detection of the
four classes, with the pothole class reported separately. It also includes a small capacity comparison with
YOLOv8s and YOLO11n. The success criterion is a gain of at least 2 points mAP@50:95 on the test set over the
no-augmentation baseline.

## Repository layout

```
scripts/build_dataset.py     raw RDD2022 -> data/processed/rdd4_v1 (dedupe, pHash grouping, 70/15/15 split)
scripts/verify_dataset.py    independent checker, recomputes everything from disk (exit 1 on failure)
scripts/build_resampled.py   rdd4_v1 -> rdd4_v1_d40rs (pothole images listed twice, symlinks only)
scripts/train.py             training with named presets (fixed settings + one augmentation change)
scripts/evaluate.py          mAP, per-class AP, P/R/F1 at a val-selected confidence, false-alarm rate
scripts/benchmark_speed.py   batch-1 latency / FPS with a documented timing method
tests/                       unit tests for the evaluation logic
docs/data.md                 dataset decisions, thresholds and limitations
docs/evaluation.md           evaluation method (matching, threshold policy, letterbox sensitivity)
docs/speed.md                speed benchmark method
data/processed/rdd4_v1/      split definition (manifest.csv), summaries and verification report
runs/<name>/                 training records (settings, per-epoch metrics, curves); weights not tracked
reports/                     evaluation and speed reports
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (developed on an RTX 4070 Super, CUDA 12.8).

```
uv sync
uvx --with six kaggle datasets download aliabdelmenam/rdd-2022 -p data/raw   # needs a Kaggle API token
python3 -I -m zipfile -e data/raw/rdd-2022.zip data/raw
uv run python scripts/build_dataset.py
uv run python scripts/verify_dataset.py data/processed/rdd4_v1 --raw data/raw/RDD_SPLIT \
  --source-thresholds "China_Drone=12,China_MotorBike=12,United_States=12,India=10,Japan=10,Norway=8,Czech=8"
```

The build is deterministic (seed 42). `data/processed/rdd4_v1/manifest.csv` in this repository records the
split of every image, so the result can be checked against it.

## Dataset

Source: Kaggle `aliabdelmenam/rdd-2022`, a labelled copy of RDD2022 (CC BY-SA 4.0). It has 38,385 images from
seven sources: China_Drone, China_MotorBike, Czech, India, Japan, Norway and United_States. The images are not
part of this repository.

The Kaggle train/val/test split was not used, because it leaks. Perceptual hashing found 2,485 same-scene pairs
across its splits, including identical frames. The new split works like this:

- Images are grouped by same-source pHash distance, and whole groups are assigned to one split.
- The assignment balances images, sources, classes and empty images. The result is 26,818 train, 5,746 val and
  5,748 test images. Every source and class lands at 70/15/15.
- About 38% of images in each split have no defect, which allows a false-alarm measurement.
- The raw class "other corruption" (manholes, lane markings, crosswalks, patches) is not a target defect. Its
  labels were removed and its images kept as background.

See `docs/data.md` for details.

## Training

```
uv run python scripts/train.py --preset A5_default --name A5_v8n_s0
uv run python scripts/train.py --preset A5_default --model yolov8s.pt --name A5_v8s_s0
uv run python scripts/train.py --preset A5_default --name A5_v8n_s0 --resume   # continue an interrupted run
```

Fixed settings for every run:

- imgsz 640
- batch 16
- 100 epochs, no early stopping
- SGD, lr0 0.01
- seed 0
- the checkpoint with the best val mAP@50:95 is kept

Presets add one change on top of "all augmentation off":

| preset | change |
|---|---|
| `B0` | none (baseline) |
| `A1_geometric` .. `A4_mixup` | one augmentation family each |
| `A5_default` | Ultralytics default detection augmentation (HSV, translate, scale, flip, mosaic) |
| `A5_960` | A5 at imgsz 960 |
| `A5_d40rs` | A5 on the pothole-oversampled train view |

## Evaluation

```
uv run python scripts/evaluate.py --weights runs/A5_v8n_s0/weights/best.pt --split val --name A5_v8n_s0
uv run python scripts/evaluate.py --weights runs/A5_v8n_s0/weights/best.pt --split test --name A5_v8n_s0 \
  --conf-from reports/eval/A5_v8n_s0/val/metrics.json
uv run python scripts/benchmark_speed.py --weights runs/A5_v8n_s0/weights/best.pt --name A5_v8n_s0_fp32
uv run pytest -q tests
```

The two kinds of metrics come from different sources:

- mAP comes from Ultralytics `model.val`.
- Precision, recall, F1 and false-alarm rates come from the script's own matching. The matching is greedy and
  one-to-one at IoU 0.5, using the same per-image letterbox as single-image inference.

The operating confidence is the one with the highest micro-F1 on val. The test split cannot choose its own
threshold; it must reuse the val choice. Test is evaluated once, for the baseline and the final model only.

## Results so far (validation set, single seed)

| run | model | imgsz | mAP50 | mAP50-95 | D40 AP50-95 | micro-F1 | false alarms | latency |
|---|---|---|---|---|---|---|---|---|
| B0 | YOLOv8n, no augmentation | 640 | 0.388 | 0.174 | 0.108 | 0.459 | 10.1% | 5.4 ms |
| A5 | YOLOv8n, default augmentation | 640 | 0.512 | 0.259 | 0.182 | 0.527 | 7.0% | 5.6 ms |
| A5_960 | YOLOv8n, default augmentation | 960 | 0.529 | 0.263 | 0.193 | 0.541 | 7.2% | 5.5 ms |

Latency is the batch-1 median on an RTX 4070 Super (fp32). False alarms are the share of defect-free images
with at least one detection.

Findings:

- **Augmentation is the main gain:** +8.5 points mAP@50:95 over the baseline. The baseline peaks at epoch 15
  and then overfits; A5 is still improving at epoch 100.
- **Training at 960 adds only 0.4 points overall**, which is within single-seed noise. The gain is concentrated
  in the large Norway frames (mAP@50:95 0.102 to 0.136), where 640 px shrinks defects about 6x.
- **The pothole class is limited by confidence rather than detection.** 81% of val potholes are found at a low
  threshold, but only 34% at the operating point. A visual audit of misses and false positives also showed
  ambiguous or missing pothole labels.
- **Square versus per-image letterbox changes measured mAP by about 1.5 points.** A no-augmentation model is
  sensitive to the padding layout (see `docs/evaluation.md`).

## Status

Done:

- Leakage-free dataset with independent verification.
- Evaluation and speed tooling with unit tests.
- Runs B0, A5 and A5_960.

Next:

1. YOLOv8s and YOLO11n with A5 at 640 (capacity comparison).
2. Final model selection on val. Candidates are ranked by mAP@50:95; differences under 1 point count as ties,
   and ties go to the cheaper model.
3. One test evaluation of the baseline and the selected model.
4. Prototype: image upload with visualized detections.

Changes to the original plan, explained in the report:

- The dataset was re-split because the ready split leaked.
- Labels of the "other corruption" class were removed.
- Because of the compute budget, the per-family augmentation runs (A1 to A4) were replaced by the default
  augmentation package, a resolution check and the capacity comparison.
