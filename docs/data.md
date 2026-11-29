# Data: rdd4_v1

## Source
Kaggle `aliabdelmenam/rdd-2022` (RDD2022 / CRDDC 2022, CC BY-SA 4.0), 38,385 images with YOLO labels,
7 sources: China_Drone, China_MotorBike, Czech, India, Japan, Norway, United_States.

```
uvx --with six kaggle datasets download aliabdelmenam/rdd-2022 -p data/raw   # needs ~/.kaggle/access_token
python3 -I -m zipfile -e data/raw/rdd-2022.zip data/raw
```

## Build and verify
```
uv run python scripts/build_dataset.py            # -> data/processed/rdd4_v1 (~80 s)
uv run python scripts/verify_dataset.py data/processed/rdd4_v1 --raw data/raw/RDD_SPLIT \
  --source-thresholds "China_Drone=12,China_MotorBike=12,United_States=12,India=10,Japan=10,Norway=8,Czech=8"
```
`verify_dataset.py` was written independently of the builder and recomputes everything from disk
(label fidelity vs raw, SHA-256, pHash, accounting, manifest). Both must agree before training.

## Decisions
| Topic | Decision | Why |
|---|---|---|
| Classes | 0 D00, 1 D10, 2 D20, 3 D40 (raw 4). Raw 3 "other corruption" labels removed, images kept. | Raw 3 = manholes, blurred lane lines, crosswalks, repair patches: not defects. 4,546 of the 7,440 images with raw-3 boxes also contain real defects (9,414 boxes). Keeping the images teaches the model these objects are background. |
| Original split | Discarded; all images pooled and re-split. | pHash found 2,485 same-scene cross-split pairs in the Kaggle split, including identical re-encoded frames (e.g. train/Japan_003130 = test/Japan_004433). File numbers are not capture order. |
| Identical copies | Same source + pHash distance 0, or identical bytes: keep one (most boxes). 73 dropped, listed in `dropped.csv`. | Avoid double counting. |
| Grouping | Same-source pairs with pHash distance <= per-source threshold are linked; connected components form groups; whole groups go to one split. | Consecutive frames of the same road show the same defects. |
| Thresholds | China_Drone/China_MotorBike/United_States 12, India/Japan 10, Norway/Czech 8 | Chosen by visually checking pairs at the boundary per source, with the largest group kept under ~35% of its source (higher thresholds chain into giant clusters, e.g. Norway at 10 -> 60%). |
| Split | 70/15/15 by greedy group assignment balancing images, per-source images, per-class boxes, empty images, D40 images (seed 42). | Every source and class lands at 70/15/15 (±0.05 pp). Groups are placed largest first (weights: images 4, D40 images 2, other features 1); identical-copy ties keep the smallest stem. |
| Test set | Not used for any model selection; thresholds chosen on val; test evaluated once at the end. | Keeps the final number honest. |

## Result
| split | images | empty % | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|---|
| train | 26,818 | 38.1 | 18,176 | 8,266 | 7,418 | 4,577 |
| val | 5,746 | 38.1 | 3,894 | 1,771 | 1,590 | 980 |
| test | 5,748 | 38.1 | 3,897 | 1,773 | 1,589 | 983 |

## Known limitations
- pHash is a global image descriptor. Just above the thresholds, India/Japan/US/Norway/Czech pairs were
  different scenes on inspection, but China_MotorBike close-up asphalt textures are hard to judge
  (276 cross-split pairs at distance 14). Residual near-leakage there cannot be ruled out.
- Image sizes vary from 512x512 to 4040x2035 (Norway, Czech-like wide frames); thin cracks shrink at imgsz 640.
- One malformed raw label line was dropped.

## Verification checks
`scripts/verify_dataset.py` recomputes everything from disk; `manifest.csv` and `dropped.csv` are only cross-checked. Nine hard checks (any failure gives exit code 1):
1. `data.yaml` keys, values and paths.
2. Image/label pairing, unique stems, no unexpected files.
3. Label validity (5 fields, class 0..3, value ranges, finite).
4. Label fidelity vs raw (malformed lines and raw class 3 dropped, raw 4 remapped to 3).
5. Image fidelity (SHA-256 equals the raw file).
6. Accounting (every raw image is processed xor dropped; `kept_stem` valid).
7. No exact (SHA-256) duplicates across splits.
8. No cross-split same-source pHash pairs within the source threshold.
9. Manifest consistency (split, source, orig_split, counts, hashes, groups).

## Resampled view: rdd4_v1_d40rs
`scripts/build_resampled.py` builds `data/processed/rdd4_v1_d40rs`: the rdd4_v1 train split with every
image that contains D40 listed twice per epoch (2,570 images; 29,388 train entries instead of 26,818; D40
box share per epoch 11.9% -> 19.8%). Other classes inside those images are repeated as well (e.g. D20 boxes
7,418 -> 8,811), so this is D40-image oversampling, not D40-only reweighting. All entries are symlinks to
rdd4_v1 files; its `data.yaml` points val/test to rdd4_v1, so val/test are identical.
```
uv run python scripts/build_resampled.py [--overwrite]      # ~10 s; refuses non-sibling --out and dirs it did not create
```
Evaluate models trained on it with the default rdd4_v1 `data.yaml` (evaluate.py reads `manifest.csv` from the
data root, which only rdd4_v1 has). Used by preset `A5_d40rs` (deferred, see CLAUDE.md status).

