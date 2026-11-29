# Dataset verification report

- processed: `/home/whis/projects/roadscan/data/processed/rdd4_v1`
- raw: `/home/whis/projects/roadscan/data/raw/RDD_SPLIT`
- pHash threshold: 8 (per-source overrides: {'China_Drone': 12, 'China_MotorBike': 12, 'United_States': 12, 'India': 10, 'Japan': 10, 'Norway': 8, 'Czech': 8})

## Hard checks

| # | check | result | problems |
|---|---|---|---|
| 1 | data.yaml keys/values/paths | PASS | 0 |
| 2 | image/label pairing, unique stems, no unexpected files | PASS | 0 |
| 3 | label validity (5 fields, class 0..3, ranges, finite) | PASS | 0 |
| 4 | label fidelity vs raw (drop malformed + class 3, remap 4->3) | PASS | 0 |
| 5 | image fidelity (SHA-256 equals raw file) | PASS | 0 |
| 6 | accounting (every raw image processed xor dropped; kept_stem valid) | PASS | 0 |
| 7 | no exact (SHA-256) duplicates across splits | PASS | 0 |
| 8 | no cross-split same-source pHash pairs within the source threshold | PASS | 0 |
| 9 | manifest consistency (split/source/orig_split/counts/hashes/groups) | PASS | 0 |

## Warnings

- none

## Per-split summary

| split | images | pct_total | empty_pct | n_D00 | n_D10 | n_D20 | n_D40 |
|---|---|---|---|---|---|---|---|
| train | 26818 | 70.00 | 38.11 | 18176 | 8266 | 7418 | 4577 |
| val | 5746 | 15.00 | 38.10 | 3894 | 1771 | 1590 | 980 |
| test | 5748 | 15.00 | 38.08 | 3897 | 1773 | 1589 | 983 |

## Boxes per class: split shares

| class | train | val | test | train_% | val_% | test_% |
|---|---|---|---|---|---|---|
| D00 | 18176 | 3894 | 3897 | 70.00 | 15.00 | 15.01 |
| D10 | 8266 | 1771 | 1773 | 69.99 | 15.00 | 15.01 |
| D20 | 7418 | 1590 | 1589 | 70.00 | 15.00 | 14.99 |
| D40 | 4577 | 980 | 983 | 69.98 | 14.98 | 15.03 |

## Images per source: split shares

| source | train | val | test | train_% | val_% | test_% |
|---|---|---|---|---|---|---|
| China_Drone | 1668 | 357 | 357 | 70.03 | 14.99 | 14.99 |
| China_MotorBike | 1369 | 293 | 293 | 70.03 | 14.99 | 14.99 |
| Czech | 1978 | 424 | 424 | 69.99 | 15.00 | 15.00 |
| India | 5394 | 1156 | 1156 | 70.00 | 15.00 | 15.00 |
| Japan | 7344 | 1574 | 1574 | 70.00 | 15.00 | 15.00 |
| Norway | 5703 | 1222 | 1223 | 69.99 | 15.00 | 15.01 |
| United_States | 3362 | 720 | 721 | 70.00 | 14.99 | 15.01 |

## pHash near-leakage (same source, cross-split pairs, per-source thresholds)

| source | images | threshold | pairs <= thr | <= thr+2 | <= thr+4 | within-split d=0 |
|---|---|---|---|---|---|---|
| China_Drone | 2382 | 12 | 0 | 76 | 424 | 0 |
| China_MotorBike | 1955 | 12 | 0 | 276 | 1144 | 0 |
| Czech | 2826 | 8 | 0 | 1102 | 5694 | 0 |
| India | 7706 | 10 | 0 | 2406 | 12221 | 0 |
| Japan | 10492 | 10 | 0 | 2276 | 12310 | 0 |
| Norway | 8148 | 8 | 0 | 2183 | 11392 | 0 |
| United_States | 4803 | 12 | 0 | 1600 | 8399 | 0 |
| TOTAL | 38312 | - | 0 | 9919 | 51584 | 0 |

Within-split same-source pairs at distance 0: **0**

SHA-256 duplicate groups inside processed (same split): 0 (of 0 groups with >1 file)


## Dropped images

73 rows; reasons: {'phash0_duplicate': 72, 'sha256_duplicate': 1}

73 checked against kept_stem: 1 byte-identical, 0 with pHash distance > own-source threshold.


**Overall: PASS**
