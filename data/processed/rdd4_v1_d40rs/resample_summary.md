# rdd4_v1_d40rs

- source: `/home/whis/projects/roadscan/data/processed/rdd4_v1` (train only; val/test point to the source)
- images containing D40 appear 2x per epoch: 2570 images
- train entries per epoch: 29388 (source 26818)
- all entries are symlinks to the source files; nothing is copied or modified

| class | boxes/epoch source | boxes/epoch resampled | share source % | share resampled % |
|---|---|---|---|---|
| D00 | 18176 | 19414 | 47.3 | 42.1 |
| D10 | 8266 | 8780 | 21.5 | 19.0 |
| D20 | 7418 | 8811 | 19.3 | 19.1 |
| D40 | 4577 | 9154 | 11.9 | 19.8 |
