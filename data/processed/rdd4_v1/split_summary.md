# rdd4_v1 split summary

- raw images: 38385; identical copies dropped: 73; kept: 38312
- grouping: same-source pHash distance <= per-source threshold {'China_Drone': 12, 'China_MotorBike': 12, 'United_States': 12, 'India': 10, 'Japan': 10, 'Norway': 8, 'Czech': 8} (fallback 8) or identical SHA-256; 25303 groups, largest 2492
- class-3 boxes removed: 10705; malformed label lines removed: 1
- seed: 42

## Split overview

| split   |   images |   share_% |   empty |   D00 |   D10 |   D20 |   D40 |   empty_% |
|:--------|---------:|----------:|--------:|------:|------:|------:|------:|----------:|
| train   |    26818 |        70 |   10221 | 18176 |  8266 |  7418 |  4577 |      38.1 |
| val     |     5746 |        15 |    2189 |  3894 |  1771 |  1590 |   980 |      38.1 |
| test    |     5748 |        15 |    2189 |  3897 |  1773 |  1589 |   983 |      38.1 |

## Class box share per split (%)

|     |   train |   val |   test |
|:----|--------:|------:|-------:|
| D00 |      70 |    15 |     15 |
| D10 |      70 |    15 |     15 |
| D20 |      70 |    15 |     15 |
| D40 |      70 |    15 |     15 |

## Source image share per split (%)

| source          |   train |   val |   test |   images |
|:----------------|--------:|------:|-------:|---------:|
| China_Drone     |      70 |    15 |     15 |     2382 |
| China_MotorBike |      70 |    15 |     15 |     1955 |
| Czech           |      70 |    15 |     15 |     2826 |
| India           |      70 |    15 |     15 |     7706 |
| Japan           |      70 |    15 |     15 |    10492 |
| Norway          |      70 |    15 |     15 |     8148 |
| United_States   |      70 |    15 |     15 |     4803 |
