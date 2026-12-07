# Stress test

Written by `stress_test.py`. It uses 72 photos with known answers: the two unedited ones and their variants. One line counts every visible part in every photo.

## Supplied test photos, never used for fitting

| | Correct | Missing parts called present | Present parts called absent |
|---|---|---|---|
| BG_00_TestImage | 14 of 14 (100.0%) | 0 of 3 | 0 of 11 |
| BG_00_TestImage2 | 14 of 14 (100.0%) | 0 of 1 | 0 of 13 |
| BG_00_TestImage3 | 14 of 14 (100.0%) | 0 of 2 | 0 of 12 |

## Supplied photos with tiny changes

All five supplied photos, each changed in 7 small ways: saved as JPEG 92, saved as JPEG 75, 5% brighter, 5% darker, slightly soft, fine grain, resized. No answer should change.

| | Correct | Missing parts called present | Present parts called absent |
|---|---|---|---|
| 35 photos | 448 of 448 (100.0%) | 0 of 63 | 0 of 385 |

## Variants the weights have not seen

For each line the weights are fitted again without the photos they are tested on.

| | Correct | Missing parts called present | Present parts called absent |
|---|---|---|---|
| Fitted on one half of the variants, tested on the other | 391 of 396 (98.7%) | 5 of 128 | 0 of 268 |
| The same, the other way round | 395 of 396 (99.7%) | 0 of 134 | 1 of 262 |
| Fitted on the other box only, tested on AI_sample_CAD | 497 of 504 (98.6%) | 5 of 154 | 2 of 350 |
| Fitted on the other box only, tested on TestCase2 | 286 of 288 (99.3%) | 2 of 108 | 0 of 180 |

## By kind of variant, with the final weights

| | Correct | Missing parts called present | Present parts called absent |
|---|---|---|---|
| Unedited photo | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Parts removed or turned | 522 of 528 (98.9%) | 6 of 226 | 0 of 302 |
| Dark | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Bright | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Warm light | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Blur | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Noise | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| Strong JPEG | 22 of 22 (100.0%) | 0 of 3 | 0 of 19 |
| CAD out of line | 110 of 110 (100.0%) | 0 of 15 | 0 of 95 |
| **All of them** | 786 of 792 (99.2%) | 6 of 262 | 0 of 530 |
