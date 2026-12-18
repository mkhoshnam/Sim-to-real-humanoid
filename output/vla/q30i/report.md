# Step 30 Phase 4: V19c vs v17b in Isaac (edge layouts, look_raise legacy and abs)

Fresh seeds 11000-11007 (complete: 8), timing q28, --noise, 3 repeats per arm. Protocol: NOTES.md step30-p4. Simulator state is used for scoring only.

## Protocol checks

| arm | runs | drive before 1st decision | stale releases | rule | export | check |
|---|---|---|---|---|---|---|
| v17b_lr | 24 | 0 | 0 | {'legacy': 24} | {'v17b5400': 24} | PASS |
| v19c_lr | 24 | 0 | 0 | {'legacy': 24} | {'v19c6199': 24} | PASS |
| v17b_lra | 24 | 0 | 0 | {'abs': 24} | {'v17b5400': 24} | PASS |
| v19c_lra | 24 | 0 | 0 | {'abs': 24} | {'v19c6199': 24} | PASS |

## Outcomes (512 requests, 256 layouts per arm, means over 3 repeats)

| arm | both kept | both strict | kept | abstained | triggered | wrong first lift | other moved | fell | pre-handoff >1 cm | median t success s |
|---|---|---|---|---|---|---|---|---|---|---|
| v17b_lr | **47.7%** | 44.1% | 68.6% | 2.8% | 18.6% | 3.2% | 10.0% | 1.6% | 0.6% | 2.52 |
| v19c_lr | **48.0%** | 43.8% | 68.6% | 2.7% | 18.6% | 3.5% | 11.5% | 2.3% | 0.6% | 2.50 |
| v17b_lra | **49.7%** | 46.5% | 69.7% | 3.5% | 25.3% | 2.3% | 10.0% | 1.5% | 0.8% | 2.64 |
| v19c_lra | **49.1%** | 44.0% | 70.0% | 3.2% | 25.1% | 2.6% | 10.5% | 3.1% | 0.8% | 2.62 |

## P (primary) and guards: v19c_lr - v17b_lr

- both kept +0.4% [-4.2%, +4.9%] (p=0.8644) -> **POSITIVE (not significant)**
- both strict -0.4% [-5.1%, +4.3%]; kept +0.0% [-3.1%, +3.2%]; fell +0.7% [-0.5%, +1.8%]; pre-handoff >1 cm +0.0% [+0.0%, +0.0%]; wrong first lift +0.3% [-0.3%, +1.0%]; other moved +1.5% [-0.4%, +3.4%]
- guards: both strict lower > -5 pp: VIOLATED; fell diff <= +2 pp: ok; pre-handoff >1 cm diff <= +2 pp: ok; protocol: ok
- eligible for the robustness checks: False

## A (matched check under look_raise_abs): v19c_lra - v17b_lra

- both kept -0.7% [-5.3%, +4.2%] (p=0.7896); sign kept: False
- both strict -2.5% [-7.4%, +2.3%]; kept +0.3% [-2.8%, +3.5%]; fell +1.6% [+0.3%, +2.8%]; pre-handoff >1 cm +0.0% [+0.0%, +0.0%]
- descriptive, controller within policy: v17b lra - lr +2.1% [-1.7%, +5.7%]; v19c lra - lr +1.0% [-2.5%, +4.6%]

## Paired layouts (both kept averaged over repeats)

| comparison | candidate higher | equal | baseline higher |
|---|---|---|---|
| v19c_lr - v17b_lr | 69 | 123 | 64 |
| v19c_lra - v17b_lra | 65 | 116 | 75 |

## M (mechanism, repeat 0 traces, non-abstained requests; simulator state for scoring only)

| arm | traces | early tip (>30 deg before lift) | reached (<4 cm) | lifted given reached | placed then lost | partner kept when one failed |
|---|---|---|---|---|---|---|
| v17b_lr | 8 | 27.5% | 89.4% | 93.7% | 5.4% | 101 of 125 failed layouts |
| v19c_lr | 8 | 23.7% | 90.5% | 91.3% | 8.0% | 103 of 133 failed layouts |
| v17b_lra | 8 | 27.2% | 91.1% | 92.9% | 7.9% | 102 of 129 failed layouts |
| v19c_lra | 8 | 21.6% | 91.1% | 93.8% | 9.1% | 102 of 129 failed layouts |

Early tip by target (rate, n):

| target | v17b_lr | v19c_lr | v17b_lra | v19c_lra |
|---|---|---|---|---|
| block 46mm | 14.1% (64) | 12.7% (63) | 21.0% (62) | 9.5% (63) |
| block 52mm | 14.8% (61) | 8.2% (61) | 20.0% (60) | 4.9% (61) |
| block 58mm | 21.9% (64) | 10.9% (64) | 15.6% (64) | 14.1% (64) |
| block 70mm | 27.4% (62) | 26.2% (61) | 27.9% (61) | 23.0% (61) |
| cylinder 46mm | 24.2% (62) | 14.5% (62) | 21.7% (60) | 16.4% (61) |
| cylinder 52mm | 25.0% (60) | 18.0% (61) | 19.7% (61) | 13.1% (61) |
| cylinder 58mm | 34.4% (64) | 37.5% (64) | 31.2% (64) | 31.2% (64) |
| cylinder 70mm | 59.0% (61) | 62.3% (61) | 61.7% (60) | 60.7% (61) |

## L0 (MuJoCo static pusher, seeds 4-9, 128 envs each; runs: v17b 6, v19c 6)

| metric | v17b | v19c | diff pp |
|---|---|---|---|
| success | 77.47% | 78.12% | +0.65 |
| success_at_end | 73.31% | 73.18% | -0.13 |
| grasped | 94.40% | 94.14% | -0.26 |
| lifted | 83.59% | 84.64% | +1.04 |
| fell | 1.82% | 1.43% | -0.39 |
| failure: fell | 0.65% | 0.26% | -0.39 |
| failure: lost_in_carry | 0.78% | 0.65% | -0.13 |
| failure: never_seen | 5.47% | 5.47% | +0.00 |
| failure: not_lifted | 9.24% | 8.59% | -0.65 |
| failure: not_reached | 1.04% | 1.30% | +0.26 |
| failure: not_released | 1.56% | 2.73% | +1.17 |
| failure: object_off_table | 0.78% | 0.52% | -0.26 |
| failure: placed_off_centre | 2.99% | 2.34% | -0.65 |

- seed 1-3 L0 drop replicated (success-ever <= -3 pp and at end <= -2 pp): False

