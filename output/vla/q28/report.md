# Step 28A: the physical cost of looking and matched controls

Edge layout, fresh seeds 10800-10807 (complete: 8), per-layout sizes, timing q28, 3 repeats per arm (GPU-balanced). Protocol: NOTES.md step28a.

## Protocol checks

| arm | runs | drive before 1st decision | releases w/o fresh estimate | turn/dwell ends | pose timeouts | reprojected frames (misses) | release/abstain reasons | check |
|---|---|---|---|---|---|---|---|---|
| look | 24 | 0 | 0 | {'reached': 248} | 0 | 0 (0) | {'timeout_no_estimate': 18, 'fresh estimate': 1504, 'second view contradicts noun': 14} | PASS |
| always | 24 | 0 | 0 | {'reached': 1536} | 0 | 0 (0) | {'fresh estimate': 1494, 'second view contradicts noun': 42} | PASS |
| look_raise | 24 | 0 | 0 | {'reached': 249} | 0 | 0 (0) | {'timeout_no_estimate': 18, 'fresh estimate': 1491, 'second view contradicts noun': 27} | PASS |
| always_raise | 24 | 0 | 0 | {'reached': 1536} | 0 | 0 (0) | {'fresh estimate': 1472, 'second view contradicts noun': 64} | PASS |
| look_raise_rec | 24 | 0 | 0 | {'reached': 249} | 0 | 0 (0) | {'reacquired view contradicts noun': 12, 'fresh estimate': 1497, 'second view contradicts noun': 27} | PASS |
| keep | 24 | 0 | 0 | {'reached': 1270} | 0 | 36778 (1281) | {'keep: no fresh first-view estimate': 18, 'fresh estimate': 1270, 'keep: no defensible first-view target': 248} | PASS |
| hold | 24 | 0 | 0 | {'dwell_done': 1536} | 0 | 0 (0) | {'second view contradicts noun': 311, 'fresh estimate': 1209, 'no fresh estimate after second view': 16} | PASS |
| always_ret | 24 | 0 | 0 | {'reached': 1536} | 0 | 43078 (4004) | {'no fresh estimate after second view': 232, 'fresh estimate': 1258, 'second view contradicts noun': 46} | PASS |
| always_stay | 24 | 0 | 0 | {'reached': 1536} | 0 | 0 (0) | {'fresh estimate': 1492, 'second view contradicts noun': 44} | PASS |

## Outcomes (per request, mean over 3 repeats; 512 requests, 256 layouts)

| arm | both kept | both strict | both clean | kept | strict | wrong first lift | other moved | fell | abstained | pre-handoff >1 cm | >3 cm | peak (mm, mean) | observe time / request (s) | handoff (median s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look | **53.3%** | 49.7% | 47.7% | 72.1% | 70.0% | 1.9% | 11.0% | 1.0% | 2.1% | 5.0% | 3.8% | 3.2 | 0.19 | 0.14 |
| always | **53.0%** | 46.5% | 45.3% | 71.2% | 65.8% | 1.0% | 13.7% | 0.7% | 2.7% | 17.0% | 11.3% | 9.3 | 1.16 | 1.40 |
| look_raise | **53.5%** | 50.3% | 50.3% | 72.7% | 70.4% | 1.6% | 10.0% | 1.6% | 2.9% | 0.8% | 0.2% | 0.2 | 0.28 | 0.14 |
| always_raise | **49.0%** | 47.1% | 47.1% | 68.1% | 66.1% | 1.5% | 10.2% | 0.8% | 4.2% | 1.4% | 0.4% | 10.2 | 1.57 | 1.52 |
| look_raise_rec | **53.6%** | 50.0% | 50.0% | 72.2% | 69.7% | 2.1% | 11.7% | 1.0% | 2.5% | 0.8% | 0.2% | 0.2 | 0.28 | 0.14 |
| keep | **34.8%** | 30.9% | 30.6% | 60.4% | 54.4% | 1.5% | 14.6% | 0.7% | 17.3% | 12.6% | 8.2% | 6.3 | 0.96 | 1.36 |
| hold | **33.7%** | 30.1% | 30.1% | 59.4% | 56.5% | 0.8% | 9.1% | 0.6% | 21.3% | 1.8% | 0.4% | 0.4 | 1.16 | 1.38 |
| always_ret | **37.0%** | 34.8% | 34.4% | 60.4% | 55.6% | 0.8% | 11.3% | 0.7% | 18.1% | 19.3% | 11.7% | 25.0 | 2.29 | 2.60 |
| always_stay | **52.5%** | 46.4% | 45.2% | 71.2% | 66.4% | 1.5% | 13.9% | 0.7% | 2.9% | 17.0% | 11.3% | 9.5 | 2.29 | 2.60 |

## P1: arm clearance (pre-registered adoption rule)

| comparison | pre-handoff >1 cm | both kept | both strict | both clean | kept | observe time (s) | verdict |
|---|---|---|---|---|---|---|---|
| P1: look_raise - look | -4.2% [-6.1%, -2.5%] | +0.3% [-4.0%, +4.4%] | +0.5% [-3.8%, +4.8%] | +2.6% [-1.8%, +6.9%] | +0.5% [-2.1%, +3.2%] | +0.09 | ADOPT (disturbance upper -2.5% < 0: True; both-kept lower -4.0% > -5 pp: True) |
| P1b: always_raise - always | -15.6% [-19.9%, -11.7%] | -4.0% [-8.7%, +0.7%] | +0.7% [-4.2%, +5.6%] | +1.8% [-3.1%, +6.6%] | -3.1% [-6.4%, +0.2%] | +0.40 | NOT ADOPTED (disturbance upper -11.7% < 0: True; both-kept lower -8.7% > -5 pp: False) |

## S1-S3: decomposition (both kept, Holm over three)

| test | comparison | both kept | both strict | kept | wrong first lift | pre-handoff >1 cm | verdict |
|---|---|---|---|---|---|---|---|
| S1 | always - keep | +18.2% [+12.6%, +23.7%] | +15.6% [+10.4%, +21.1%] | +10.9% [+7.3%, +14.5%] | -0.5% [-1.6%, +0.5%] | +4.4% [+2.5%, +6.6%] | first better (p=0.0000, Holm 0.0167) |
| S2 | always - hold | +19.3% [+13.4%, +25.0%] | +16.4% [+10.7%, +22.0%] | +11.8% [+7.6%, +15.9%] | +0.1% [-0.7%, +1.0%] | +15.2% [+11.3%, +19.5%] | first better (p=0.0000, Holm 0.0250) |
| S3 | always_ret - always_stay | -15.5% [-21.5%, -9.8%] | -11.6% [-17.2%, -6.0%] | -10.7% [-14.6%, -6.7%] | -0.7% [-1.4%, +0.0%] | +2.3% [+1.0%, +3.9%] | second better (p=0.0000, Holm 0.0500) |

## Other differences (descriptive)

| comparison | both kept | both clean | kept | pre-handoff >1 cm |
|---|---|---|---|---|
| look_raise_rec - look_raise | +0.1% [-3.6%, +3.9%] | -0.3% [-4.2%, +3.6%] | -0.5% [-2.8%, +1.9%] | +0.0% [+0.0%, +0.0%] |
| always - look | -0.3% [-5.6%, +4.9%] | -2.3% [-7.4%, +2.6%] | -0.9% [-4.4%, +2.6%] | +12.0% [+8.7%, +15.4%] |
| always_raise - look_raise | -4.6% [-9.4%, +0.3%] | -3.1% [-8.1%, +1.7%] | -4.6% [-7.8%, -1.2%] | +0.6% [+0.0%, +1.4%] |
| keep - hold | +1.0% [-3.8%, +6.0%] | +0.5% [-4.4%, +5.6%] | +0.9% [-2.5%, +4.3%] | +10.8% [+7.7%, +14.1%] |
| always_ret - always | -16.0% [-21.5%, -10.5%] | -10.9% [-16.1%, -5.7%] | -10.8% [-14.7%, -7.0%] | +2.3% [+1.0%, +3.9%] |
| always_stay - always | -0.5% [-5.1%, +4.2%] | -0.1% [-4.6%, +4.3%] | -0.1% [-3.0%, +3.0%] | +0.0% [+0.0%, +0.0%] |

- first-view timeout rows in look_raise (n=18): kept look_raise_rec 1, always_raise 9, look_raise 0 by construction; recovery events in look_raise_rec on those rows {'recover_reacquire': 18, 'recover_turn': 3}
- keep: 1270 turns with a kept track; lost after the turn 0; reprojected frames 36778, misses 1281
- always_ret: returns completed 1490; lost after return 232

## Exploratory split by the first view (added after the run; not pre-registered)

Triggered = the look arm found no defensible first-view target in at least 2 of 3 repeats (16.2% of requests; 32.0% of layouts contain one).

| comparison | kept, triggered requests | kept, untriggered requests | both kept, layouts with a trigger | both kept, layouts without |
|---|---|---|---|---|
| always - keep | +66.3% [+57.8%, +74.7%] | +0.2% [-3.0%, +3.3%] | +52.8% [+44.3%, +61.4%] | +1.9% [-3.4%, +7.3%] |
| always - hold | +52.2% [+41.8%, +62.2%] | +4.0% [-0.1%, +8.2%] | +45.1% [+35.8%, +54.5%] | +7.1% [+0.4%, +13.6%] |
| always_ret - always_stay | -53.8% [-63.5%, -43.4%] | -2.4% [-6.1%, +1.1%] | -48.8% [-58.1%, -39.4%] | +0.2% [-6.1%, +6.3%] |
| always - look | +1.2% [-4.8%, +7.2%] | -1.3% [-5.2%, +2.7%] | +2.0% [-5.7%, +9.3%] | -1.3% [-8.0%, +5.6%] |
| look_raise - look | +2.4% [-6.4%, +11.2%] | +0.2% [-2.3%, +2.6%] | -1.2% [-11.0%, +8.9%] | +1.0% [-3.3%, +5.2%] |
| always_raise - always | +4.0% [-5.2%, +13.3%] | -4.5% [-8.0%, -1.0%] | -5.3% [-14.6%, +4.5%] | -3.4% [-9.0%, +1.9%] |
| keep - hold | -14.1% [-21.7%, -7.2%] | +3.8% [-0.3%, +7.8%] | -7.7% [-13.4%, -2.8%] | +5.2% [-1.5%, +11.9%] |

| arm | kept, triggered | kept, untriggered | abstained, triggered | abstained, untriggered |
|---|---|---|---|---|
| look | 65.1% | 73.5% | 5.6% | 1.4% |
| always | 66.3% | 72.2% | 6.0% | 2.1% |
| look_raise | 67.5% | 73.7% | 10.8% | 1.4% |
| always_raise | 70.3% | 67.7% | 10.8% | 2.9% |
| look_raise_rec | 69.1% | 72.8% | 10.8% | 0.9% |
| keep | 0.0% | 72.0% | 99.6% | 1.4% |
| hold | 14.1% | 68.2% | 80.3% | 9.9% |
| always_ret | 11.6% | 69.9% | 79.9% | 6.1% |
| always_stay | 65.5% | 72.3% | 6.8% | 2.1% |

