# Step 31A2: robustness of the task-done hold (v17b + look_raise_abs)

Fresh seeds 11200-11207, 2 repeats per arm, --noise in every arm. Protocol: NOTES.md step31a2. Simulator state is used for scoring only.

## Protocol checks

| arm | runs | drive before 1st decision | stale releases | rule / export | hold | stress settings | check |
|---|---|---|---|---|---|---|---|
| cam_n | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {False: 16} | True | PASS |
| cam_h | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {True: 16} | True | PASS |
| light_n | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {False: 16} | True | PASS |
| light_h | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {True: 16} | True | PASS |
| phys_n | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {False: 16} | True | PASS |
| phys_h | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {True: 16} | True | PASS |
| occl_n | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {False: 16} | True | PASS |
| occl_h | 16 | 0 | 0 | {('abs', 'v17b5400'): 16} | {True: 16} | True | PASS |

## Outcomes (512 requests, 256 layouts per arm, means over 2 repeats)

| arm | both kept | both strict | kept | abstained | wrong first lift | other moved | fell | pre-handoff >1 cm |
|---|---|---|---|---|---|---|---|---|
| cam_n | **47.3%** | 43.0% | 68.8% | 2.9% | 1.6% | 12.0% | 0.7% | 0.8% |
| cam_h | **50.0%** | 44.9% | 70.1% | 2.6% | 1.2% | 10.2% | 0.1% | 0.8% |
| light_n | **54.7%** | 53.5% | 72.8% | 3.3% | 0.8% | 7.1% | 1.1% | 0.8% |
| light_h | **56.1%** | 53.9% | 75.1% | 3.1% | 0.9% | 6.4% | 0.4% | 0.8% |
| phys_n | **44.1%** | 41.4% | 66.2% | 4.7% | 1.8% | 9.7% | 2.1% | 0.6% |
| phys_h | **48.0%** | 45.5% | 68.8% | 4.7% | 2.1% | 9.8% | 0.5% | 0.5% |
| occl_n | **50.2%** | 47.7% | 70.6% | 3.8% | 1.3% | 12.6% | 0.1% | 0.6% |
| occl_h | **53.1%** | 50.4% | 72.9% | 4.0% | 1.6% | 10.1% | 0.2% | 0.6% |

## Verdict per stress: hold - no hold

| stress | both kept | both strict | fell | kept | verdict |
|---|---|---|---|---|---|
| cam | +2.7% [-1.8%, +7.2%] | +2.0% [-2.5%, +6.4%] | -0.6% [-1.2%, -0.1%] | +1.4% [-1.5%, +4.2%] | **PASS** |
| light | +1.4% [-3.1%, +5.9%] | +0.4% [-4.1%, +4.9%] | -0.7% [-1.4%, -0.1%] | +2.3% [-0.4%, +5.1%] | **PASS** |
| phys | +3.9% [+0.0%, +7.8%] | +4.1% [+0.2%, +8.2%] | -1.6% [-2.6%, -0.5%] | +2.6% [+0.2%, +5.1%] | **PASS** |
| occl | +2.9% [-2.0%, +7.8%] | +2.7% [-2.0%, +7.6%] | +0.1% [-0.2%, +0.5%] | +2.2% [-0.5%, +5.1%] | **PASS** |

- hold robust across all four stresses: **True**

## Counts and trigger diagnostics (all repeats; live = before scoring ended)

| arm | requests | placed ever | kept | placed, lost with fall | placed, lost without fall | falls without prior placement | live firings | live, never placed | ... target never lifted | firing before first expert drive | latency p50 / p90 s | placed, no live firing | tall cylinder kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cam_n | 1024 | 782 | 704 | 6 | 72 | 1 | 0 | 0 | 0 | 0 | - | 0 | 44/128 |
| cam_h | 1024 | 803 | 718 | 0 | 85 | 1 | 789 | 45 | 24 | 0 | 0.58 / 1.96 | 59 | 45/128 |
| light_n | 1024 | 813 | 745 | 6 | 62 | 5 | 0 | 0 | 0 | 0 | - | 0 | 50/128 |
| light_h | 1024 | 812 | 769 | 0 | 43 | 4 | 854 | 61 | 49 | 0 | 0.56 / 1.30 | 19 | 49/128 |
| phys_n | 1024 | 741 | 678 | 17 | 46 | 4 | 0 | 0 | 0 | 0 | - | 0 | 36/128 |
| phys_h | 1024 | 752 | 705 | 0 | 47 | 5 | 799 | 80 | 66 | 0 | 0.56 / 1.26 | 33 | 39/128 |
| occl_n | 1024 | 792 | 723 | 1 | 68 | 0 | 0 | 0 | 0 | 0 | - | 0 | 50/128 |
| occl_h | 1024 | 806 | 746 | 0 | 60 | 2 | 810 | 50 | 35 | 0 | 0.56 / 1.62 | 46 | 53/128 |

## Wrong-track holds (repeat 0 traces, live firings)

| arm | live firings | estimate near another object and far from the target | ... in kept requests | ... in never-placed requests |
|---|---|---|---|---|
| cam_h | 401 | 5 | 0 | 5 |
| light_h | 432 | 4 | 0 | 4 |
| phys_h | 404 | 9 | 0 | 8 |
| occl_h | 414 | 7 | 0 | 7 |

## Occlusion timing (occl arms, all repeats)

| arm | window started before first success (or never placed): kept / n | window started after first success: kept / n |
|---|---|---|
| occl_n | 74 / 322 | 649 / 702 |
| occl_h | 80 / 314 | 666 / 710 |

## Paired layouts (both kept averaged over repeats)

| stress | hold higher | equal | no hold higher |
|---|---|---|---|
| cam | 57 | 154 | 45 |
| light | 54 | 154 | 48 |
| phys | 48 | 173 | 35 |
| occl | 57 | 153 | 46 |

