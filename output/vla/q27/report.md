# Step 27: confirmation of look-again on fresh scenes

Edge layout, fresh seeds 10700-10707, per-layout sizes (--size_rng), timing q27, 3 repeats per arm (GPU-balanced). Protocol: NOTES.md step27.

## Protocol checks (robot-side bookkeeping)

| arm | runs | drive before 1st decision | releases w/o fresh estimate / releases | logged released_stale | turn ends | turn steps (median) | release/abstain reasons | check |
|---|---|---|---|---|---|---|---|---|
| none | 24 | 0 | 0/1515 | 0 | {} | - | {'fresh estimate': 1515, 'timeout_no_estimate': 21} | PASS |
| abstain | 24 | 0 | 0/1267 | 0 | {None: 248} | - | {'fresh estimate': 1267, 'lone candidate contradicts noun': 248, 'timeout_no_estimate': 21} | PASS |
| always | 24 | 0 | 0/1475 | 0 | {'reached': 1536} | 58.0 | {'fresh estimate': 1475, 'second view contradicts noun': 58, 'no fresh estimate after second view': 3} | PASS |
| wait | 24 | 0 | 0/1309 | 0 | {'dwell_done': 248} | 57.0 | {'fresh estimate': 1309, 'second view contradicts noun': 194, 'timeout_no_estimate': 21, 'no fresh estimate after second view': 12} | PASS |
| look | 24 | 0 | 0/1483 | 0 | {'reached': 246} | 60.0 | {'fresh estimate': 1483, 'timeout_no_estimate': 21, 'second view contradicts noun': 32} | PASS |
| look_rel | 24 | 0 | 21/1507 | 21 | {'reached': 245} | 60.0 | {'fresh estimate': 1486, 'released_stale': 21, 'second view contradicts noun': 29} | PASS |

Settle quality (offline, encoder without per-step noise; max |velocity| from 1 step before to 4 after the settle decision):

- always: 1536 settles; |v| median 0.025, p95 0.043, max 0.052 rad/s; > 0.1 rad/s: 0.0%; |yaw - target| > tol: 0.0%
- look: 246 settles; |v| median 0.027, p95 0.044, max 0.052 rad/s; > 0.1 rad/s: 0.0%; |yaw - target| > tol: 0.0%
- look_rel: 245 settles; |v| median 0.027, p95 0.044, max 0.052 rad/s; > 0.1 rad/s: 0.0%; |yaw - target| > tol: 0.0%

## Outcomes (per request, mean over 3 repeats; 512 requests, 256 layouts)

| arm | kept per repeat | both kept | kept | strict | wrong first lift | other moved | fell | abstained | triggered | time to success (median s) |
|---|---|---|---|---|---|---|---|---|---|---|
| none | [312, 308, 308] of 512 | **35.0%** | 60.4% | 59.0% | 15.4% | 25.1% | 1.2% | 1.4% | 0.0% | 2.26 |
| abstain | [310, 312, 306] of 512 | **35.7%** | 60.4% | 58.7% | 1.5% | 7.9% | 1.3% | 17.5% | 16.1% | 2.24 |
| always | [368, 364, 370] of 512 | **54.3%** | 71.7% | 64.6% | 1.0% | 14.1% | 0.7% | 4.0% | 100.0% | 3.62 |
| wait | [329, 328, 318] of 512 | **39.7%** | 63.5% | 61.7% | 2.3% | 8.4% | 1.5% | 14.8% | 16.1% | 2.30 |
| look | [352, 354, 353] of 512 | **48.8%** | 68.9% | 67.4% | 1.5% | 8.5% | 1.3% | 3.5% | 16.0% | 2.42 |
| look_rel | [360, 356, 368] of 512 | **50.8%** | 70.6% | 68.8% | 2.1% | 10.3% | 1.5% | 1.9% | 16.0% | 2.46 |

## Pre-registered tests and other differences (95% layout bootstrap CI)

| comparison | both kept | kept | strict | wrong first lift | other moved | verdict |
|---|---|---|---|---|---|---|
| H1: look - none | +13.8% [+9.2%, +18.4%] | +8.5% [+5.5%, +11.6%] | +8.3% [+5.2%, +11.5%] | -13.9% [-16.5%, -11.3%] | -16.6% [-19.8%, -13.5%] | CONFIRMED (lower bound +9.2%, protocol pass) |
| H2: look - wait | +9.1% [+4.4%, +13.8%] | +5.5% [+2.5%, +8.4%] | +5.7% [+2.7%, +8.8%] | -0.8% [-1.6%, -0.3%] | +0.1% [-1.6%, +1.9%] | look better (p=0.0002, Holm 0.0250) |
| H3: look - always | -5.5% [-11.2%, +0.1%] | -2.8% [-6.5%, +1.0%] | +2.8% [-1.2%, +6.8%] | +0.5% [-0.5%, +1.6%] | -5.6% [-8.5%, -2.7%] | no claim (p=0.0550, Holm 0.0500) |
| H4: look - abstain | +13.2% [+8.5%, +18.1%] | +8.5% [+5.5%, +11.6%] | +8.7% [+5.5%, +11.8%] | +0.0% [-0.4%, +0.4%] | +0.6% [-1.1%, +2.2%] | look better (p=0.0000, Holm 0.0167) |
| look_rel - look | +2.0% [-1.8%, +5.9%] | +1.6% [-0.8%, +4.2%] | +1.4% [-1.2%, +4.0%] | +0.7% [+0.1%, +1.2%] | +1.8% [+0.1%, +3.5%] |  |
| always - none | +19.3% [+13.2%, +25.5%] | +11.3% [+7.1%, +15.5%] | +5.5% [+0.9%, +10.2%] | -14.4% [-17.1%, -11.5%] | -11.0% [-14.9%, -7.2%] |  |
| wait - none | +4.7% [+1.2%, +8.2%] | +3.1% [+0.8%, +5.3%] | +2.7% [+0.5%, +4.9%] | -13.0% [-15.8%, -10.4%] | -16.7% [-20.1%, -13.5%] |  |
| abstain - none | +0.7% [-2.5%, +3.8%] | +0.0% [-2.2%, +2.1%] | -0.3% [-2.7%, +2.0%] | -13.9% [-16.5%, -11.3%] | -17.2% [-20.6%, -13.9%] |  |

## Where the difference comes from

- triggered look request-runs (n=246, same request and repeat index in none): kept look 147 vs none 4
- triggered look request-runs (n=246, same request and repeat index in none): strict look 147 vs none 4
- triggered look request-runs (n=246, same request and repeat index in none): wrong look 1 vs none 208
- triggered look request-runs (n=246, same request and repeat index in none): moved look 13 vs none 240
- triggered look request-runs (n=246, same request and repeat index in none): fell look 6 vs none 4
- extra kept look - none: 131 in total, 143 on triggered request-runs
- never-triggered requests (n=429; added after the interim look, not pre-registered): kept look 70.9% vs none 71.8%; better/worse 70/79; fully untriggered layouts 175: -1.0% [-3.7%, +1.8%]

| size set (w x h mm) | none | abstain | always | wait | look | look_rel |
|---|---|---|---|---|---|---|
| 46x70 | 41.9% (n=384) | 42.4% (n=384) | 42.2% (n=384) | 44.8% (n=384) | 48.2% (n=384) | 47.4% (n=384) |
| 54x58 | 60.9% (n=384) | 61.7% (n=384) | 79.7% (n=384) | 62.2% (n=384) | 70.1% (n=384) | 73.4% (n=384) |
| 58x52 | 69.8% (n=384) | 70.3% (n=384) | 80.5% (n=384) | 72.7% (n=384) | 77.9% (n=384) | 81.0% (n=384) |
| 64x46 | 69.0% (n=384) | 67.2% (n=384) | 84.6% (n=384) | 74.2% (n=384) | 79.7% (n=384) | 80.5% (n=384) |

