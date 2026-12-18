# Step 31A live test: task-done hold on v17b and V19c (look_raise_abs)

Fresh seeds 11100-11107 (complete: 8), timing q28, --noise, 3 repeats per arm. Protocol: NOTES.md step31a-live. Simulator state is used for scoring only.

## Protocol checks

| arm | runs | drive before 1st decision | stale releases | rule | export | done hold | check |
|---|---|---|---|---|---|---|---|
| v17b_n | 24 | 0 | 0 | {'abs': 24} | {'v17b5400': 24} | {False: 24} | PASS |
| v17b_h | 24 | 0 | 0 | {'abs': 24} | {'v17b5400': 24} | {True: 24} | PASS |
| v19c_n | 24 | 0 | 0 | {'abs': 24} | {'v19c6199': 24} | {False: 24} | PASS |
| v19c_h | 24 | 0 | 0 | {'abs': 24} | {'v19c6199': 24} | {True: 24} | PASS |

## Outcomes (512 requests, 256 layouts per arm, means over 3 repeats)

| arm | both kept | both strict | kept | abstained | wrong first lift | other moved | fell | pre-handoff >1 cm |
|---|---|---|---|---|---|---|---|---|
| v17b_n | **53.6%** | 51.4% | 73.2% | 3.0% | 1.8% | 8.9% | 1.0% | 0.8% |
| v17b_h | **55.2%** | 53.4% | 73.2% | 3.3% | 1.9% | 8.5% | 0.4% | 0.8% |
| v19c_n | **52.9%** | 49.2% | 70.8% | 3.0% | 1.8% | 10.4% | 3.0% | 0.8% |
| v19c_h | **55.5%** | 51.2% | 73.0% | 3.0% | 2.0% | 9.5% | 0.4% | 0.8% |

## M: placements, late falls and trigger (all repeats, counts of request outcomes)

| arm | requests | placed ever | kept at end | placed, lost with fall | placed, lost without fall | falls without prior success | trigger fired: placed / never placed | latency p50 / p90 s | placed, not fired |
|---|---|---|---|---|---|---|---|---|---|
| v17b_n | 1536 | 1223 | 1125 | 10 | 88 | 5 | 0 / 0 | - | 0 |
| v17b_h | 1536 | 1195 | 1125 | 1 | 69 | 5 | 1147 / 119 | 0.56 / 1.28 | 48 |
| v19c_n | 1536 | 1212 | 1087 | 41 | 84 | 5 | 0 / 0 | - | 0 |
| v19c_h | 1536 | 1200 | 1122 | 0 | 78 | 6 | 1166 / 129 | 0.56 / 1.06 | 34 |

## H1 (primary): v17b_h - v17b_n

- both kept +1.6% [-2.3%, +5.3%] (p=0.4322); both strict +2.0% [-2.1%, +6.0%]; kept -0.0% [-2.3%, +2.3%]; fell -0.6% [-1.2%, -0.1%]; other moved -0.3% [-2.0%, +1.5%]
- verdict: **ADOPT hold** (point >= 0: True; lower > -5 pp: True; falls point <= 0: True; protocol: True)

## H2 (secondary): v19c_h - v19c_n

- both kept +2.6% [-0.9%, +6.1%] (p=0.1402); both strict +2.0% [-1.8%, +5.9%]; kept +2.3% [-0.1%, +4.7%]; fell -2.6% [-3.8%, -1.5%]

## H3 (decision-relevant): v19c_h - v17b_h

- both kept +0.3% [-4.6%, +4.9%] (p=0.8980); both strict -2.2% [-7.2%, +2.7%]; kept -0.2% [-3.3%, +2.8%]; fell +0.0% [-0.4%, +0.4%]; pre-handoff >1 cm +0.0% [+0.0%, +0.0%]
- guards: both strict lower > -5 pp: VIOLATED; fell diff <= +2 pp: ok; pre-handoff >1 cm diff <= +2 pp: ok; protocol: ok
- V19c eligible again for the robustness checks: False
- descriptive, without the hold: v19c_n - v17b_n both kept -0.8% [-5.3%, +3.8%]

## Paired layouts (both kept averaged over repeats)

| comparison | first higher | equal | second higher |
|---|---|---|---|
| v17b_h - v17b_n | 66 | 137 | 53 |
| v19c_h - v19c_n | 65 | 145 | 46 |
| v19c_h - v17b_h | 65 | 134 | 57 |
| v19c_n - v17b_n | 62 | 129 | 65 |

