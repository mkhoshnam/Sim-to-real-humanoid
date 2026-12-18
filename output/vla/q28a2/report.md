# Step 28A2: corrected controls (confidence rule, q28 always-act baseline)

Edge layout, fresh seeds 10900-10907 (complete: 8), timing q28, 3 repeats per arm. Protocol: NOTES.md step28a2.

Displacement fields missing in 60 of 168 runs (logging bug); disturbance and clean metrics use the remaining runs (nan-aware means; layouts with no recorded repeat are dropped from those comparisons).

## Protocol checks

| arm | runs | drive before 1st decision | releases w/o fresh estimate | turn/dwell ends | release/abstain reasons | rule | check |
|---|---|---|---|---|---|---|---|
| look_raise | 24 | 0 | 0 | {'reached': 280} | {'fresh estimate': 1482, 'timeout_no_estimate': 27, 'second view contradicts noun': 24, 'no fresh estimate after second view': 3} | {'legacy': 24} | PASS |
| look_raise_abs | 24 | 0 | 0 | {'reached': 421} | {'fresh estimate': 1485, 'second view contradicts noun': 39, 'no fresh estimate after second view': 6, 'timeout_no_estimate': 6} | {'abs': 24} | PASS |
| hold | 24 | 0 | 0 | {'dwell_done': 1536} | {'fresh estimate': 1191, 'second view contradicts noun': 308, 'no fresh estimate after second view': 37} | {'legacy': 24} | PASS |
| hold_rank | 24 | 0 | 0 | {'dwell_done': 1536} | {'fresh estimate': 1278, 'second view contradicts noun': 204, 'no fresh estimate after second view': 54} | {'rank': 24} | PASS |
| always | 24 | 0 | 0 | {'reached': 1536} | {'fresh estimate': 1490, 'second view contradicts noun': 46} | {'legacy': 24} | PASS |
| always_rank | 24 | 0 | 0 | {'reached': 1536} | {'fresh estimate': 1536} | {'rank': 24} | PASS |
| none | 24 | 0 | 0 | {} | {'fresh estimate': 1509, 'timeout_no_estimate': 27} | {'legacy': 24} | PASS |

## Outcomes (512 requests, 256 layouts; triggered = look_raise found no defensible first-view target in >= 2 of 3 repeats: 18.4% of requests)

| arm | both kept | both strict | both clean | kept | kept, triggered | kept, untriggered | abstained | abstained, untriggered | wrong first lift | other moved | fell | pre-handoff >1 cm | >3 cm | observe s | handoff s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look_raise | **53.0%** | 49.5% | 48.8% | 72.3% | 66.7% | 73.6% | 3.5% | 2.2% | 1.9% | 9.6% | 1.7% | 0.8% | 0.0% | 0.33 | 0.14 |
| look_raise_abs | **55.3%** | 51.7% | 49.0% | 73.2% | 69.1% | 74.2% | 3.3% | 1.8% | 1.6% | 10.2% | 0.7% | 1.0% | 0.3% | 0.49 | 0.14 |
| hold | **33.1%** | 31.4% | 30.4% | 58.0% | 13.1% | 68.1% | 22.5% | 9.1% | 0.7% | 8.3% | 1.1% | 1.6% | 0.5% | 1.16 | 1.38 |
| hold_rank | **39.6%** | 37.4% | 35.9% | 62.2% | 19.5% | 71.8% | 16.8% | 3.8% | 1.8% | 9.6% | 0.6% | 1.6% | 0.5% | 1.16 | 1.38 |
| always | **48.7%** | 41.9% | 41.5% | 69.1% | 57.4% | 71.7% | 3.0% | 1.7% | 1.6% | 16.6% | 0.7% | 17.2% | 12.2% | 1.15 | 1.38 |
| always_rank | **49.0%** | 42.8% | 43.2% | 69.6% | 59.6% | 71.9% | 0.0% | 0.0% | 2.4% | 16.7% | 1.0% | 15.9% | 10.9% | 1.15 | 1.38 |
| none | **34.1%** | 31.0% | 31.5% | 59.4% | 3.2% | 72.0% | 1.8% | 2.2% | 16.8% | 27.5% | 1.1% | 0.6% | 0.0% | 0.00 | 0.12 |

## V1 / B1 (both kept, Holm over two)

| test | comparison | both kept | both strict | kept | kept, triggered | kept, untriggered | both kept, layouts without a trigger | verdict |
|---|---|---|---|---|---|---|---|---|
| V1 | always_rank - hold_rank | +9.4% [+3.5%, +15.2%] | +5.5% [-0.5%, +11.6%] | +7.4% [+3.6%, +11.2%] | +40.1% [+30.1%, +50.0%] | +0.1% [-3.7%, +3.9%] | -1.6% [-8.3%, +5.3%] | first better (p=0.0016, Holm 0.0500) |
| B1 | look_raise - none | +18.9% [+14.2%, +23.6%] | +18.5% [+13.9%, +23.3%] | +13.0% [+10.0%, +15.9%] | +63.5% [+54.6%, +72.0%] | +1.6% [-0.7%, +3.9%] | +2.6% [-1.0%, +6.3%] | first better (p=0.0000, Holm 0.0250) |

## C1: consistent absolute confidence rule (pre-registered adoption rule)

- look_raise_abs - look_raise both kept +2.3% [-1.7%, +6.2%]; both clean +0.2% [-5.0%, +5.4%]; kept +0.9% [-1.7%, +3.5%]; wrong first lift -0.3% [-1.0%, +0.5%]; abstained -0.2% [-1.6%, +1.2%]; triggered 27.4% vs 18.2%
- verdict: ADOPT abs (point >= 0: True; lower -1.7% > -5 pp: True)

## Descriptive

| comparison | both kept | kept, triggered | kept, untriggered | abstained, untriggered |
|---|---|---|---|---|
| always - hold | +15.6% [+9.6%, +21.5%] | +44.3% [+34.0%, +54.3%] | +3.6% [-0.7%, +7.8%] | -7.4% [-10.4%, -4.6%] |
| always_rank - always | +0.3% [-3.4%, +4.2%] | +2.1% [-3.5%, +7.8%] | +0.2% [-2.4%, +2.8%] | -1.7% [-3.0%, -0.6%] |
| hold_rank - hold | +6.5% [+3.0%, +10.0%] | +6.4% [+2.1%, +11.3%] | +3.7% [+0.9%, +6.5%] | -5.3% [-7.4%, -3.1%] |
| look_raise - always | +4.3% [-1.4%, +10.0%] | +9.2% [+0.7%, +17.7%] | +1.9% [-2.0%, +5.8%] | +0.5% [-1.2%, +2.2%] |
| always - none | +14.6% [+8.9%, +20.4%] | +54.3% [+44.7%, +63.1%] | -0.3% [-4.2%, +3.7%] | -0.5% [-2.2%, +1.2%] |
| hold_rank - none | +5.5% [+1.0%, +9.9%] | +16.3% [+9.2%, +23.8%] | -0.2% [-3.7%, +3.1%] | +1.7% [+0.5%, +2.9%] |

## Image-edge contact of the chosen candidate (rows: final decision of the view)

| arm | view | decision | n | chosen touches the edge | other touches the edge |
|---|---|---|---|---|---|
| hold | first | accepted | 1536 | 14.6% | 12.1% |
| hold | second | accepted | 1191 | 17.9% | 23.7% |
| hold | second | abstain | 345 | 20.9% | 0.9% |
| always | first | accepted | 1536 | 14.6% | 12.1% |
| always | second | accepted | 1490 | 3.6% | 5.0% |
| always | second | abstain | 46 | 6.5% | 6.5% |
| hold_rank | first | accepted | 1536 | 14.6% | 12.1% |
| hold_rank | second | accepted | 1278 | 20.2% | 22.2% |
| hold_rank | second | abstain | 258 | 10.5% | 0.0% |
| always_rank | first | accepted | 1536 | 14.6% | 12.1% |
| always_rank | second | accepted | 1536 | 3.7% | 5.1% |
| look_raise | first | accepted | 1256 | 17.9% | 14.8% |
| look_raise | first | trigger | 280 | 0.0% | 0.0% |
| look_raise | second | accepted | 253 | 0.0% | 9.5% |
| look_raise | second | abstain | 27 | 0.0% | 11.1% |

