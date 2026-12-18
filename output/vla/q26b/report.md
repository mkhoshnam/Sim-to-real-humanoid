# Step 26b: timing corrections, matched comparison

Edge layout, seeds 10400-10403, 3 repeats per arm (GPU-balanced). Protocol: NOTES.md step26b.

## Timing audit (robot-side bookkeeping)

| arm | runs | drive steps before 1st decision (mean/env) | envs with any | drive steps w/o estimate since lock (mean/env) | releases w/o fresh estimate / releases | first expert step (median) |
|---|---|---|---|---|---|---|
| none_legacy | 12 | 0.06 | 21 | 2.96 | 747/768 | 0 |
| none_fixed | 12 | 0.00 | 0 | 0.28 | 18/768 | 7 |
|  | protocol check: PASS (pre-decision drive 0: True; stale releases 18 vs logged timeouts 18; turn ends {}) | release/abstain reasons {'fresh estimate': 750, 'released_stale': 18} | capture->decision steps {2: 177, 3: 189, 4: 183, 5: 219} | | | |
| look_legacy | 12 | 0.06 | 21 | 2.94 | 749/770 | 0 |
| look_fixed | 12 | 0.00 | 0 | 0.28 | 18/762 | 7 |
|  | protocol check: PASS (pre-decision drive 0: True; stale releases 18 vs logged timeouts 18; turn ends {'reached': 107}) | release/abstain reasons {'fresh estimate': 744, 'released_stale': 18, 'second view contradicts noun': 6} | capture->decision steps {2: 177, 3: 189, 4: 183, 5: 219} | | | |

## Outcomes (rates per request, mean over 3 repeats; 256 requests, 128 layouts)

| arm | kept per run | kept | both kept (layout) | wrong first lift | fell | other moved | time to success (median s) |
|---|---|---|---|---|---|---|---|
| none_legacy | [158, 174, 169] of 256 | 65.2% | 41.9% | 15.4% | 1.7% | 22.9% | 2.08 |
| none_fixed | [162, 161, 159] of 256 | 62.8% | 37.0% | 14.5% | 1.6% | 25.1% | 2.24 |
| look_legacy | [187, 185, 184] of 256 | 72.4% | 52.6% | 3.6% | 1.7% | 13.0% | 2.24 |
| look_fixed | [190, 176, 184] of 256 | 71.6% | 52.6% | 2.0% | 1.3% | 10.9% | 2.38 |

## Differences (95% layout bootstrap CI)

| comparison | kept | both kept | wrong first lift | adoption rule |
|---|---|---|---|---|
| none_fixed - none_legacy | -2.5% [-6.6%, +1.7%] | -4.9% [-11.2%, +1.0%] | -0.9% [-2.7%, +0.8%] | NOT ADOPTED (protocol pass, lower bound -6.6% vs -5 pp) |
| look_fixed - look_legacy | -0.8% [-4.9%, +3.4%] | +0.0% [-7.0%, +6.8%] | -1.7% [-3.3%, -0.4%] | ADOPT (protocol pass, lower bound -4.9% vs -5 pp) |
| look_legacy - none_legacy | +7.2% [+3.1%, +11.2%] | +10.7% [+4.2%, +17.2%] | -11.7% [-15.5%, -8.1%] |  |
| look_fixed - none_fixed | +8.9% [+5.1%, +12.6%] | +15.6% [+9.4%, +22.1%] | -12.5% [-16.1%, -9.1%] |  |

## Look mode details

- look_legacy: triggered 106/768 request-runs; kept 60; final phases {'act': 102, 'abstain': 4}.
- look_fixed: triggered 107/768 request-runs; kept 67; final phases {'act': 101, 'abstain': 6}.
- Open Step 25 question (requests never triggered in any look-legacy run, n=220): kept look-legacy 74.8% vs none-legacy 75.3%; requests better/worse 37/44 (sign test p=0.505); fully untriggered layouts 92: difference -1.8% [-5.3%, +1.4%].

