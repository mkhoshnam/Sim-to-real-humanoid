#### Step 14 measured closed-loop results

| Setting | End | Ever | Falls | Missed reach | Reached only | Lifted only | Wrong first | Success without other displacement | Mean delay ms | Δ command rad |
|---|---|---|---|---|---|---|---|---|---|---|
| d4 | 79/192 (41.1%) | 91 | 3 | 26 | 23 | 42 | 7 | 72 | 250.9 | 0.0530 |
| d3 | 85/192 (44.3%) | 92 | 1 | 35 | 25 | 34 | 5 | 71 | 224.9 | 0.0530 |
| d2 | 103/192 (53.6%) | 110 | 3 | 29 | 19 | 25 | 6 | 83 | 197.1 | 0.0530 |
| d1 | 90/192 (46.9%) | 98 | 1 | 44 | 20 | 27 | 2 | 76 | 160.0 | 0.0530 |
| stress4 | 72/192 (37.5%) | 82 | 4 | 39 | 25 | 37 | 5 | 62 | 364.3 | 0.0530 |
| stress2 | 79/192 (41.1%) | 89 | 3 | 41 | 25 | 28 | 6 | 69 | 325.1 | 0.0530 |

Delay is the mean simulated reply age after startup. Δ command is the mean of three seed-level 95th percentiles of the largest rate-limited joint target change per 20 ms tick. Other displacement means a distractor ended more than 3 cm from its start.

- d2 versus d4 had 40 wins and 16 losses, +12.5 points, paired z = 3.21, exact two-sided p = 0.001842.
- d3 versus d4 had 27 wins and 21 losses, +3.1 points, paired z = 0.87, exact two-sided p = 0.4709.
- d1 versus d4 had 40 wins and 29 losses, +5.7 points, paired z = 1.32, exact two-sided p = 0.2284.
- stress2 versus stress4 had 28 wins and 21 losses, +3.6 points, paired z = 1.00, exact two-sided p = 0.3916.

The primary d2 versus d4 comparison **passed** the improvement criterion. The other comparisons are diagnostic. No automatic promotion or training.

Validated 18 batches on 2026-12-14T17:01+01:00.
