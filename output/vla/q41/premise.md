# Premise test: command-predicted encoder readings (frozen v17b, recorded runs only, first 3 s)

## Identical commands (Step 35B): is the command-only prediction good, and how large is the simulator band?

| channel | mean abs MJ-IS reading difference | mean abs innovation (MJ and IS vs prediction) | band (90th percentile of MJ-IS innovation difference, mean over joints) | band used: MuJoCo only (90th percentile of MuJoCo innovation) |
|---|---|---|---|---|
| finger position | 0.0332 | 0.0295 | 0.0784 | 0.0623 |
| finger velocity | 0.5365 | 0.3305 | 1.2470 | 0.8086 |
| arm position | 0.0198 | 0.0237 | 0.0387 | 0.0477 |
| arm velocity | 0.3978 | 0.3419 | 0.7378 | 0.7667 |

## Closed loop (Step 40 v17b base, MuJoCo-only band): share of ticks where at least one joint of the group leaves its band

| engine | channel | finger touching | hand free, object near or far | ratio |
|---|---|---|---|---|
| mj | finger position | 67% | 17% | 3.8 |
| mj | finger velocity | 58% | 23% | 2.5 |
| mj | arm position | 54% | 53% | 1.0 |
| mj | arm velocity | 63% | 57% | 1.1 |
| is | finger position | 92% | 41% | 2.3 |
| is | finger velocity | 75% | 40% | 1.9 |
| is | arm position | 76% | 81% | 0.9 |
| is | arm velocity | 76% | 77% | 1.0 |
