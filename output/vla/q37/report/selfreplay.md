# Step 37 (exploratory): self-replay effect in balanced replay

Stable finish %, pooled over seeds 9+10 and four objects (equal weight). 'own' = the engine replays its own base commands; 'other' = it replays the other engine's.

| policy | engine | full base r1 (the source) | source | base | o07 | c13 | slow |
|---|---|---|---|---|---|---|---|
| v17b | mj | 38.1 | M (own) | 34.1 | 31.4 | 29.0 | 0.6 |
| v17b | mj | 38.1 | I (other) | 15.3 | 15.7 | 16.7 | 1.4 |
| v17b | is | 47.7 | M (other) | 17.6 | 15.1 | 15.8 | 0.4 |
| v17b | is | 47.7 | I (own) | 47.4 | 33.7 | 34.5 | 0.3 |
| v19c | mj | 40.2 | M (own) | 34.6 | 32.9 | 31.1 | 0.5 |
| v19c | mj | 40.2 | I (other) | 18.9 | 19.9 | 20.6 | 1.1 |
| v19c | is | 46.5 | M (other) | 18.5 | 18.7 | 16.9 | 0.4 |
| v19c | is | 46.5 | I (own) | 45.9 | 34.2 | 34.1 | 1.3 |

Change minus base under replay, by source (pp):

| policy | engine | source | o07 − base | c13 − base | c13 − o07 |
|---|---|---|---|---|---|
| v17b | mj | M (own) | -2.6 | -5.1 | -2.4 |
| v17b | mj | I (other) | +0.4 | +1.4 | +1.0 |
| v17b | is | M (other) | -2.4 | -1.8 | +0.7 |
| v17b | is | I (own) | -13.7 | -12.9 | +0.8 |
| v19c | mj | M (own) | -1.7 | -3.5 | -1.9 |
| v19c | mj | I (other) | +1.0 | +1.7 | +0.7 |
| v19c | is | M (other) | +0.2 | -1.6 | -1.8 |
| v19c | is | I (own) | -11.7 | -11.8 | -0.1 |

Reading: a contrast against base is inflated in the engine's own-source replay (base is reproduced, the change is not). The inflation is larger in Isaac (exact self-replay) than in MuJoCo, so it does not cancel in the balanced C(replay). c13 − o07 contains no base arm and is free of this effect; slow replays are at the floor (~1%).

