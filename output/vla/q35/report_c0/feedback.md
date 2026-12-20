# Step 35C prep: how the closed-loop policy recovers from the closing rate (exploratory)

35A closed loop (seed 4) vs 35B open-loop replay of the engine's own base commands (MuJoCo replays M, Isaac replays I). Pooled over 4 objects x 2 runs (1024 episodes per cell). Attempt = rising edge of the raw grip command that stays closing >= 10 steps; the sustained lift is credited to the last attempt that started before it. `scripts/vla/q24/analyze_q35c_fb.py`.

| loop | engine | rate | sustained lift % | by attempt 1 | by 2 | by 3 | later | P(att 1) | P(att 2 \| att 1 failed) | P(att 3 \| 1-2 failed) | attempts in failures | median time to lift s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| closed | mj | c07 | 73.6 | 43.7 | 60.5 | 67.7 | 6.0 | 44 (100%) | 32 (54%) | 23 (31%) | 3.8 | 1.58 |
| closed | mj | base | 73.2 | 47.1 | 63.3 | 68.4 | 4.9 | 47 (100%) | 33 (50%) | 19 (26%) | 3.4 | 1.36 |
| closed | mj | c13 | 67.3 | 41.7 | 57.5 | 63.0 | 4.3 | 42 (100%) | 29 (55%) | 18 (30%) | 3.4 | 1.32 |
| closed | is | c07 | 60.3 | 39.5 | 47.8 | 52.6 | 7.6 | 40 (100%) | 15 (56%) | 12 (39%) | 4.9 | 1.54 |
| closed | is | base | 69.8 | 50.7 | 57.3 | 62.1 | 7.7 | 51 (100%) | 14 (46%) | 14 (35%) | 4.8 | 1.26 |
| closed | is | c13 | 71.9 | 52.1 | 60.4 | 65.5 | 6.3 | 52 (100%) | 19 (45%) | 17 (30%) | 3.8 | 1.20 |
| open | mj | c07 | 29.9 | 23.5 | 28.6 | 29.7 | 0.2 | 24 (100%) | 7 (68%) | 3 (41%) | 3.1 | 1.24 |
| open | mj | base | 60.9 | 46.2 | 58.3 | 60.3 | 0.7 | 46 (100%) | 24 (51%) | 7 (26%) | 3.4 | 1.24 |
| open | mj | c13 | 55.2 | 46.6 | 53.6 | 54.9 | 0.3 | 47 (100%) | 15 (48%) | 5 (26%) | 3.2 | 1.18 |
| open | is | c07 | 25.0 | 23.0 | 24.0 | 24.6 | 0.4 | 23 (99%) | 2 (65%) | 1 (41%) | 3.3 | 1.18 |
| open | is | base | 69.9 | 51.8 | 57.8 | 62.1 | 7.8 | 52 (100%) | 13 (45%) | 13 (34%) | 4.4 | 1.24 |
| open | is | c13 | 59.4 | 51.6 | 56.1 | 57.6 | 1.8 | 52 (100%) | 11 (43%) | 5 (29%) | 3.7 | 1.14 |
