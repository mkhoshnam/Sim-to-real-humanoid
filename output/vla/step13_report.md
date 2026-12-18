#### Step 13 measured results

| Condition | End | Ever | Lost | Falls | Missed reach | Reached only | Lifted only | Wrong first |
|---|---|---|---|---|---|---|---|---|
| v5 async | 55/192 (28.6%) | 61 | 6 | 6 | 60 | 29 | 32 | 6 |
| v7 prefix | 71/192 (37.0%) | 79 | 8 | 3 | 50 | 17 | 39 | 4 |
| v7 async | 61/192 (31.8%) | 68 | 7 | 5 | 47 | 30 | 40 | 2 |
| v5 prefix | 67/192 (34.9%) | 74 | 7 | 5 | 46 | 33 | 33 | 1 |
| v7 sync | 95/192 (49.5%) | 105 | 10 | 1 | 20 | 24 | 40 | 2 |

Falls include every stage. The last four columns count mutually exclusive failures among episodes that never succeeded and did not fall.

- v7 prefix vs v5 async had 32 wins and 16 losses on discordant episodes (+8.3 points, z = 2.31, exact two-sided p = 0.0293).
- v7 prefix vs v7 async had 32 wins and 22 losses on discordant episodes (+5.2 points, z = 1.36, exact two-sided p = 0.2203).
- v7 prefix vs v5 prefix had 31 wins and 27 losses on discordant episodes (+2.1 points, z = 0.53, exact two-sided p = 0.694).
- v7 prefix vs v7 sync had 19 wins and 43 losses on discordant episodes (-12.5 points, z = -3.05, exact two-sided p = 0.003156).

The primary delayed comparison **passed** the Step 13 improvement criterion. The other comparisons are diagnostic. No automatic promotion or subsequent training.

Generated from the 15 validated result files on 2026-12-14T14:30+01:00.
