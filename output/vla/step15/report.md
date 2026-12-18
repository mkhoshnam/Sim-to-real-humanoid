#### Step 15 measured results (fresh seeds 9000-9005, sensor + camera noise, 384 episodes each)

| Condition | Success | Strict (no other object moved) | Placed, then lost | Fell (never placed) | Wrong object first | Lifted, not placed | Reached, not lifted | Not reached | Block | Cylinder |
|---|---|---|---|---|---|---|---|---|---|---|
| v7d4 | 138/384 (35.9%) | 113/384 (29.4%) | 23 | 6 | 16 | 80 | 49 | 72 | 43.8% | 28.1% |
| v7d2 | 166/384 (43.2%) | 139/384 (36.2%) | 21 | 4 | 11 | 77 | 48 | 57 | 51.6% | 34.9% |
| v5pre | 126/384 (32.8%) | 103/384 (26.8%) | 22 | 7 | 16 | 93 | 48 | 72 | 42.7% | 22.9% |
| v7d2at4 | 151/384 (39.3%) | 128/384 (33.3%) | 23 | 6 | 10 | 75 | 54 | 65 | 47.4% | 31.2% |

Outcome columns are mutually exclusive and sum to the episode count (evaluator order).

- v7d2 vs v7d4 (success, PRIMARY): 75 wins / 47 losses, z = 2.54, exact p = 0.0142
- v7d2 vs v7d4 (strict, PRIMARY): 62 wins / 36 losses, z = 2.63, exact p = 0.0112
- v7d2 vs v5pre (success): 77 wins / 37 losses, z = 3.75, exact p = 0.0002
- v7d2 vs v5pre (strict): 63 wins / 27 losses, z = 3.79, exact p = 0.0002
- v7d4 vs v5pre (success): 66 wins / 54 losses, z = 1.10, exact p = 0.3153
- v7d4 vs v5pre (strict): 54 wins / 44 losses, z = 1.01, exact p = 0.3634
- v7d2 vs v7d2at4 (success, delay effect, same 2-step plans): 59 wins / 44 losses, z = 1.48, exact p = 0.1674
- v7d2 vs v7d2at4 (strict, delay effect, same 2-step plans): 46 wins / 35 losses, z = 1.22, exact p = 0.2664
- v7d2at4 vs v7d4 (success, plan quality at equal delay): 56 wins / 43 losses, z = 1.31, exact p = 0.2276
- v7d2at4 vs v7d4 (strict, plan quality at equal delay): 46 wins / 31 losses, z = 1.71, exact p = 0.1100

Primary criterion (v7d2 vs v7d4, success, z >= 1.96): PASSED (z = 2.54).
