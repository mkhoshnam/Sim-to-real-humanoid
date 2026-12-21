# Budget curve: how many episodes does a two-engine decision need? (offline, exploratory)

Design: NOTES.md #budget-dec21 and the docstring of scripts/vla/q24/analyze_q38_budget.py. Stable finish. 600 random pilots per seed, allocation and budget. Normal-approximation flags with layout-clustered SEs.

Cost from lane logs (median full job / 128): MuJoCo 0.54 s, Isaac 3.33 s per episode (ratio 6.2; 200 / 200 jobs). Two lanes share each GPU.

## Family A: v17b base / o07 / c13, leave one of six seeds out

Reference (other five seeds; mean over the six held-out choices), pp:

| contrast | E MuJoCo | E Isaac | C | SE of C | flagged in references |
|---|---|---|---|---|---|
| c13-o07 | -2.26 | +6.35 | -8.61 | 1.13 | 6/6 |
| c13-base | -1.46 | +3.54 | -5.00 | 1.09 | 6/6 |
| o07-base | +0.79 | -2.82 | +3.61 | 0.93 | 6/6 |

Fixed choice, larger shortfall to each engine's best in the reference (pp): base 3.54, o07 6.35, c13 2.26.

### symmetric (same n in both engines)

| n per setting per engine | lane-min for 3 settings | both engine signs right, c13−o07 / c13−base / o07−base | flags c13−o07 | flag agrees with reference (mean of 3) | worst loss pp: MJ-best / IS-best / mean-best / minimax |
|---|---|---|---|---|---|
| 32 | 6 | 36% / 29% / 24% | 10% | 8% | 4.35 / 3.41 / 3.72 / 3.74 |
| 64 | 12 | 47% / 35% / 31% | 16% | 11% | 4.46 / 3.15 / 3.62 / 3.63 |
| 128 | 25 | 58% / 44% / 38% | 24% | 15% | 4.61 / 2.86 / 3.44 / 3.45 |
| 256 | 50 | 70% / 54% / 47% | 42% | 24% | 4.84 / 2.60 / 3.23 / 3.24 |
| 512 | 99 | 80% / 64% / 59% | 67% | 37% | 5.06 / 2.43 / 3.06 / 3.09 |
| 1024 | 198 | 79% / 68% / 82% | 98% | 60% | 5.26 / 2.32 / 2.95 / 2.99 |

### MuJoCo-heavy (MuJoCo 1024, Isaac n)

| n per setting per engine | lane-min for 3 settings | both engine signs right, c13−o07 / c13−base / o07−base | flags c13−o07 | flag agrees with reference (mean of 3) | worst loss pp: MJ-best / IS-best / mean-best / minimax |
|---|---|---|---|---|---|
| 32 | 33 | 54% / 41% / 47% | 16% | 11% | 5.26 / 3.41 / 3.59 / 3.63 |
| 64 | 38 | 62% / 47% / 54% | 23% | 15% | 5.26 / 3.15 / 3.42 / 3.47 |
| 128 | 49 | 69% / 52% / 61% | 37% | 21% | 5.26 / 2.86 / 3.25 / 3.28 |
| 256 | 70 | 75% / 58% / 70% | 58% | 32% | 5.26 / 2.60 / 3.07 / 3.12 |
| 512 | 113 | 78% / 63% / 78% | 78% | 43% | 5.26 / 2.43 / 2.99 / 3.04 |
| 1024 | 198 | 79% / 68% / 82% | 98% | 60% | 5.26 / 2.32 / 2.95 / 2.99 |

Step 37 used 2,048 episodes per setting per engine (two seeds); one seed holds 1,536 (seeds 5–8) or 1,024 (9–10), so 1,024 is the largest pilot here.

## Family B: Step 37's eight items, pilot from one seed, reference = the other seed

Split-half ceiling (pilot = the whole seed, 1,024 episodes): pilot seed 9: flags agree 5/8 (pilot flags 3, reference flags 2, reference flips 1); pilot seed 10: flags agree 5/8 (pilot flags 2, reference flags 3, reference flips 3).

| n per setting per engine | lane-min per setting (both engines) | flag agreement of 8 (pilot seed 9 / 10) | both engine signs right of 8 | reference flips caught |
|---|---|---|---|---|
| 32 | 2 | 5.7 / 4.8 | 1.8 / 1.9 | 0.06/1 / 0.23/3 |
| 64 | 4 | 5.8 / 4.8 | 1.8 / 2.2 | 0.06/1 / 0.20/3 |
| 128 | 8 | 5.9 / 4.8 | 1.9 / 2.7 | 0.04/1 / 0.23/3 |
| 256 | 17 | 6.0 / 4.8 | 2.1 / 3.2 | 0.03/1 / 0.36/3 |
| 512 | 33 | 6.1 / 4.8 | 2.3 / 3.8 | 0.01/1 / 0.52/3 |
| 1024 | 66 | 5.0 / 5.0 | 4.0 / 4.0 | 0.00/1 / 1.00/3 |

## Closed form (normal approximation, 80% power, two-sided 5%)

Clustered variance per episode of the paired C contrast, family A mean: 0.750 (SD 0.87). Episodes per setting per engine needed to detect a cross-engine difference of size Δ:

| Δ (pp) | n per setting per engine | lane-min for a two-setting comparison |
|---|---|---|
| 3 | 6542 | 844 |
| 5 | 2356 | 304 |
| 8 | 920 | 119 |
| 10 | 589 | 76 |

Caveats: one task, two related policies, one decision family in A; overlapping references across held-out seeds; normal-approximation flags; costs at the observed two-lanes-per-GPU utilisation.

