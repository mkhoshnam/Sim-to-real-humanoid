# Step 30 Phase 3 · MuJoCo

Pooled success-ever. Pusher worlds also report success at end. D is the continuation control.
The gate uses unrounded differences on the original v17world seeds only.
Standing > +5 pp, blocks ≥ −3 pp, falls ≤ +2 pp. Review pushers separately.

## v17world · seeds 1–3

| Metric | v17b | V19c | V19d | C − base pp | D − base pp | C − D pp |
|---|---|---|---|---|---|---|
| success | 190/384 (49.48%) | 213/384 (55.47%) | 181/384 (47.14%) | +5.99 | -2.34 | +8.33 |
| fell | 10/384 (2.60%) | 6/384 (1.56%) | 1/384 (0.26%) | -1.04 | -2.34 | +1.30 |
| dropped_off_table | 91/384 (23.70%) | 77/384 (20.05%) | 92/384 (23.96%) | -3.65 | +0.26 | -3.91 |
| grasp_ever | 352/384 (91.67%) | 362/384 (94.27%) | 352/384 (91.67%) | +2.60 | +0.00 | +2.60 |
| succ_box | 146/232 (62.93%) | 159/232 (68.53%) | 134/232 (57.76%) | +5.60 | -5.17 | +10.78 |
| succ_cyl_standing | 39/122 (31.97%) | 47/122 (38.52%) | 36/122 (29.51%) | +6.56 | -2.46 | +9.02 |
| succ_cyl_lying | 5/30 (16.67%) | 7/30 (23.33%) | 11/30 (36.67%) | +6.67 | +20.00 | -13.33 |

- **v19c** PASS shape screen only
- **v19d** STOP at 800

- box C-only / D-only successes 53 / 28
- cyl_standing C-only / D-only successes 26 / 15
- cyl_lying C-only / D-only successes 2 / 6

## L4 · seeds 1–3

| Metric | v17b | V19c | V19d | C − base pp | D − base pp | C − D pp |
|---|---|---|---|---|---|---|
| success | 305/384 (79.43%) | 312/384 (81.25%) | 287/384 (74.74%) | +1.82 | -4.69 | +6.51 |
| fell | 8/384 (2.08%) | 3/384 (0.78%) | 5/384 (1.30%) | -1.30 | -0.78 | -0.52 |
| success_at_end | 281/384 (73.18%) | 292/384 (76.04%) | 272/384 (70.83%) | +2.86 | -2.34 | +5.21 |
| grasped | 367/384 (95.57%) | 373/384 (97.14%) | 365/384 (95.05%) | +1.56 | -0.52 | +2.08 |
| lifted | 333/384 (86.72%) | 335/384 (87.24%) | 317/384 (82.55%) | +0.52 | -4.17 | +4.69 |

## L0 · seeds 1–3

| Metric | v17b | V19c | V19d | C − base pp | D − base pp | C − D pp |
|---|---|---|---|---|---|---|
| success | 310/384 (80.73%) | 298/384 (77.60%) | 291/384 (75.78%) | -3.12 | -4.95 | +1.82 |
| fell | 8/384 (2.08%) | 6/384 (1.56%) | 5/384 (1.30%) | -0.52 | -0.78 | +0.26 |
| success_at_end | 282/384 (73.44%) | 280/384 (72.92%) | 277/384 (72.14%) | -0.52 | -1.30 | +0.78 |
| grasped | 371/384 (96.61%) | 372/384 (96.88%) | 370/384 (96.35%) | +0.26 | -0.26 | +0.52 |
| lifted | 335/384 (87.24%) | 331/384 (86.20%) | 315/384 (82.03%) | -1.04 | -5.21 | +4.17 |

## v17world · seeds 19301–19306

| Metric | v17b | V19c | V19d | C − base pp | D − base pp | C − D pp |
|---|---|---|---|---|---|---|
| success | 405/768 (52.73%) | 440/768 (57.29%) | 402/768 (52.34%) | +4.56 | -0.39 | +4.95 |
| fell | 16/768 (2.08%) | 22/768 (2.86%) | 12/768 (1.56%) | +0.78 | -0.52 | +1.30 |
| dropped_off_table | 155/768 (20.18%) | 137/768 (17.84%) | 139/768 (18.10%) | -2.34 | -2.08 | -0.26 |
| grasp_ever | 700/768 (91.15%) | 718/768 (93.49%) | 718/768 (93.49%) | +2.34 | +2.34 | +0.00 |
| succ_box | 314/495 (63.43%) | 335/495 (67.68%) | 309/495 (62.42%) | +4.24 | -1.01 | +5.25 |
| succ_cyl_standing | 81/223 (36.32%) | 96/223 (43.05%) | 77/223 (34.53%) | +6.73 | -1.79 | +8.52 |
| succ_cyl_lying | 10/50 (20.00%) | 9/50 (18.00%) | 16/50 (32.00%) | -2.00 | +12.00 | -14.00 |

Independent diagnostic only. This table cannot reverse a failed screen.

- box C-only / D-only successes 96 / 70
- cyl_standing C-only / D-only successes 52 / 33
- cyl_lying C-only / D-only successes 5 / 12

Stop for review. No automatic promotion, export, or Isaac run.
