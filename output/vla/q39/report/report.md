# Step 39: grip and arm-speed decisions in v17b and its frozen ancestors; decision procedures

Registered protocol: output/vla/q39/protocol.md. Policies v17b, v15, v13; seeds 11, 12; 3 runs; 4 objects; stable finish; pp; 95% paired layout bootstrap, seed-stratified, 10000 draws.

Validity: missing traces 0; command lines not matching their setting 0.

## v17b

| setting | MuJoCo % | Isaac % |
|---|---|---|
| base | 38.5 | 46.9 |
| o07 | 40.7 | 44.8 |
| c13 | 37.2 | 50.9 |
| slow | 40.7 | 51.0 |
| fast | 32.6 | 35.4 |

| contrast | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|
| c13 − o07 | -3.5 [-5.9, -1.1] | +6.1 [+3.6, +8.6] | -9.6 [-12.7, -6.5] * | s11 -9.4, s12 -9.8 |
| o07 − base | +2.2 [+0.4, +4.0] | -2.1 [-4.0, -0.2] | +4.3 [+1.8, +6.8] * | s11 +4.6, s12 +4.0 |
| c13 − base | -1.3 [-3.5, +1.0] | +4.0 [+1.8, +6.2] | -5.3 [-8.4, -2.3] * | s11 -4.9, s12 -5.7 |
| slow − base | +2.2 [-0.6, +4.9] | +4.2 [+1.3, +6.9] | -2.0 [-5.8, +1.9] | s11 -0.8, s12 -3.2 |
| fast − base | -5.8 [-8.3, -3.4] | -11.4 [-14.0, -8.9] | +5.6 [+2.2, +9.0] * | s11 +5.5, s12 +5.7 |
| fast − slow | -8.0 [-10.9, -5.1] | -15.6 [-18.8, -12.3] | +7.6 [+3.4, +11.7] * | s11 +6.2, s12 +8.9 |

(* flagged: |C| ≥ 3 pp, interval excludes 0)

## v15

| setting | MuJoCo % | Isaac % |
|---|---|---|
| base | 39.5 | 42.5 |
| o07 | 41.2 | 41.5 |
| c13 | 37.1 | 43.9 |
| slow | 38.0 | 45.9 |
| fast | 31.6 | 35.1 |

| contrast | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|
| c13 − o07 | -4.1 [-6.6, -1.7] | +2.4 [-0.0, +4.8] | -6.5 [-10.0, -3.0] * | s11 -4.3, s12 -8.7 |
| o07 − base | +1.7 [-0.3, +3.7] | -1.0 [-3.0, +0.8] | +2.8 [-0.1, +5.6] | s11 +2.7, s12 +2.8 |
| c13 − base | -2.4 [-4.9, +0.0] | +1.4 [-1.1, +3.8] | -3.7 [-7.3, -0.3] * | s11 -1.6, s12 -5.9 |
| slow − base | -1.6 [-4.3, +1.1] | +3.4 [+0.5, +6.2] | -4.9 [-8.7, -1.2] * | s11 -1.8, s12 -8.1 |
| fast − base | -7.9 [-10.8, -5.0] | -7.4 [-10.0, -4.8] | -0.5 [-4.2, +3.1] | s11 +0.8, s12 -1.8 |
| fast − slow | -6.3 [-9.5, -3.2] | -10.7 [-13.8, -7.6] | +4.4 [+0.4, +8.5] * | s11 +2.5, s12 +6.2 |

(* flagged: |C| ≥ 3 pp, interval excludes 0)

## v13

| setting | MuJoCo % | Isaac % |
|---|---|---|
| base | 42.1 | 44.0 |
| o07 | 43.6 | 42.1 |
| c13 | 40.8 | 45.3 |
| slow | 40.3 | 43.3 |
| fast | 36.8 | 37.7 |

| contrast | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|
| c13 − o07 | -2.8 [-5.4, -0.2] | +3.2 [+0.8, +5.8] | -6.0 [-9.5, -2.5] * | s11 -6.4, s12 -5.7 |
| o07 − base | +1.5 [-0.7, +3.6] | -1.9 [-3.8, +0.1] | +3.4 [+0.5, +6.2] * | s11 +4.4, s12 +2.3 |
| c13 − base | -1.3 [-3.9, +1.3] | +1.4 [-0.9, +3.7] | -2.7 [-6.1, +0.8] | s11 -2.0, s12 -3.4 |
| slow − base | -1.8 [-4.4, +0.8] | -0.7 [-3.4, +2.0] | -1.1 [-4.7, +2.4] | s11 -0.1, s12 -2.1 |
| fast − base | -5.3 [-8.0, -2.6] | -6.3 [-9.0, -3.5] | +1.0 [-2.8, +4.8] | s11 +0.6, s12 +1.4 |
| fast − slow | -3.5 [-6.3, -0.6] | -5.6 [-8.9, -2.2] | +2.1 [-1.7, +5.9] | s11 +0.7, s12 +3.5 |

(* flagged: |C| ≥ 3 pp, interval excludes 0)

## Registered tests

- H1_v17b: C -9.6 [-12.7, -6.5]; pass True
- H2_v15: C -6.5 [-10.0, -3.0]; pass True; same_sign_as_v17b True
- H2_v13: C -6.0 [-9.5, -2.5]; pass True; same_sign_as_v17b True
- H3_v17b: C_slow -2.0 [-5.8, +1.9]; C_fast +5.6 [+2.2, +9.0]; flagged 1
- H3_v15: C_slow -4.9 [-8.7, -1.2]; C_fast -0.5 [-4.2, +3.1]; flagged 1
- H3_v13: C_slow -1.1 [-4.7, +2.4]; C_fast +1.0 [-2.8, +4.8]; flagged 0
- kill: triggered False; flags_outside_v17b 3

## Decision procedures (protocol §5; two-fold cross-fitting; loss = larger shortfall to each engine's best on the evaluation seed)

| policy | family | select → evaluate | base | prior | mj_only | is_only | both_full | adaptive |
|---|---|---|---|---|---|---|---|---|
| v17b | F1 | 11 → 12 | 2.80 (base) | 4.23 (c13) | 5.53 (o07) | 4.23 (c13) | 4.23 (c13) | 3.29 (base 66%/c13 34%) |
| v17b | F1 | 12 → 11 | 5.27 (base) | 2.73 (c13) | 6.71 (o07) | 2.73 (c13) | 5.27 (base) | 5.26 (base 100%/c13 0%) |
| v17b | F2 | 11 → 12 | 3.71 (base) | 0.00 (slow) | 0.00 (slow) | 0.00 (slow) | 0.00 (slow) | 0.00 (slow 100%) |
| v17b | F2 | 12 → 11 | 4.62 (base) | 0.00 (slow) | 0.00 (slow) | 0.00 (slow) | 0.00 (slow) | 0.21 (base 4%/slow 96%) |
| v15 | F1 | 11 → 12 | 2.47 (base) | 6.64 (c13) | 2.08 (o07) | 6.64 (c13) | 2.47 (base) | 2.47 (base 100%) |
| v15 | F1 | 12 → 11 | 0.98 (base) | 1.56 (c13) | 2.73 (o07) | 1.56 (c13) | 2.73 (o07) | 1.15 (base 90%/o07 10%) |
| v15 | F2 | 11 → 12 | 6.05 (base) | 2.02 (slow) | 6.05 (base) | 2.02 (slow) | 6.05 (base) | 5.97 (base 98%/slow 2%) |
| v15 | F2 | 12 → 11 | 0.65 (base) | 1.11 (slow) | 0.65 (base) | 1.11 (slow) | 1.11 (slow) | 1.09 (base 4%/slow 96%) |
| v13 | F1 | 11 → 12 | 1.76 (base) | 2.15 (c13) | 3.52 (o07) | 2.15 (c13) | 1.76 (base) | 1.78 (base 99%/o07 1%) |
| v13 | F1 | 12 → 11 | 2.47 (base) | 3.45 (c13) | 2.93 (o07) | 3.45 (c13) | 2.47 (base) | 2.49 (base 98%/c13 2%) |
| v13 | F2 | 11 → 12 | 0.00 (base) | 2.67 (slow) | 0.00 (base) | 0.00 (base) | 0.00 (base) | 0.00 (base 100%) |
| v13 | F2 | 12 → 11 | 0.00 (base) | 0.98 (slow) | 0.00 (base) | 0.00 (base) | 0.00 (base) | 0.00 (base 100%) |

| procedure | mean loss pp | harmful adoptions (share) | missed improvements (share) | lane-min per problem |
|---|---|---|---|---|
| base | 2.57 | 0.00 | 0.08 | 0 |
| prior | 2.29 | 0.33 | 0.00 | 0 |
| mj_only | 2.52 | 0.08 | 0.00 | 41 |
| is_only | 1.99 | 0.25 | 0.00 | 256 |
| both_full | 2.18 | 0.08 | 0.00 | 297 |
| adaptive | 1.98 | 0.03 | 0.00 | 205 |

adaptive escalated in 0.78 of selections.

Verdict rule (a) loss within 0.5 pp of both_full, (b) cost ≤ 60% of both_full, (c) harmful adoptions ≤ both_full, (d) loss ≤ prior + 0.5 pp: a_loss_within_0p5 True, b_cost_le_60pct False, c_harmful_le True, d_vs_prior True, useful False.

