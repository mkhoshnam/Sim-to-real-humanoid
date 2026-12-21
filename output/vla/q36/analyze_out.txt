# Step 36: does balanced replay miss the actual 35A2 decision (c13 vs o07)?

Registered protocol: output/vla/q36/protocol.md (SHA-256 in NOTES.md #step36). Seeds 7 and 8, four objects. pp; 95% paired bootstrap over layouts, seed-stratified, 10,000 draws.

Missing traces: 0. Largest commanded hand-target difference between engines (replay: whole episode; on: before the switch): 0.0 rad.

Rate check (largest closing / opening step of the hand target, fraction of range; cyl46x70, seed 7, first run):

- full/is/None/base: 0.050 / 0.050
- full/is/None/c13: 0.065 / 0.050
- full/is/None/o07: 0.050 / 0.035
- full/mj/None/base: 0.050 / 0.050
- full/mj/None/c13: 0.065 / 0.050
- full/mj/None/o07: 0.050 / 0.035
- on/is/I/base: 0.050 / 0.050
- on/is/I/c13: 0.065 / 0.050
- on/is/I/o07: 0.050 / 0.035
- on/is/M/base: 0.050 / 0.050
- on/is/M/c13: 0.065 / 0.050
- on/is/M/o07: 0.050 / 0.035
- on/mj/I/base: 0.050 / 0.050
- on/mj/I/c13: 0.065 / 0.050
- on/mj/I/o07: 0.050 / 0.035
- on/mj/M/base: 0.050 / 0.050
- on/mj/M/c13: 0.065 / 0.050
- on/mj/M/o07: 0.050 / 0.035
- replay/is/I/base: 0.050 / 0.050
- replay/is/I/c13: 0.065 / 0.050
- replay/is/I/o07: 0.050 / 0.035
- replay/is/M/base: 0.050 / 0.050
- replay/is/M/c13: 0.065 / 0.050
- replay/is/M/o07: 0.050 / 0.035
- replay/mj/I/base: 0.050 / 0.050
- replay/mj/I/c13: 0.065 / 0.050
- replay/mj/I/o07: 0.050 / 0.035
- replay/mj/M/base: 0.050 / 0.050
- replay/mj/M/c13: 0.065 / 0.050
- replay/mj/M/o07: 0.050 / 0.035

## stable

Rates % (MJ / IS), pooled over seeds, objects and sources:

| mode | base | o07 | c13 |
|---|---|---|---|
| full | 38.4 / 44.3 | 39.0 / 42.3 | 35.9 / 49.4 |
| replay | 23.9 / 29.9 | 22.5 / 23.1 | 21.5 / 23.8 |
| on | 38.0 / 41.7 | 40.4 / 38.7 | 36.9 / 46.6 |

c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:

| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |
|---|---|---|---|---|---|
| full | -3.1 [-5.7, -0.6] | +7.2 [+4.6, +9.8] | -10.3 [-13.9, -6.8] | o07 | c13 |
| replay | -1.0 [-2.3, +0.3] | +0.7 [-1.1, +2.4] | -1.7 [-3.7, +0.4] | o07 | c13 |
| on | -3.5 [-6.0, -1.0] | +8.0 [+5.6, +10.4] | -11.4 [-14.7, -8.2] | o07 | c13 |

D_rep = C_dec(full) - C_dec(replay): -8.6 [-12.6, -4.6]; D_on = C_dec(on) - C_dec(replay): -9.8 [-13.5, -6.1]; C_dec(on) - C_dec(full): -1.1 [-5.4, +3.2]

Per source (replay, on), C_dec:

| mode | source M | source I |
|---|---|---|
| replay | -4.2 [-7.1, -1.2] | +0.8 [-2.0, +3.6] |
| on | -15.1 [-19.5, -10.9] | -7.7 [-12.5, -3.0] |

Per seed, C_dec (point): s7: full -12.4, replay -1.9, on -12.0; s8: full -8.1, replay -1.4, on -10.8

Per object, C_dec:

| object | full | replay | on |
|---|---|---|---|
| cyl46x70 | -11.3 [-17.4, -5.3] | +1.4 [-2.1, +4.8] | -11.7 [-18.6, -5.1] |
| cyl46x58 | -8.7 [-14.2, -3.4] | -2.3 [-5.0, +0.4] | -14.6 [-20.9, -8.6] |
| cyl54x58 | -15.0 [-22.5, -7.7] | -0.2 [-5.0, +4.4] | -13.5 [-20.3, -6.6] |
| box46x46x70 | -6.1 [-12.5, +0.1] | -5.5 [-10.8, -0.2] | -5.9 [-12.1, +0.4] |

Decomposition of C_dec into (c13 - base) and (o07 - base) engine differences:

| mode | c13 - base | o07 - base | c13 - o07 |
|---|---|---|---|
| full | -7.7 [-11.2, -4.4] | +2.6 [-0.3, +5.5] | -10.3 [-13.9, -6.8] |
| replay | +3.7 [+1.8, +5.6] | +5.4 [+3.4, +7.4] | -1.7 [-3.7, +0.4] |
| on | -6.0 [-9.3, -2.6] | +5.4 [+2.6, +8.3] | -11.4 [-14.7, -8.2] |

Replay equivalence within +-3 pp (whole 95% CI of C_dec(replay) inside): no.

## lift_hold

Rates % (MJ / IS), pooled over seeds, objects and sources:

| mode | base | o07 | c13 |
|---|---|---|---|
| full | 72.4 / 70.0 | 72.3 / 68.2 | 67.2 / 72.5 |
| replay | 54.9 / 55.5 | 52.7 / 49.7 | 55.3 / 51.2 |
| on | 72.0 / 66.6 | 70.5 / 63.2 | 67.4 / 70.6 |

c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:

| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |
|---|---|---|---|---|---|
| full | -5.2 [-7.9, -2.4] | +4.3 [+1.8, +6.8] | -9.5 [-13.1, -5.9] | o07 | c13 |
| replay | +2.6 [+0.8, +4.3] | +1.6 [-0.9, +4.0] | +1.0 [-1.8, +3.8] | c13 | c13 |
| on | -3.1 [-5.6, -0.5] | +7.4 [+5.1, +9.8] | -10.5 [-14.0, -7.1] | o07 | c13 |

D_rep = C_dec(full) - C_dec(replay): -10.5 [-14.7, -6.3]; D_on = C_dec(on) - C_dec(replay): -11.5 [-15.6, -7.4]; C_dec(on) - C_dec(full): -1.0 [-5.6, +3.6]

## kept

Rates % (MJ / IS), pooled over seeds, objects and sources:

| mode | base | o07 | c13 |
|---|---|---|---|
| full | 41.4 / 47.6 | 41.6 / 44.5 | 37.6 / 51.4 |
| replay | 23.6 / 30.5 | 21.7 / 22.0 | 21.7 / 22.6 |
| on | 40.3 / 44.7 | 42.4 / 41.4 | 38.6 / 49.7 |

c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:

| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |
|---|---|---|---|---|---|
| full | -4.0 [-6.5, -1.4] | +6.9 [+4.2, +9.6] | -10.9 [-14.4, -7.5] | o07 | c13 |
| replay | +0.0 [-1.2, +1.2] | +0.5 [-1.3, +2.3] | -0.5 [-2.5, +1.6] | c13 | c13 |
| on | -3.8 [-6.2, -1.4] | +8.3 [+5.9, +10.8] | -12.1 [-15.5, -8.7] | o07 | c13 |

D_rep = C_dec(full) - C_dec(replay): -10.4 [-14.4, -6.5]; D_on = C_dec(on) - C_dec(replay): -11.6 [-15.4, -8.0]; C_dec(on) - C_dec(full): -1.2 [-5.5, +3.0]

## lift3

Rates % (MJ / IS), pooled over seeds, objects and sources:

| mode | base | o07 | c13 |
|---|---|---|---|
| full | 80.1 / 78.8 | 78.9 / 75.3 | 75.8 / 81.2 |
| replay | 60.9 / 64.5 | 58.8 / 56.9 | 61.4 / 59.0 |
| on | 78.9 / 76.6 | 78.1 / 72.2 | 75.7 / 78.9 |

c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:

| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |
|---|---|---|---|---|---|
| full | -3.1 [-5.5, -0.7] | +6.0 [+3.9, +8.0] | -9.1 [-12.0, -6.1] | o07 | c13 |
| replay | +2.5 [+0.6, +4.4] | +2.1 [-0.4, +4.6] | +0.4 [-2.6, +3.4] | c13 | c13 |
| on | -2.4 [-4.7, -0.1] | +6.6 [+4.5, +8.8] | -9.0 [-12.3, -5.9] | o07 | c13 |

D_rep = C_dec(full) - C_dec(replay): -9.4 [-13.5, -5.4]; D_on = C_dec(on) - C_dec(replay): -9.4 [-13.6, -5.2]; C_dec(on) - C_dec(full): +0.0 [-4.0, +4.0]

## topple

Rates % (MJ / IS), pooled over seeds, objects and sources:

| mode | base | o07 | c13 |
|---|---|---|---|
| full | 48.5 / 49.3 | 49.7 / 49.7 | 49.6 / 44.1 |
| replay | 52.3 / 51.1 | 52.2 / 50.5 | 48.3 / 46.6 |
| on | 49.0 / 49.0 | 48.4 / 50.7 | 46.0 / 43.6 |

c13 - o07 per engine and the decision disagreement C_dec = MJ - IS:

| mode | MuJoCo c13 - o07 | Isaac c13 - o07 | C_dec | MuJoCo would pick | Isaac would pick |
|---|---|---|---|---|---|
| full | -0.1 [-3.1, +2.8] | -5.6 [-8.2, -3.0] | +5.5 [+1.5, +9.7] | c13 | c13 |
| replay | -3.9 [-5.7, -2.1] | -3.9 [-5.9, -1.9] | +0.0 [-2.6, +2.5] | c13 | c13 |
| on | -2.4 [-4.8, -0.0] | -7.1 [-9.2, -5.0] | +4.7 [+1.8, +7.7] | c13 | c13 |

D_rep = C_dec(full) - C_dec(replay): +5.5 [+1.4, +9.7]; D_on = C_dec(on) - C_dec(replay): +4.7 [+1.1, +8.3]; C_dec(on) - C_dec(full): -0.8 [-4.8, +3.1]

## Registered hypotheses (common stable finish, pooled over seeds, objects and sources)

- G1: PASS — C_dec_full -10.3 [-13.9, -6.8]
- G2: PASS — D_rep -8.6 [-12.6, -4.6]
- G3: PASS — E_isaac_full +7.2 [+4.6, +9.8]
- G4: PASS — D_on -9.8 [-13.5, -6.1]
