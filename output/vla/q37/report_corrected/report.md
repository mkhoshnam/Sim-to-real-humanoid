# Step 37: generality benchmark (two policies, grip and arm changes, full feedback vs balanced replay)

Registered protocol: output/vla/q37/protocol.md (SHA-256 in NOTES.md #step37). Seeds 9 and 10, four objects. pp; 95% paired bootstrap over layouts, seed-stratified, 10000 draws.

Validity: missing traces 0; command lines not matching their setting 0; largest cross-engine difference in replay of the commanded hand target 0.0 rad and of the recorded previous raw action 0.0; V19c vs v17b MuJoCo start files, largest difference 0.0.

Rate check (largest closing / opening step of the hand target, fraction of range; cyl46x70, seed 9, first run):

- v17b/full/is/None/base: 0.050 / 0.050
- v17b/full/is/None/c13: 0.065 / 0.050
- v17b/full/is/None/o07: 0.050 / 0.035
- v17b/full/is/None/slow: 0.050 / 0.050
- v17b/full/mj/None/base: 0.050 / 0.050
- v17b/full/mj/None/c13: 0.065 / 0.050
- v17b/full/mj/None/o07: 0.050 / 0.035
- v17b/full/mj/None/slow: 0.050 / 0.050
- v17b/replay/is/I/base: 0.050 / 0.050
- v17b/replay/is/I/c13: 0.065 / 0.050
- v17b/replay/is/I/o07: 0.050 / 0.035
- v17b/replay/is/I/slow: 0.050 / 0.050
- v17b/replay/is/M/base: 0.050 / 0.050
- v17b/replay/is/M/c13: 0.065 / 0.050
- v17b/replay/is/M/o07: 0.050 / 0.035
- v17b/replay/is/M/slow: 0.050 / 0.050
- v17b/replay/mj/I/base: 0.050 / 0.050
- v17b/replay/mj/I/c13: 0.065 / 0.050
- v17b/replay/mj/I/o07: 0.050 / 0.035
- v17b/replay/mj/I/slow: 0.050 / 0.050
- v17b/replay/mj/M/base: 0.050 / 0.050
- v17b/replay/mj/M/c13: 0.065 / 0.050
- v17b/replay/mj/M/o07: 0.050 / 0.035
- v17b/replay/mj/M/slow: 0.050 / 0.050
- v19c/full/is/None/base: 0.050 / 0.050
- v19c/full/is/None/c13: 0.065 / 0.050
- v19c/full/is/None/o07: 0.050 / 0.035
- v19c/full/is/None/slow: 0.050 / 0.050
- v19c/full/mj/None/base: 0.050 / 0.050
- v19c/full/mj/None/c13: 0.065 / 0.050
- v19c/full/mj/None/o07: 0.050 / 0.035
- v19c/full/mj/None/slow: 0.050 / 0.050
- v19c/replay/is/I/base: 0.050 / 0.050
- v19c/replay/is/I/c13: 0.065 / 0.050
- v19c/replay/is/I/o07: 0.050 / 0.035
- v19c/replay/is/I/slow: 0.050 / 0.050
- v19c/replay/is/M/base: 0.050 / 0.050
- v19c/replay/is/M/c13: 0.065 / 0.050
- v19c/replay/is/M/o07: 0.050 / 0.035
- v19c/replay/is/M/slow: 0.050 / 0.050
- v19c/replay/mj/I/base: 0.050 / 0.050
- v19c/replay/mj/I/c13: 0.065 / 0.050
- v19c/replay/mj/I/o07: 0.050 / 0.035
- v19c/replay/mj/I/slow: 0.050 / 0.050
- v19c/replay/mj/M/base: 0.050 / 0.050
- v19c/replay/mj/M/c13: 0.065 / 0.050
- v19c/replay/mj/M/o07: 0.050 / 0.035
- v19c/replay/mj/M/slow: 0.050 / 0.050

## stable

### v17b

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 37.9 / 47.7 | 38.3 / 44.3 | 36.7 / 50.6 | 37.2 / 49.6 |
| replay | 24.7 / 32.5 | 23.6 / 24.4 | 22.9 / 25.1 | 1.0 / 0.3 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.4 [-1.8, +2.5] | -3.4 [-5.7, -1.1] | +3.8 [+0.8, +6.7] |
| o07 − base | replay | -1.1 [-2.3, +0.0] | -8.1 [-9.7, -6.4] | +6.9 [+5.1, +8.8] |
| o07 − base | D_rep = full − replay | | | -3.2 [-6.5, +0.2] |
| c13 − base | full | -1.2 [-3.9, +1.6] | +2.9 [+0.1, +5.7] | -4.1 [-7.6, -0.4] |
| c13 − base | replay | -1.9 [-3.3, -0.4] | -7.3 [-9.0, -5.6] | +5.5 [+3.3, +7.7] |
| c13 − base | D_rep = full − replay | | | -9.6 [-13.2, -5.8] |
| slow − base | full | -0.7 [-3.5, +2.1] | +1.9 [-1.3, +5.1] | -2.6 [-6.6, +1.6] |
| slow − base | replay | -23.7 [-25.8, -21.7] | -32.1 [-34.3, -29.9] | +8.4 [+6.3, +10.5] |
| slow − base | D_rep = full − replay | | | -11.0 [-14.9, -6.9] |
| c13 − o07 | full | -1.6 [-4.5, +1.2] | +6.3 [+3.5, +9.0] | -7.9 [-11.5, -4.2] |
| c13 − o07 | replay | -0.7 [-2.2, +0.7] | +0.7 [-0.9, +2.4] | -1.5 [-3.6, +0.6] |
| c13 − o07 | D_rep = full − replay | | | -6.4 [-10.6, -2.1] |

Per seed, C (point; full / replay): o07−base: s9 +4.8 / +6.4, s10 +2.7 / +7.4; c13−base: s9 -5.1 / +6.0, s10 -3.1 / +5.0; slow−base: s9 +1.2 / +7.6, s10 -6.3 / +9.2; c13−o07: s9 -9.9 / -0.5, s10 -5.9 / -2.4

Per object, C(full) / C(replay):

| object | o07 − base | c13 − base | slow − base | c13 − o07 |
|---|---|---|---|---|
| cyl46x70 | +4.5 [-1.4, +10.4] / +4.9 [+1.2, +8.6] | -6.2 [-13.3, +0.8] / +5.1 [+1.4, +8.8] | -6.6 [-13.5, +0.4] / +5.1 [+1.8, +8.6] | -10.7 [-17.8, -3.7] / +0.2 [-3.3, +3.7] |
| cyl46x58 | +5.5 [-0.4, +11.3] / +3.5 [+0.8, +6.2] | -4.1 [-10.5, +2.3] / +6.2 [+3.3, +9.4] | -4.3 [-11.5, +2.9] / +8.8 [+5.9, +11.9] | -9.6 [-15.8, -3.5] / +2.7 [-0.2, +5.7] |
| cyl54x58 | -0.8 [-7.8, +6.2] / +8.4 [+4.3, +12.9] | -2.1 [-10.2, +5.9] / +5.5 [+0.8, +10.0] | -5.9 [-14.3, +2.7] / +8.2 [+3.7, +12.7] | -1.4 [-9.2, +6.4] / -2.9 [-7.6, +1.6] |
| box46x46x70 | +5.9 [-0.4, +12.1] / +10.9 [+5.9, +16.0] | -3.9 [-10.9, +3.1] / +5.1 [-0.2, +10.4] | +6.4 [-0.4, +13.5] / +11.5 [+7.0, +16.0] | -9.8 [-17.0, -2.5] / -5.9 [-11.5, -0.2] |

### v19c

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 40.7 / 47.2 | 40.2 / 47.8 | 39.7 / 49.8 | 42.8 / 54.1 |
| replay | 26.8 / 32.2 | 26.4 / 26.4 | 25.8 / 25.5 | 0.8 / 0.8 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | -0.5 [-2.6, +1.6] | +0.6 [-1.7, +2.9] | -1.1 [-4.3, +2.0] |
| o07 − base | replay | -0.3 [-1.6, +0.9] | -5.8 [-7.3, -4.2] | +5.4 [+3.5, +7.4] |
| o07 − base | D_rep = full − replay | | | -6.5 [-10.2, -3.0] |
| c13 − base | full | -1.0 [-3.7, +1.6] | +2.6 [-0.2, +5.5] | -3.7 [-7.3, -0.0] |
| c13 − base | replay | -0.9 [-2.3, +0.5] | -6.7 [-8.3, -5.0] | +5.8 [+3.5, +8.0] |
| c13 − base | D_rep = full − replay | | | -9.4 [-13.5, -5.4] |
| slow − base | full | +2.1 [-0.6, +4.8] | +6.9 [+3.9, +10.0] | -4.8 [-8.6, -1.0] |
| slow − base | replay | -26.0 [-28.0, -23.9] | -31.3 [-33.5, -29.2] | +5.4 [+3.1, +7.7] |
| slow − base | D_rep = full − replay | | | -10.2 [-13.8, -6.5] |
| c13 − o07 | full | -0.5 [-3.2, +2.1] | +2.0 [-0.7, +4.6] | -2.5 [-6.1, +1.0] |
| c13 − o07 | replay | -0.6 [-2.0, +0.9] | -0.9 [-2.4, +0.5] | +0.3 [-1.8, +2.4] |
| c13 − o07 | D_rep = full − replay | | | -2.9 [-7.1, +1.3] |

Per seed, C (point; full / replay): o07−base: s9 -2.1 / +4.9, s10 -0.2 / +6.0; c13−base: s9 -2.7 / +5.7, s10 -4.6 / +5.9; slow−base: s9 -4.4 / +4.4, s10 -5.2 / +6.3; c13−o07: s9 -0.7 / +0.8, s10 -4.4 / -0.1

Per object, C(full) / C(replay):

| object | o07 − base | c13 − base | slow − base | c13 − o07 |
|---|---|---|---|---|
| cyl46x70 | +2.9 [-3.7, +9.2] / +6.6 [+2.7, +10.5] | -4.3 [-11.7, +2.9] / +6.2 [+2.3, +10.4] | -9.4 [-16.6, -2.0] / +4.5 [+1.0, +8.0] | -7.2 [-15.2, +0.6] / -0.4 [-3.7, +3.1] |
| cyl46x58 | +0.2 [-5.9, +6.2] / +5.1 [+2.3, +8.0] | -0.2 [-6.2, +5.9] / +7.4 [+4.3, +10.7] | -3.1 [-9.8, +3.5] / +8.6 [+5.9, +11.5] | -0.4 [-6.6, +5.9] / +2.3 [-0.2, +5.1] |
| cyl54x58 | -3.9 [-10.5, +2.7] / +5.7 [+1.6, +9.8] | -7.4 [-15.0, +0.4] / +4.1 [-0.4, +8.6] | -3.7 [-12.3, +5.1] / +5.3 [+0.4, +10.2] | -3.5 [-10.9, +3.9] / -1.6 [-6.4, +3.3] |
| box46x46x70 | -3.7 [-9.8, +2.3] / +4.3 [-0.8, +9.4] | -2.7 [-9.2, +3.7] / +5.3 [+0.6, +10.0] | -2.9 [-10.0, +4.3] / +3.1 [-1.8, +8.0] | +1.0 [-5.5, +7.6] / +1.0 [-4.3, +6.4] |

## lift_hold

### v17b

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 70.5 / 69.8 | 70.3 / 68.1 | 69.1 / 71.3 | 69.1 / 67.9 |
| replay | 55.3 / 55.6 | 52.5 / 48.3 | 56.3 / 49.1 | 5.5 / 5.0 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | -0.1 [-2.6, +2.4] | -1.8 [-4.2, +0.8] | +1.6 [-2.1, +5.4] |
| o07 − base | replay | -2.7 [-4.4, -1.0] | -7.3 [-9.1, -5.4] | +4.5 [+2.0, +7.1] |
| o07 − base | D_rep = full − replay | | | -2.9 [-7.0, +1.2] |
| c13 − base | full | -1.3 [-4.1, +1.4] | +1.5 [-1.0, +4.1] | -2.8 [-6.7, +1.1] |
| c13 − base | replay | +1.1 [-1.4, +3.5] | -6.5 [-8.7, -4.4] | +7.6 [+4.5, +10.7] |
| c13 − base | D_rep = full − replay | | | -10.4 [-15.1, -5.8] |
| slow − base | full | -1.3 [-4.6, +1.9] | -1.9 [-5.0, +1.2] | +0.6 [-3.7, +4.8] |
| slow − base | replay | -49.8 [-52.5, -47.0] | -50.6 [-53.4, -47.7] | +0.8 [-2.2, +3.8] |
| slow − base | D_rep = full − replay | | | -0.2 [-5.0, +4.5] |
| c13 − o07 | full | -1.2 [-4.1, +1.6] | +3.3 [+0.4, +6.2] | -4.4 [-8.4, -0.5] |
| c13 − o07 | replay | +3.8 [+1.5, +6.1] | +0.7 [-1.5, +2.9] | +3.1 [+0.0, +6.1] |
| c13 − o07 | D_rep = full − replay | | | -7.5 [-12.5, -2.7] |

### v19c

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 73.9 / 73.0 | 74.4 / 72.6 | 70.6 / 75.7 | 73.2 / 75.7 |
| replay | 57.3 / 57.7 | 56.1 / 50.7 | 60.4 / 53.9 | 6.8 / 6.2 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.4 [-2.0, +2.9] | -0.5 [-2.7, +1.8] | +0.9 [-2.3, +4.3] |
| o07 − base | replay | -1.3 [-2.8, +0.2] | -6.9 [-8.6, -5.3] | +5.7 [+3.4, +7.9] |
| o07 − base | D_rep = full − replay | | | -4.7 [-8.5, -0.8] |
| c13 − base | full | -3.3 [-6.2, -0.5] | +2.7 [+0.1, +5.3] | -6.0 [-10.0, -2.0] |
| c13 − base | replay | +3.0 [+1.0, +5.1] | -3.8 [-5.7, -1.8] | +6.8 [+4.1, +9.6] |
| c13 − base | D_rep = full − replay | | | -12.8 [-17.1, -8.5] |
| slow − base | full | -0.7 [-3.7, +2.2] | +2.6 [-0.3, +5.5] | -3.4 [-7.6, +0.9] |
| slow − base | replay | -50.5 [-53.5, -47.6] | -51.4 [-54.2, -48.5] | +0.9 [-2.1, +4.0] |
| slow − base | D_rep = full − replay | | | -4.3 [-8.8, +0.3] |
| c13 − o07 | full | -3.8 [-6.6, -0.9] | +3.2 [+0.6, +5.9] | -6.9 [-10.6, -3.3] |
| c13 − o07 | replay | +4.3 [+2.1, +6.5] | +3.2 [+1.2, +5.1] | +1.1 [-1.6, +3.8] |
| c13 − o07 | D_rep = full − replay | | | -8.1 [-12.5, -3.8] |

## kept

### v17b

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 38.1 / 51.4 | 39.7 / 47.3 | 37.9 / 53.4 | 38.3 / 51.0 |
| replay | 24.3 / 32.8 | 22.2 / 23.9 | 20.9 / 24.7 | 0.6 / 0.3 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +1.6 [-0.5, +3.6] | -4.2 [-6.7, -1.6] | +5.7 [+2.6, +8.8] |
| o07 − base | replay | -2.1 [-3.3, -0.9] | -8.9 [-10.7, -7.2] | +6.8 [+4.7, +8.9] |
| o07 − base | D_rep = full − replay | | | -1.1 [-4.4, +2.1] |
| c13 − base | full | -0.2 [-3.0, +2.4] | +2.0 [-0.9, +4.9] | -2.2 [-6.1, +1.7] |
| c13 − base | replay | -3.3 [-4.8, -1.9] | -8.2 [-10.0, -6.3] | +4.8 [+2.5, +7.1] |
| c13 − base | D_rep = full − replay | | | -7.0 [-10.9, -3.2] |
| slow − base | full | +0.2 [-2.6, +3.0] | -0.4 [-3.5, +2.7] | +0.6 [-3.5, +4.6] |
| slow − base | replay | -23.6 [-25.5, -21.7] | -32.5 [-34.8, -30.3] | +8.9 [+6.5, +11.3] |
| slow − base | D_rep = full − replay | | | -8.3 [-12.5, -4.1] |
| c13 − o07 | full | -1.8 [-4.6, +0.9] | +6.1 [+3.1, +9.1] | -7.9 [-12.0, -4.0] |
| c13 − o07 | replay | -1.2 [-2.7, +0.2] | +0.8 [-0.9, +2.5] | -2.0 [-4.2, +0.1] |
| c13 − o07 | D_rep = full − replay | | | -5.9 [-10.5, -1.2] |

### v19c

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 41.7 / 49.3 | 42.0 / 50.1 | 39.4 / 52.5 | 43.7 / 53.6 |
| replay | 25.7 / 32.2 | 26.3 / 25.3 | 25.1 / 24.9 | 0.5 / 0.5 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.4 [-1.9, +2.7] | +0.8 [-1.6, +3.3] | -0.4 [-4.0, +3.0] |
| o07 − base | replay | +0.6 [-0.6, +2.0] | -6.9 [-8.5, -5.3] | +7.5 [+5.4, +9.8] |
| o07 − base | D_rep = full − replay | | | -8.0 [-11.9, -4.2] |
| c13 − base | full | -2.3 [-4.8, +0.2] | +3.2 [+0.4, +5.9] | -5.5 [-9.2, -1.7] |
| c13 − base | replay | -0.6 [-2.0, +0.7] | -7.3 [-9.0, -5.6] | +6.7 [+4.4, +9.0] |
| c13 − base | D_rep = full − replay | | | -12.2 [-16.3, -7.9] |
| slow − base | full | +2.0 [-1.0, +4.9] | +4.2 [+1.3, +7.3] | -2.2 [-6.5, +1.9] |
| slow − base | replay | -25.1 [-27.1, -23.3] | -31.7 [-33.8, -29.5] | +6.5 [+4.1, +9.0] |
| slow − base | D_rep = full − replay | | | -8.8 [-12.9, -4.6] |
| c13 − o07 | full | -2.7 [-5.3, -0.1] | +2.3 [-0.4, +5.1] | -5.0 [-8.8, -1.3] |
| c13 − o07 | replay | -1.2 [-2.6, +0.2] | -0.4 [-2.0, +1.3] | -0.8 [-3.0, +1.4] |
| c13 − o07 | D_rep = full − replay | | | -4.2 [-8.6, +0.2] |

## lift3

### v17b

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 78.5 / 79.4 | 78.8 / 77.1 | 77.3 / 80.0 | 75.7 / 74.5 |
| replay | 62.0 / 64.5 | 59.2 / 55.1 | 63.3 / 56.7 | 6.2 / 7.0 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.2 [-2.1, +2.5] | -2.3 [-4.8, +0.0] | +2.6 [-0.8, +6.0] |
| o07 − base | replay | -2.7 [-4.5, -1.0] | -9.4 [-11.2, -7.5] | +6.6 [+4.1, +9.2] |
| o07 − base | D_rep = full − replay | | | -4.1 [-8.0, +0.0] |
| c13 − base | full | -1.2 [-3.8, +1.4] | +0.6 [-1.5, +2.7] | -1.8 [-5.2, +1.6] |
| c13 − base | replay | +1.4 [-0.9, +3.6] | -7.8 [-10.1, -5.4] | +9.1 [+6.0, +12.3] |
| c13 − base | D_rep = full − replay | | | -10.9 [-15.4, -6.4] |
| slow − base | full | -2.8 [-5.7, -0.0] | -5.0 [-7.9, -2.2] | +2.1 [-1.6, +5.9] |
| slow − base | replay | -55.7 [-58.5, -52.8] | -57.5 [-60.5, -54.4] | +1.8 [-1.6, +5.0] |
| slow − base | D_rep = full − replay | | | +0.4 [-4.0, +4.7] |
| c13 − o07 | full | -1.5 [-4.2, +1.3] | +2.9 [+0.4, +5.5] | -4.4 [-8.1, -0.8] |
| c13 − o07 | replay | +4.1 [+1.9, +6.3] | +1.6 [-0.9, +4.1] | +2.5 [-0.7, +5.6] |
| c13 − o07 | D_rep = full − replay | | | -6.9 [-11.8, -2.0] |

### v19c

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 81.5 / 79.7 | 81.5 / 78.6 | 79.2 / 82.0 | 79.0 / 80.1 |
| replay | 64.3 / 66.0 | 63.1 / 58.0 | 66.7 / 61.7 | 7.9 / 7.4 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.0 [-2.1, +2.2] | -1.1 [-3.2, +0.9] | +1.2 [-1.8, +4.1] |
| o07 − base | replay | -1.2 [-2.8, +0.3] | -8.0 [-9.7, -6.3] | +6.8 [+4.5, +9.0] |
| o07 − base | D_rep = full − replay | | | -5.6 [-9.1, -2.1] |
| c13 − base | full | -2.3 [-4.9, +0.2] | +2.3 [+0.0, +4.6] | -4.6 [-8.3, -1.1] |
| c13 − base | replay | +2.4 [+0.4, +4.5] | -4.3 [-6.3, -2.3] | +6.7 [+3.8, +9.7] |
| c13 − base | D_rep = full − replay | | | -11.4 [-15.3, -7.4] |
| slow − base | full | -2.5 [-5.1, +0.1] | +0.4 [-2.1, +3.0] | -2.9 [-6.7, +0.8] |
| slow − base | replay | -56.4 [-59.6, -53.3] | -58.5 [-61.6, -55.5] | +2.1 [-1.0, +5.4] |
| slow − base | D_rep = full − replay | | | -5.1 [-9.6, -0.7] |
| c13 − o07 | full | -2.4 [-5.0, +0.3] | +3.4 [+1.1, +5.8] | -5.8 [-9.3, -2.4] |
| c13 − o07 | replay | +3.7 [+1.6, +5.8] | +3.7 [+1.6, +5.7] | -0.0 [-2.7, +2.5] |
| c13 − o07 | D_rep = full − replay | | | -5.8 [-9.8, -1.8] |

## topple

### v17b

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 48.5 / 47.6 | 49.4 / 48.5 | 46.8 / 43.1 | 49.6 / 44.5 |
| replay | 52.4 / 48.6 | 51.5 / 49.2 | 45.8 / 43.9 | 32.2 / 25.7 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | +0.9 [-1.3, +3.1] | +1.0 [-1.0, +3.0] | -0.1 [-3.1, +2.9] |
| o07 − base | replay | -0.9 [-2.3, +0.5] | +0.5 [-0.9, +2.0] | -1.5 [-3.6, +0.7] |
| o07 − base | D_rep = full − replay | | | +1.4 [-2.1, +4.9] |
| c13 − base | full | -1.7 [-4.5, +1.2] | -4.5 [-6.8, -2.2] | +2.8 [-0.6, +6.3] |
| c13 − base | replay | -6.5 [-8.4, -4.6] | -4.7 [-6.7, -2.7] | -1.8 [-4.4, +0.7] |
| c13 − base | D_rep = full − replay | | | +4.6 [+0.6, +8.6] |
| slow − base | full | +1.1 [-2.7, +4.9] | -3.1 [-5.9, -0.3] | +4.2 [-0.3, +8.6] |
| slow − base | replay | -20.2 [-24.2, -16.4] | -22.9 [-26.8, -19.1] | +2.7 [-0.5, +5.9] |
| slow − base | D_rep = full − replay | | | +1.4 [-3.3, +6.2] |
| c13 − o07 | full | -2.5 [-5.5, +0.4] | -5.5 [-7.9, -3.1] | +2.9 [-0.6, +6.5] |
| c13 − o07 | replay | -5.6 [-7.5, -3.7] | -5.3 [-7.3, -3.2] | -0.3 [-2.9, +2.2] |
| c13 − o07 | D_rep = full − replay | | | +3.3 [-1.0, +7.5] |

### v19c

Rates % (MJ / IS), pooled over seeds, objects (and sources):

| mode | base | o07 | c13 | slow |
|---|---|---|---|---|
| full | 44.3 / 46.6 | 43.7 / 45.9 | 41.2 / 43.0 | 44.4 / 47.1 |
| replay | 48.5 / 46.1 | 47.7 / 46.3 | 41.6 / 39.9 | 30.9 / 24.9 |

| contrast | mode | MuJoCo | Isaac | C = MJ − IS |
|---|---|---|---|---|
| o07 − base | full | -0.6 [-2.7, +1.4] | -0.7 [-2.6, +1.2] | +0.1 [-2.8, +2.9] |
| o07 − base | replay | -0.8 [-2.2, +0.5] | +0.1 [-1.2, +1.5] | -1.0 [-2.9, +1.0] |
| o07 − base | D_rep = full − replay | | | +1.1 [-2.3, +4.4] |
| c13 − base | full | -3.1 [-6.0, -0.2] | -3.6 [-6.3, -0.9] | +0.5 [-3.8, +4.7] |
| c13 − base | replay | -6.9 [-9.0, -4.9] | -6.2 [-8.4, -4.1] | -0.7 [-3.5, +2.1] |
| c13 − base | D_rep = full − replay | | | +1.2 [-3.3, +5.5] |
| slow − base | full | +0.1 [-3.3, +3.6] | +0.5 [-2.5, +3.5] | -0.3 [-4.8, +4.1] |
| slow − base | replay | -17.6 [-21.4, -13.9] | -21.3 [-24.9, -17.8] | +3.7 [+0.6, +6.8] |
| slow − base | D_rep = full − replay | | | -4.1 [-8.7, +0.6] |
| c13 − o07 | full | -2.5 [-5.5, +0.4] | -2.9 [-5.7, -0.1] | +0.4 [-3.6, +4.3] |
| c13 − o07 | replay | -6.1 [-8.2, -4.0] | -6.4 [-8.5, -4.2] | +0.3 [-2.3, +3.0] |
| c13 − o07 | D_rep = full − replay | | | +0.1 [-4.3, +4.6] |

## Registered hypotheses (common stable finish)

- H1: not confirmed — C_dec_full_v19c -2.5 [-6.1, +1.0]
- H2: not evaluated (H1 failed) — signed_D_rep_v19c +2.9 [-1.3, +7.1]
- H3: PASS — C_dec_full_v17b -7.9 [-11.5, -4.2]; D_rep_v17b -6.4 [-10.6, -2.1]
- H4_v17b: not confirmed — C_slow_full -2.6 [-6.6, +1.6]; D_rep_slow -11.0 [-14.9, -6.9]
- H4_v19c: PASS — C_slow_full -4.8 [-8.6, -1.0]; D_rep_slow -10.2 [-13.8, -6.5]

## Registered predictor comparison (Step 38, descriptive; stable finish)

| policy | contrast | truth C(full) | sensitive | flip | P1 replay C | P2 MuJoCo gap | P3 Isaac gap | P4 probe C | truth w/o probe |
|---|---|---|---|---|---|---|---|---|---|
| v17b | o07-base | +3.8 [+0.8, +6.7] | yes | yes | +6.9 [+5.1, +8.8] * | +1.5 [-0.9, +4.0] | +4.7 [+2.2, +7.2] * | +6.2 [+0.2, +12.3] * | +3.0 [-0.6, +6.6] |
| v17b | c13-base | -4.1 [-7.6, -0.4] | yes | yes | +5.5 [+3.3, +7.7] * | +0.7 [-2.2, +3.5] | +10.3 [+7.4, +13.1] * | -6.1 [-12.3, +0.4] | -3.6 [-7.8, +0.7] |
| v17b | slow-base | -2.6 [-6.6, +1.6] | no | no | +8.4 [+6.3, +10.5] * | +23.0 [+20.2, +25.9] * | +34.0 [+30.8, +37.5] * | +1.2 [-5.1, +7.2] | -2.6 [-7.2, +2.1] |
| v17b | c13-o07 | -7.9 [-11.5, -4.2] | yes | yes | -1.5 [-3.6, +0.6] | -0.8 [-4.2, +2.4] | +5.6 [+2.3, +8.8] * | -12.3 [-19.3, -5.1] * | -6.6 [-10.8, -2.4] * |
| v19c | o07-base | -1.1 [-4.3, +2.0] | no | no | +5.4 [+3.5, +7.4] * | -0.1 [-2.7, +2.3] | +6.4 [+4.0, +8.9] * | -2.3 [-8.8, +3.9] | -1.0 [-4.7, +2.6] |
| v19c | c13-base | -3.7 [-7.3, -0.0] | yes | yes | +5.8 [+3.5, +8.0] * | -0.1 [-3.1, +2.8] | +9.3 [+6.3, +12.3] * | -2.7 [-9.4, +4.1] | -3.7 [-8.0, +0.4] |
| v19c | slow-base | -4.8 [-8.6, -1.0] | yes | no | +5.4 [+3.1, +7.7] * | +28.1 [+25.2, +31.0] * | +38.2 [+35.3, +41.3] * | -5.1 [-11.7, +1.6] | -4.4 [-8.9, +0.1] |
| v19c | c13-o07 | -2.5 [-6.1, +1.0] | no | no | +0.3 [-1.8, +2.4] | +0.0 [-3.0, +3.0] | +2.9 [-0.1, +6.0] | -0.4 [-6.8, +6.1] | -2.7 [-6.9, +1.5] |

(* = flagged: |score| ≥ 3 pp and 95% interval excluding 0)

| predictor | flag agreement (of 8) | decision flips caught | sign agreement on sensitive items | Spearman |abs| | meets answer rule |
|---|---|---|---|---|---|
| P1 replay, both engines | 5 | 3 / 4 | 2 / 5 | -0.14 | no |
| P2 MuJoCo-only feedback gap | 3 | 0 / 4 | 3 / 5 | +0.52 | no |
| P3 Isaac-only feedback gap | 6 | 4 / 4 | 1 / 5 | +0.26 | no |
| P4 closed-loop probe, both engines, 1/4 budget | 7 | 1 / 1 | 1 / 1 | +0.69 | yes |

Registered answer rule: **predictable cheaply** (by P4).

## Dec 21 correction: P4 scored against one reference

P4 agreement, flips and signs all use the reference recomputed without the probe (seed 9 run 1). The as-run report (output/vla/q37/report/) took P4's flips from the full data. P1–P3 are unchanged.

| policy | contrast | reference w/o probe: E MuJoCo | E Isaac | C | sensitive | flip | P4 flagged |
|---|---|---|---|---|---|---|---|
| v17b | o07-base | -0.5 | -3.6 | +3.0 [-0.6, +6.6] | no | no | yes |
| v17b | c13-base | -1.2 | +2.4 | -3.6 [-7.8, +0.7] | no | no | no |
| v17b | slow-base | -0.9 | +1.7 | -2.6 [-7.2, +2.1] | no | no | no |
| v17b | c13-o07 | -0.6 | +6.0 | -6.6 [-10.8, -2.4] | yes | yes | yes |
| v19c | o07-base | -2.1 | -1.2 | -1.0 [-4.7, +2.6] | no | no | no |
| v19c | c13-base | -2.1 | +1.5 | -3.7 [-8.0, +0.4] | no | no | no |
| v19c | slow-base | +1.2 | +5.6 | -4.4 [-8.9, +0.1] | no | no | no |
| v19c | c13-o07 | +0.0 | +2.7 | -2.7 [-6.9, +1.5] | no | no | no |

### Exploratory probe rotation (overlapping splits, not independent replications)

| probe | reference = remaining runs: agreement, flips caught | reference = other seed only: agreement, flips caught |
|---|---|---|
| seed 9 run 1 | 7/8, 1/1 (meets rule) | 6/8, 0/1 |
| seed 9 run 2 | 5/8, 1/3 | 7/8, 0/1 |
| seed 10 run 1 | 5/8, 1/3 | 5/8, 1/3 |
| seed 10 run 2 | 5/8, 0/2 | 5/8, 0/3 |

