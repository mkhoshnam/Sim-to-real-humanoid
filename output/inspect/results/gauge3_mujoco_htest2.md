# gauge3 on mujoco frames, htest2 (seeds 51000-51399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 97.2 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 68.2 | 0.4 | 0.2 | 2.1 |
| three looks, same pose | 66.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 80.2 | 1.2 | 1.0 | 2.8 |
| sideways lean | 85.5 | 0.6 | 0.5 | 2.7 |
| lean, then turn | 86.2 | 0.9 | 0.8 | 2.9 |
| two views agree | 77.2 | 0.0 | 0.0 | 4.2 |

**no lamp reflection** (269)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 82.2 | 0.5 | 0.4 | 2.1 |
| three looks, same pose | 79.9 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 89.2 | 0.8 | 0.7 | 2.5 |
| sideways lean | 89.2 | 0.4 | 0.4 | 2.5 |
| lean, then turn | 89.6 | 0.4 | 0.4 | 2.7 |
| two views agree | 86.2 | 0.0 | 0.0 | 3.8 |

**lamp reflection near the dial** (131)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 39.7 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 37.4 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 61.8 | 2.5 | 1.5 | 3.5 |
| sideways lean | 77.9 | 1.0 | 0.8 | 3.2 |
| lean, then turn | 79.4 | 1.9 | 1.5 | 3.5 |
| two views agree | 58.8 | 0.0 | 0.0 | 5.2 |

**light face** (307)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 68.7 | 0.5 | 0.3 | 2.1 |
| three looks, same pose | 66.4 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 82.7 | 1.6 | 1.3 | 2.7 |
| sideways lean | 89.3 | 0.7 | 0.7 | 2.6 |
| lean, then turn | 89.9 | 1.1 | 1.0 | 2.8 |
| two views agree | 79.2 | 0.0 | 0.0 | 4.2 |

**dark face** (93)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 66.7 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 64.5 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 72.0 | 0.0 | 0.0 | 3.1 |
| sideways lean | 73.1 | 0.0 | 0.0 | 3.1 |
| lean, then turn | 74.2 | 0.0 | 0.0 | 3.5 |
| two views agree | 71.0 | 0.0 | 0.0 | 4.4 |

**chrome bezel** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 59.8 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 57.5 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 76.4 | 2.1 | 1.6 | 3.1 |
| sideways lean | 83.5 | 0.0 | 0.0 | 3.1 |
| lean, then turn | 85.0 | 0.9 | 0.8 | 3.4 |
| two views agree | 69.3 | 0.0 | 0.0 | 4.8 |

**needle with tail** (139)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 74.1 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 67.6 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 82.0 | 1.8 | 1.4 | 2.7 |
| sideways lean | 87.1 | 0.0 | 0.0 | 2.6 |
| lean, then turn | 87.8 | 0.8 | 0.7 | 2.7 |
| two views agree | 80.6 | 0.0 | 0.0 | 4.0 |
