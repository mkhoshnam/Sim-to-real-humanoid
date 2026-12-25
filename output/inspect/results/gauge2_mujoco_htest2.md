# gauge2 on mujoco frames, htest2 (seeds 51000-51399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 92.8 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 68.8 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 66.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 78.5 | 0.6 | 0.5 | 2.8 |
| sideways lean | 83.8 | 0.3 | 0.2 | 2.7 |
| lean, then turn | 84.0 | 0.3 | 0.2 | 2.9 |
| two views agree | 77.0 | 0.0 | 0.0 | 4.2 |

**no lamp reflection** (269)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 82.5 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 78.8 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 87.7 | 0.4 | 0.4 | 2.5 |
| sideways lean | 88.1 | 0.0 | 0.0 | 2.5 |
| lean, then turn | 88.1 | 0.0 | 0.0 | 2.6 |
| two views agree | 85.5 | 0.0 | 0.0 | 3.8 |

**lamp reflection near the dial** (131)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 40.5 | 0.0 | 0.0 | 2.4 |
| three looks, same pose | 39.7 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 59.5 | 1.3 | 0.8 | 3.6 |
| sideways lean | 74.8 | 1.0 | 0.8 | 3.2 |
| lean, then turn | 75.6 | 1.0 | 0.8 | 3.5 |
| two views agree | 59.5 | 0.0 | 0.0 | 5.1 |

**light face** (307)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.0 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 66.8 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 81.1 | 0.8 | 0.7 | 2.8 |
| sideways lean | 87.9 | 0.4 | 0.3 | 2.6 |
| lean, then turn | 87.9 | 0.4 | 0.3 | 2.8 |
| two views agree | 79.5 | 0.0 | 0.0 | 4.2 |

**dark face** (93)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 64.5 | 0.0 | 0.0 | 2.4 |
| three looks, same pose | 63.4 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 69.9 | 0.0 | 0.0 | 3.0 |
| sideways lean | 69.9 | 0.0 | 0.0 | 3.0 |
| lean, then turn | 71.0 | 0.0 | 0.0 | 3.4 |
| two views agree | 68.8 | 0.0 | 0.0 | 4.2 |

**chrome bezel** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 61.4 | 0.0 | 0.0 | 2.4 |
| three looks, same pose | 59.1 | 0.0 | 0.0 | 4.3 |
| second viewpoint | 74.0 | 1.1 | 0.8 | 3.1 |
| sideways lean | 83.5 | 0.0 | 0.0 | 3.0 |
| lean, then turn | 83.5 | 0.0 | 0.0 | 3.2 |
| two views agree | 71.7 | 0.0 | 0.0 | 4.6 |

**needle with tail** (139)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.9 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 66.2 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 79.1 | 0.9 | 0.7 | 2.7 |
| sideways lean | 84.2 | 0.0 | 0.0 | 2.6 |
| lean, then turn | 84.2 | 0.0 | 0.0 | 2.7 |
| two views agree | 78.4 | 0.0 | 0.0 | 3.9 |
