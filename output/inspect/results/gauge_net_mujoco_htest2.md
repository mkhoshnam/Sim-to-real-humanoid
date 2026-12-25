# gauge_net on mujoco frames, htest2 (seeds 51000-51399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 97.2 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 80.2 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 78.8 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 89.5 | 0.0 | 0.0 | 2.5 |
| sideways lean | 93.0 | 0.3 | 0.2 | 2.4 |
| lean, then turn | 93.2 | 0.3 | 0.2 | 2.5 |
| two views agree | 86.8 | 0.0 | 0.0 | 3.7 |

**no lamp reflection** (269)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 87.7 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 87.4 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 94.4 | 0.0 | 0.0 | 2.3 |
| sideways lean | 94.4 | 0.4 | 0.4 | 2.3 |
| lean, then turn | 94.8 | 0.4 | 0.4 | 2.4 |
| two views agree | 91.1 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (131)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 64.9 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 61.1 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 79.4 | 0.0 | 0.0 | 2.8 |
| sideways lean | 90.1 | 0.0 | 0.0 | 2.7 |
| lean, then turn | 90.1 | 0.0 | 0.0 | 2.8 |
| two views agree | 77.9 | 0.0 | 0.0 | 4.2 |

**light face** (307)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 79.8 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 77.9 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 90.6 | 0.0 | 0.0 | 2.4 |
| sideways lean | 94.1 | 0.3 | 0.3 | 2.4 |
| lean, then turn | 94.5 | 0.3 | 0.3 | 2.5 |
| two views agree | 87.3 | 0.0 | 0.0 | 3.7 |

**dark face** (93)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 81.7 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 81.7 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 86.0 | 0.0 | 0.0 | 2.7 |
| sideways lean | 89.2 | 0.0 | 0.0 | 2.6 |
| lean, then turn | 89.2 | 0.0 | 0.0 | 2.7 |
| two views agree | 84.9 | 0.0 | 0.0 | 3.8 |

**chrome bezel** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.0 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 75.6 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 89.8 | 0.0 | 0.0 | 2.7 |
| sideways lean | 94.5 | 0.0 | 0.0 | 2.7 |
| lean, then turn | 94.5 | 0.0 | 0.0 | 2.8 |
| two views agree | 85.0 | 0.0 | 0.0 | 4.1 |

**needle with tail** (139)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 85.6 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 82.0 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 90.6 | 0.0 | 0.0 | 2.3 |
| sideways lean | 92.1 | 0.0 | 0.0 | 2.4 |
| lean, then turn | 92.1 | 0.0 | 0.0 | 2.4 |
| two views agree | 87.8 | 0.0 | 0.0 | 3.5 |
