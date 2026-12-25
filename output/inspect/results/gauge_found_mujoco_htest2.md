# gauge_found on mujoco frames, htest2 (seeds 51000-51399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 100.0 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 75.8 | 5.0 | 3.8 | 1.6 |
| three looks, same pose | 76.5 | 5.6 | 4.2 | 3.6 |
| second viewpoint | 99.5 | 4.0 | 4.0 | 1.9 |
| sideways lean | 100.0 | 7.0 | 7.0 | 2.1 |
| lean, then turn | 100.0 | 7.0 | 7.0 | 2.1 |
| two views agree | 84.5 | 1.5 | 1.2 | 3.5 |

**no lamp reflection** (269)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 77.0 | 5.3 | 4.1 | 1.6 |
| three looks, same pose | 77.7 | 5.7 | 4.5 | 3.6 |
| second viewpoint | 100.0 | 4.1 | 4.1 | 1.8 |
| sideways lean | 100.0 | 6.7 | 6.7 | 2.2 |
| lean, then turn | 100.0 | 6.7 | 6.7 | 2.2 |
| two views agree | 83.3 | 1.3 | 1.1 | 3.6 |

**lamp reflection near the dial** (131)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 73.3 | 4.2 | 3.1 | 1.6 |
| three looks, same pose | 74.0 | 5.2 | 3.8 | 3.6 |
| second viewpoint | 98.5 | 3.9 | 3.8 | 1.9 |
| sideways lean | 100.0 | 7.6 | 7.6 | 2.1 |
| lean, then turn | 100.0 | 7.6 | 7.6 | 2.1 |
| two views agree | 87.0 | 1.8 | 1.5 | 3.5 |

**light face** (307)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.5 | 5.0 | 3.9 | 1.6 |
| three looks, same pose | 78.8 | 5.4 | 4.2 | 3.6 |
| second viewpoint | 99.7 | 3.9 | 3.9 | 1.8 |
| sideways lean | 100.0 | 7.2 | 7.2 | 2.1 |
| lean, then turn | 100.0 | 7.2 | 7.2 | 2.1 |
| two views agree | 86.3 | 1.5 | 1.3 | 3.4 |

**dark face** (93)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 66.7 | 4.8 | 3.2 | 1.6 |
| three looks, same pose | 68.8 | 6.2 | 4.3 | 3.6 |
| second viewpoint | 98.9 | 4.3 | 4.3 | 2.0 |
| sideways lean | 100.0 | 6.5 | 6.5 | 2.4 |
| lean, then turn | 100.0 | 6.5 | 6.5 | 2.4 |
| two views agree | 78.5 | 1.4 | 1.1 | 3.9 |

**chrome bezel** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 69.3 | 5.7 | 3.9 | 1.7 |
| three looks, same pose | 70.9 | 7.8 | 5.5 | 3.7 |
| second viewpoint | 100.0 | 3.9 | 3.9 | 2.0 |
| sideways lean | 100.0 | 6.3 | 6.3 | 2.4 |
| lean, then turn | 100.0 | 6.3 | 6.3 | 2.4 |
| two views agree | 81.9 | 3.8 | 3.1 | 3.9 |

**needle with tail** (139)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 75.5 | 5.7 | 4.3 | 1.5 |
| three looks, same pose | 77.0 | 7.5 | 5.8 | 3.5 |
| second viewpoint | 99.3 | 4.3 | 4.3 | 1.8 |
| sideways lean | 100.0 | 9.4 | 9.4 | 2.0 |
| lean, then turn | 100.0 | 9.4 | 9.4 | 2.0 |
| two views agree | 84.2 | 3.4 | 2.9 | 3.5 |
