# gauge3 on mujoco frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 98.0 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 65.5 | 1.1 | 0.8 | 2.0 |
| three looks, same pose | 62.5 | 0.8 | 0.5 | 4.0 |
| second viewpoint | 79.0 | 1.6 | 1.2 | 2.8 |
| sideways lean | 83.2 | 1.5 | 1.2 | 2.8 |
| lean, then turn | 84.2 | 1.8 | 1.5 | 3.1 |
| two views agree | 75.0 | 0.3 | 0.2 | 4.3 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 76.2 | 0.5 | 0.4 | 2.0 |
| three looks, same pose | 73.2 | 0.5 | 0.4 | 4.0 |
| second viewpoint | 87.2 | 0.9 | 0.8 | 2.5 |
| sideways lean | 87.2 | 0.4 | 0.4 | 2.6 |
| lean, then turn | 87.9 | 0.4 | 0.4 | 2.8 |
| two views agree | 81.9 | 0.0 | 0.0 | 4.0 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 44.4 | 3.3 | 1.5 | 2.2 |
| three looks, same pose | 41.5 | 1.8 | 0.7 | 4.1 |
| second viewpoint | 63.0 | 3.5 | 2.2 | 3.4 |
| sideways lean | 75.6 | 3.9 | 3.0 | 3.2 |
| lean, then turn | 77.0 | 4.8 | 3.7 | 3.6 |
| two views agree | 61.5 | 1.2 | 0.7 | 5.0 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.6 | 1.5 | 1.0 | 2.0 |
| three looks, same pose | 67.5 | 1.0 | 0.7 | 4.0 |
| second viewpoint | 84.4 | 1.6 | 1.4 | 2.6 |
| sideways lean | 88.6 | 2.0 | 1.7 | 2.6 |
| lean, then turn | 89.3 | 1.9 | 1.7 | 2.8 |
| two views agree | 78.9 | 0.4 | 0.3 | 4.2 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 52.3 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 49.5 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 64.9 | 1.4 | 0.9 | 3.3 |
| sideways lean | 69.4 | 0.0 | 0.0 | 3.2 |
| lean, then turn | 71.2 | 1.3 | 0.9 | 3.7 |
| two views agree | 64.9 | 0.0 | 0.0 | 4.7 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 64.9 | 1.4 | 0.9 | 2.2 |
| three looks, same pose | 61.4 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 78.9 | 2.2 | 1.8 | 3.0 |
| sideways lean | 83.3 | 2.1 | 1.8 | 2.9 |
| lean, then turn | 84.2 | 2.1 | 1.8 | 3.2 |
| two views agree | 74.6 | 0.0 | 0.0 | 4.5 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 63.0 | 1.1 | 0.7 | 2.1 |
| three looks, same pose | 57.5 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 75.3 | 2.7 | 2.1 | 2.9 |
| sideways lean | 80.8 | 1.7 | 1.4 | 2.9 |
| lean, then turn | 82.9 | 2.5 | 2.1 | 3.2 |
| two views agree | 71.2 | 0.0 | 0.0 | 4.4 |
