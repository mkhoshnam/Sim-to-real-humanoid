# gauge2 on mujoco frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 92.2 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 65.0 | 1.2 | 0.8 | 2.2 |
| three looks, same pose | 61.8 | 0.4 | 0.2 | 4.1 |
| second viewpoint | 75.5 | 2.0 | 1.5 | 2.9 |
| sideways lean | 79.5 | 1.6 | 1.2 | 2.8 |
| lean, then turn | 80.0 | 1.9 | 1.5 | 3.1 |
| two views agree | 72.0 | 0.3 | 0.2 | 4.3 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 74.3 | 0.5 | 0.4 | 2.1 |
| three looks, same pose | 71.3 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 83.0 | 1.4 | 1.1 | 2.6 |
| sideways lean | 83.4 | 0.5 | 0.4 | 2.6 |
| lean, then turn | 83.8 | 0.5 | 0.4 | 2.8 |
| two views agree | 79.2 | 0.0 | 0.0 | 4.0 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 46.7 | 3.2 | 1.5 | 2.4 |
| three looks, same pose | 43.0 | 1.7 | 0.7 | 4.1 |
| second viewpoint | 60.7 | 3.7 | 2.2 | 3.4 |
| sideways lean | 71.9 | 4.1 | 3.0 | 3.2 |
| lean, then turn | 72.6 | 5.1 | 3.7 | 3.5 |
| two views agree | 57.8 | 1.3 | 0.7 | 4.9 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 69.9 | 1.5 | 1.0 | 2.2 |
| three looks, same pose | 66.1 | 0.5 | 0.3 | 4.0 |
| second viewpoint | 80.3 | 2.2 | 1.7 | 2.7 |
| sideways lean | 85.5 | 2.0 | 1.7 | 2.6 |
| lean, then turn | 85.5 | 2.0 | 1.7 | 2.8 |
| two views agree | 75.8 | 0.5 | 0.3 | 4.1 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 52.3 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 50.5 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 63.1 | 1.4 | 0.9 | 3.3 |
| sideways lean | 64.0 | 0.0 | 0.0 | 3.3 |
| lean, then turn | 65.8 | 1.4 | 0.9 | 3.8 |
| two views agree | 62.2 | 0.0 | 0.0 | 4.7 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 65.8 | 1.3 | 0.9 | 2.2 |
| three looks, same pose | 63.2 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 78.1 | 3.4 | 2.6 | 3.0 |
| sideways lean | 80.7 | 2.2 | 1.8 | 2.9 |
| lean, then turn | 80.7 | 2.2 | 1.8 | 3.2 |
| two views agree | 73.7 | 0.0 | 0.0 | 4.4 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 62.3 | 1.1 | 0.7 | 2.2 |
| three looks, same pose | 56.8 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 73.3 | 3.7 | 2.7 | 3.0 |
| sideways lean | 78.8 | 1.7 | 1.4 | 2.9 |
| lean, then turn | 80.1 | 2.6 | 2.1 | 3.2 |
| two views agree | 68.5 | 0.0 | 0.0 | 4.4 |
