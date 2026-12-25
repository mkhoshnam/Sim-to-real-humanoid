# gauge_found on mujoco frames, hdev (seeds 40000-40199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 100.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 68.5 | 1.5 | 1.0 | 1.7 |
| three looks, same pose | 68.5 | 1.5 | 1.0 | 3.7 |
| second viewpoint | 97.5 | 1.0 | 1.0 | 2.1 |
| sideways lean | 99.0 | 3.0 | 3.0 | 2.3 |
| lean, then turn | 99.0 | 3.0 | 3.0 | 2.4 |
| two views agree | 85.5 | 0.0 | 0.0 | 3.7 |

**no lamp reflection** (129)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 66.7 | 1.2 | 0.8 | 1.8 |
| three looks, same pose | 66.7 | 1.2 | 0.8 | 3.8 |
| second viewpoint | 99.2 | 0.8 | 0.8 | 2.1 |
| sideways lean | 99.2 | 2.3 | 2.3 | 2.5 |
| lean, then turn | 99.2 | 2.3 | 2.3 | 2.5 |
| two views agree | 82.9 | 0.0 | 0.0 | 3.9 |

**lamp reflection near the dial** (71)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.8 | 2.0 | 1.4 | 1.5 |
| three looks, same pose | 71.8 | 2.0 | 1.4 | 3.5 |
| second viewpoint | 94.4 | 1.5 | 1.4 | 1.9 |
| sideways lean | 98.6 | 4.3 | 4.2 | 2.0 |
| lean, then turn | 98.6 | 4.3 | 4.2 | 2.0 |
| two views agree | 90.1 | 0.0 | 0.0 | 3.3 |

**light face** (155)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.3 | 1.8 | 1.3 | 1.7 |
| three looks, same pose | 70.3 | 1.8 | 1.3 | 3.7 |
| second viewpoint | 98.7 | 1.3 | 1.3 | 2.0 |
| sideways lean | 100.0 | 3.2 | 3.2 | 2.3 |
| lean, then turn | 100.0 | 3.2 | 3.2 | 2.3 |
| two views agree | 87.1 | 0.0 | 0.0 | 3.6 |

**dark face** (45)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 62.2 | 0.0 | 0.0 | 1.6 |
| three looks, same pose | 62.2 | 0.0 | 0.0 | 3.6 |
| second viewpoint | 93.3 | 0.0 | 0.0 | 2.2 |
| sideways lean | 95.6 | 2.3 | 2.2 | 2.5 |
| lean, then turn | 95.6 | 2.3 | 2.2 | 2.6 |
| two views agree | 80.0 | 0.0 | 0.0 | 3.9 |

**chrome bezel** (68)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 63.2 | 0.0 | 0.0 | 1.7 |
| three looks, same pose | 64.7 | 0.0 | 0.0 | 3.7 |
| second viewpoint | 95.6 | 0.0 | 0.0 | 2.1 |
| sideways lean | 98.5 | 1.5 | 1.5 | 2.5 |
| lean, then turn | 98.5 | 1.5 | 1.5 | 2.5 |
| two views agree | 79.4 | 0.0 | 0.0 | 3.8 |

**needle with tail** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 68.5 | 2.0 | 1.4 | 1.6 |
| three looks, same pose | 67.1 | 2.0 | 1.4 | 3.6 |
| second viewpoint | 97.3 | 1.4 | 1.4 | 2.0 |
| sideways lean | 98.6 | 2.8 | 2.7 | 2.2 |
| lean, then turn | 98.6 | 2.8 | 2.7 | 2.3 |
| two views agree | 89.0 | 0.0 | 0.0 | 3.6 |
