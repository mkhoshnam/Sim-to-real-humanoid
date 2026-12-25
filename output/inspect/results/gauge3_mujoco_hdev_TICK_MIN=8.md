# gauge3 on mujoco frames, hdev (seeds 40000-40199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 91.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 59.5 | 0.0 | 0.0 | 2.4 |
| three looks, same pose | 57.0 | 0.9 | 0.5 | 4.2 |
| second viewpoint | 69.0 | 0.0 | 0.0 | 3.2 |
| sideways lean | 75.5 | 0.0 | 0.0 | 3.1 |
| lean, then turn | 76.0 | 0.0 | 0.0 | 3.4 |
| two views agree | 67.0 | 0.0 | 0.0 | 4.5 |

**no lamp reflection** (129)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 76.7 | 0.0 | 0.0 | 2.4 |
| three looks, same pose | 73.6 | 0.0 | 0.0 | 4.3 |
| second viewpoint | 82.2 | 0.0 | 0.0 | 2.9 |
| sideways lean | 83.7 | 0.0 | 0.0 | 2.9 |
| lean, then turn | 83.7 | 0.0 | 0.0 | 3.1 |
| two views agree | 79.1 | 0.0 | 0.0 | 4.1 |

**lamp reflection near the dial** (71)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 28.2 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 26.8 | 5.3 | 1.4 | 4.1 |
| second viewpoint | 45.1 | 0.0 | 0.0 | 3.8 |
| sideways lean | 60.6 | 0.0 | 0.0 | 3.5 |
| lean, then turn | 62.0 | 0.0 | 0.0 | 3.9 |
| two views agree | 45.1 | 0.0 | 0.0 | 5.2 |

**light face** (155)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 63.2 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 60.0 | 1.1 | 0.6 | 4.2 |
| second viewpoint | 72.9 | 0.0 | 0.0 | 3.1 |
| sideways lean | 80.6 | 0.0 | 0.0 | 2.9 |
| lean, then turn | 81.3 | 0.0 | 0.0 | 3.2 |
| two views agree | 71.0 | 0.0 | 0.0 | 4.4 |

**dark face** (45)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 46.7 | 0.0 | 0.0 | 2.7 |
| three looks, same pose | 46.7 | 0.0 | 0.0 | 4.4 |
| second viewpoint | 55.6 | 0.0 | 0.0 | 3.6 |
| sideways lean | 57.8 | 0.0 | 0.0 | 3.6 |
| lean, then turn | 57.8 | 0.0 | 0.0 | 4.1 |
| two views agree | 53.3 | 0.0 | 0.0 | 4.8 |

**chrome bezel** (68)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 44.1 | 0.0 | 0.0 | 2.5 |
| three looks, same pose | 44.1 | 0.0 | 0.0 | 4.3 |
| second viewpoint | 54.4 | 0.0 | 0.0 | 3.7 |
| sideways lean | 60.3 | 0.0 | 0.0 | 3.5 |
| lean, then turn | 61.8 | 0.0 | 0.0 | 4.1 |
| two views agree | 54.4 | 0.0 | 0.0 | 5.0 |

**needle with tail** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 54.8 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 53.4 | 2.6 | 1.4 | 4.1 |
| second viewpoint | 64.4 | 0.0 | 0.0 | 3.2 |
| sideways lean | 72.6 | 0.0 | 0.0 | 3.1 |
| lean, then turn | 72.6 | 0.0 | 0.0 | 3.4 |
| two views agree | 61.6 | 0.0 | 0.0 | 4.5 |
