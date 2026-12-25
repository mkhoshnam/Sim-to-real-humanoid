# gauge3 on mujoco frames, hdev (seeds 40000-40199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 95.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 58.0 | 0.9 | 0.5 | 2.3 |
| three looks, same pose | 56.0 | 0.9 | 0.5 | 4.2 |
| second viewpoint | 69.5 | 0.7 | 0.5 | 3.2 |
| sideways lean | 77.5 | 0.6 | 0.5 | 3.1 |
| lean, then turn | 78.0 | 0.6 | 0.5 | 3.4 |
| two views agree | 66.5 | 0.0 | 0.0 | 4.6 |

**no lamp reflection** (129)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 74.4 | 1.0 | 0.8 | 2.3 |
| three looks, same pose | 72.9 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 82.9 | 0.9 | 0.8 | 2.8 |
| sideways lean | 84.5 | 0.9 | 0.8 | 2.9 |
| lean, then turn | 84.5 | 0.9 | 0.8 | 3.1 |
| two views agree | 77.5 | 0.0 | 0.0 | 4.2 |

**lamp reflection near the dial** (71)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 28.2 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 25.4 | 5.6 | 1.4 | 4.0 |
| second viewpoint | 45.1 | 0.0 | 0.0 | 3.8 |
| sideways lean | 64.8 | 0.0 | 0.0 | 3.4 |
| lean, then turn | 66.2 | 0.0 | 0.0 | 3.9 |
| two views agree | 46.5 | 0.0 | 0.0 | 5.3 |

**light face** (155)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 61.9 | 1.0 | 0.6 | 2.2 |
| three looks, same pose | 59.4 | 1.1 | 0.6 | 4.1 |
| second viewpoint | 73.5 | 0.9 | 0.6 | 3.1 |
| sideways lean | 83.2 | 0.8 | 0.6 | 2.9 |
| lean, then turn | 83.9 | 0.8 | 0.6 | 3.2 |
| two views agree | 71.0 | 0.0 | 0.0 | 4.5 |

**dark face** (45)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 44.4 | 0.0 | 0.0 | 2.6 |
| three looks, same pose | 44.4 | 0.0 | 0.0 | 4.3 |
| second viewpoint | 55.6 | 0.0 | 0.0 | 3.6 |
| sideways lean | 57.8 | 0.0 | 0.0 | 3.6 |
| lean, then turn | 57.8 | 0.0 | 0.0 | 4.2 |
| two views agree | 51.1 | 0.0 | 0.0 | 4.9 |

**chrome bezel** (68)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 47.1 | 3.1 | 1.5 | 2.3 |
| three looks, same pose | 44.1 | 0.0 | 0.0 | 4.3 |
| second viewpoint | 60.3 | 2.4 | 1.5 | 3.6 |
| sideways lean | 67.6 | 2.2 | 1.5 | 3.5 |
| lean, then turn | 69.1 | 2.1 | 1.5 | 4.0 |
| two views agree | 58.8 | 0.0 | 0.0 | 5.2 |

**needle with tail** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 53.4 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 53.4 | 2.6 | 1.4 | 4.0 |
| second viewpoint | 64.4 | 0.0 | 0.0 | 3.2 |
| sideways lean | 74.0 | 0.0 | 0.0 | 3.1 |
| lean, then turn | 74.0 | 0.0 | 0.0 | 3.5 |
| two views agree | 61.6 | 0.0 | 0.0 | 4.6 |
