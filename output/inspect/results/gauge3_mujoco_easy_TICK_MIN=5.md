# gauge3 on mujoco frames, easy (seeds 32000-32199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 98.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 72.0 | 1.4 | 1.0 | 2.1 |
| three looks, same pose | 73.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 85.0 | 1.2 | 1.0 | 2.7 |
| sideways lean | 93.5 | 1.1 | 1.0 | 2.5 |
| lean, then turn | 94.0 | 1.1 | 1.0 | 2.6 |
| two views agree | 84.5 | 0.0 | 0.0 | 3.9 |

**no lamp reflection** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 89.0 | 0.9 | 0.8 | 2.0 |
| three looks, same pose | 91.3 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 99.2 | 0.8 | 0.8 | 2.2 |
| sideways lean | 98.4 | 0.8 | 0.8 | 2.3 |
| lean, then turn | 99.2 | 0.8 | 0.8 | 2.3 |
| two views agree | 94.5 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 42.5 | 3.2 | 1.4 | 2.2 |
| three looks, same pose | 41.1 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 60.3 | 2.3 | 1.4 | 3.5 |
| sideways lean | 84.9 | 1.6 | 1.4 | 3.0 |
| lean, then turn | 84.9 | 1.6 | 1.4 | 3.2 |
| two views agree | 67.1 | 0.0 | 0.0 | 4.7 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 72.0 | 1.4 | 1.0 | 2.1 |
| three looks, same pose | 73.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 85.0 | 1.2 | 1.0 | 2.7 |
| sideways lean | 93.5 | 1.1 | 1.0 | 2.5 |
| lean, then turn | 94.0 | 1.1 | 1.0 | 2.6 |
| two views agree | 84.5 | 0.0 | 0.0 | 3.9 |
