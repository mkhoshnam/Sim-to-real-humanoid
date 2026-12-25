# gauge3 on mujoco frames, easy (seeds 32000-32199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 97.5 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.5 | 1.4 | 1.0 | 2.1 |
| three looks, same pose | 73.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 84.5 | 1.2 | 1.0 | 2.7 |
| sideways lean | 93.0 | 1.1 | 1.0 | 2.6 |
| lean, then turn | 93.5 | 1.1 | 1.0 | 2.6 |
| two views agree | 83.0 | 0.0 | 0.0 | 4.0 |

**no lamp reflection** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 89.0 | 0.9 | 0.8 | 2.1 |
| three looks, same pose | 92.1 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 99.2 | 0.8 | 0.8 | 2.2 |
| sideways lean | 98.4 | 0.8 | 0.8 | 2.3 |
| lean, then turn | 99.2 | 0.8 | 0.8 | 2.3 |
| two views agree | 93.7 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 41.1 | 3.3 | 1.4 | 2.3 |
| three looks, same pose | 39.7 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 58.9 | 2.3 | 1.4 | 3.6 |
| sideways lean | 83.6 | 1.6 | 1.4 | 3.0 |
| lean, then turn | 83.6 | 1.6 | 1.4 | 3.2 |
| two views agree | 64.4 | 0.0 | 0.0 | 4.8 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.5 | 1.4 | 1.0 | 2.1 |
| three looks, same pose | 73.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 84.5 | 1.2 | 1.0 | 2.7 |
| sideways lean | 93.0 | 1.1 | 1.0 | 2.6 |
| lean, then turn | 93.5 | 1.1 | 1.0 | 2.6 |
| two views agree | 83.0 | 0.0 | 0.0 | 4.0 |
