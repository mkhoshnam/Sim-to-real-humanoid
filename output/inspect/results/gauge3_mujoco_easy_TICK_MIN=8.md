# gauge3 on mujoco frames, easy (seeds 32000-32199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 95.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.5 | 1.4 | 1.0 | 2.2 |
| three looks, same pose | 72.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 82.0 | 1.2 | 1.0 | 2.7 |
| sideways lean | 90.5 | 1.1 | 1.0 | 2.6 |
| lean, then turn | 91.0 | 1.1 | 1.0 | 2.6 |
| two views agree | 81.0 | 0.0 | 0.0 | 3.9 |

**no lamp reflection** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 88.2 | 0.9 | 0.8 | 2.1 |
| three looks, same pose | 91.3 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 97.6 | 0.8 | 0.8 | 2.2 |
| sideways lean | 96.9 | 0.8 | 0.8 | 2.3 |
| lean, then turn | 97.6 | 0.8 | 0.8 | 2.3 |
| two views agree | 92.9 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 39.7 | 3.4 | 1.4 | 2.4 |
| three looks, same pose | 38.4 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 54.8 | 2.5 | 1.4 | 3.6 |
| sideways lean | 79.5 | 1.7 | 1.4 | 3.1 |
| lean, then turn | 79.5 | 1.7 | 1.4 | 3.2 |
| two views agree | 60.3 | 0.0 | 0.0 | 4.7 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.5 | 1.4 | 1.0 | 2.2 |
| three looks, same pose | 72.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 82.0 | 1.2 | 1.0 | 2.7 |
| sideways lean | 90.5 | 1.1 | 1.0 | 2.6 |
| lean, then turn | 91.0 | 1.1 | 1.0 | 2.6 |
| two views agree | 81.0 | 0.0 | 0.0 | 3.9 |
