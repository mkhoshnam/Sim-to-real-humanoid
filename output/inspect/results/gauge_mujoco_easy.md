# gauge on mujoco frames, easy (seeds 32000-32199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 98.5 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 65.0 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 64.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 77.5 | 0.0 | 0.0 | 2.9 |
| sideways lean | 92.5 | 0.0 | 0.0 | 2.7 |
| lean, then turn | 92.5 | 0.0 | 0.0 | 2.8 |
| two views agree | 76.5 | 0.0 | 0.0 | 4.2 |

**no lamp reflection** (127)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 94.5 | 0.0 | 0.0 | 2.0 |
| three looks, same pose | 92.9 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 100.0 | 0.0 | 0.0 | 2.1 |
| sideways lean | 100.0 | 0.0 | 0.0 | 2.2 |
| lean, then turn | 100.0 | 0.0 | 0.0 | 2.2 |
| two views agree | 96.1 | 0.0 | 0.0 | 3.3 |

**lamp reflection near the dial** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 13.7 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 13.7 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 38.4 | 0.0 | 0.0 | 4.3 |
| sideways lean | 79.5 | 0.0 | 0.0 | 3.5 |
| lean, then turn | 79.5 | 0.0 | 0.0 | 3.8 |
| two views agree | 42.5 | 0.0 | 0.0 | 5.9 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 65.0 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 64.0 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 77.5 | 0.0 | 0.0 | 2.9 |
| sideways lean | 92.5 | 0.0 | 0.0 | 2.7 |
| lean, then turn | 92.5 | 0.0 | 0.0 | 2.8 |
| two views agree | 76.5 | 0.0 | 0.0 | 4.2 |
