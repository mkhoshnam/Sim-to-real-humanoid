# gauge3 on mujoco frames, easy2 (seeds 33000-33199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 99.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.0 | 0.7 | 0.5 | 2.0 |
| three looks, same pose | 71.5 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 85.5 | 0.6 | 0.5 | 2.6 |
| sideways lean | 92.5 | 0.5 | 0.5 | 2.5 |
| lean, then turn | 93.0 | 0.5 | 0.5 | 2.6 |
| two views agree | 87.0 | 0.0 | 0.0 | 3.9 |

**no lamp reflection** (128)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 89.8 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 90.6 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 98.4 | 0.0 | 0.0 | 2.2 |
| sideways lean | 97.7 | 0.0 | 0.0 | 2.3 |
| lean, then turn | 98.4 | 0.0 | 0.0 | 2.3 |
| two views agree | 96.9 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (72)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 37.5 | 3.7 | 1.4 | 2.0 |
| three looks, same pose | 37.5 | 0.0 | 0.0 | 3.9 |
| second viewpoint | 62.5 | 2.2 | 1.4 | 3.4 |
| sideways lean | 83.3 | 1.7 | 1.4 | 2.9 |
| lean, then turn | 83.3 | 1.7 | 1.4 | 3.2 |
| two views agree | 69.4 | 0.0 | 0.0 | 4.7 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 71.0 | 0.7 | 0.5 | 2.0 |
| three looks, same pose | 71.5 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 85.5 | 0.6 | 0.5 | 2.6 |
| sideways lean | 92.5 | 0.5 | 0.5 | 2.5 |
| lean, then turn | 93.0 | 0.5 | 0.5 | 2.6 |
| two views agree | 87.0 | 0.0 | 0.0 | 3.9 |
