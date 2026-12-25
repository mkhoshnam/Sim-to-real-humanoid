# gauge2 on mujoco frames, easy2 (seeds 33000-33199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 97.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.5 | 0.7 | 0.5 | 2.1 |
| three looks, same pose | 69.5 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 84.0 | 0.6 | 0.5 | 2.6 |
| sideways lean | 91.0 | 0.5 | 0.5 | 2.5 |
| lean, then turn | 91.5 | 0.5 | 0.5 | 2.6 |
| two views agree | 85.5 | 0.0 | 0.0 | 3.9 |

**no lamp reflection** (128)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 89.8 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 89.1 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 97.7 | 0.0 | 0.0 | 2.2 |
| sideways lean | 96.9 | 0.0 | 0.0 | 2.3 |
| lean, then turn | 97.7 | 0.0 | 0.0 | 2.3 |
| two views agree | 96.1 | 0.0 | 0.0 | 3.5 |

**lamp reflection near the dial** (72)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 36.1 | 3.8 | 1.4 | 2.0 |
| three looks, same pose | 34.7 | 0.0 | 0.0 | 3.9 |
| second viewpoint | 59.7 | 2.3 | 1.4 | 3.3 |
| sideways lean | 80.6 | 1.7 | 1.4 | 2.9 |
| lean, then turn | 80.6 | 1.7 | 1.4 | 3.1 |
| two views agree | 66.7 | 0.0 | 0.0 | 4.6 |

**light face** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.5 | 0.7 | 0.5 | 2.1 |
| three looks, same pose | 69.5 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 84.0 | 0.6 | 0.5 | 2.6 |
| sideways lean | 91.0 | 0.5 | 0.5 | 2.5 |
| lean, then turn | 91.5 | 0.5 | 0.5 | 2.6 |
| two views agree | 85.5 | 0.0 | 0.0 | 3.9 |
