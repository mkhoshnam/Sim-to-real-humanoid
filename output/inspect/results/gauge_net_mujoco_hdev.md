# gauge_net on mujoco frames, hdev (seeds 40000-40199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 96.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 83.0 | 1.8 | 1.5 | 2.2 |
| three looks, same pose | 82.5 | 1.2 | 1.0 | 4.1 |
| second viewpoint | 92.5 | 1.6 | 1.5 | 2.4 |
| sideways lean | 93.5 | 2.1 | 2.0 | 2.5 |
| lean, then turn | 94.0 | 2.1 | 2.0 | 2.5 |
| two views agree | 87.0 | 0.6 | 0.5 | 3.7 |

**no lamp reflection** (129)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 87.6 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 86.8 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 94.6 | 0.0 | 0.0 | 2.4 |
| sideways lean | 95.3 | 0.0 | 0.0 | 2.5 |
| lean, then turn | 95.3 | 0.0 | 0.0 | 2.6 |
| two views agree | 88.4 | 0.0 | 0.0 | 3.7 |

**lamp reflection near the dial** (71)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 74.6 | 5.7 | 4.2 | 2.1 |
| three looks, same pose | 74.6 | 3.8 | 2.8 | 4.0 |
| second viewpoint | 88.7 | 4.8 | 4.2 | 2.5 |
| sideways lean | 90.1 | 6.2 | 5.6 | 2.5 |
| lean, then turn | 91.5 | 6.2 | 5.6 | 2.5 |
| two views agree | 84.5 | 1.7 | 1.4 | 3.7 |

**light face** (155)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 83.9 | 1.5 | 1.3 | 2.1 |
| three looks, same pose | 83.9 | 0.8 | 0.6 | 4.1 |
| second viewpoint | 94.8 | 1.4 | 1.3 | 2.4 |
| sideways lean | 95.5 | 2.0 | 1.9 | 2.5 |
| lean, then turn | 96.1 | 2.0 | 1.9 | 2.5 |
| two views agree | 89.7 | 0.7 | 0.6 | 3.7 |

**dark face** (45)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 80.0 | 2.8 | 2.2 | 2.5 |
| three looks, same pose | 77.8 | 2.9 | 2.2 | 4.2 |
| second viewpoint | 84.4 | 2.6 | 2.2 | 2.6 |
| sideways lean | 86.7 | 2.6 | 2.2 | 2.6 |
| lean, then turn | 86.7 | 2.6 | 2.2 | 2.6 |
| two views agree | 77.8 | 0.0 | 0.0 | 3.7 |

**chrome bezel** (68)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 86.8 | 3.4 | 2.9 | 2.2 |
| three looks, same pose | 88.2 | 3.3 | 2.9 | 4.2 |
| second viewpoint | 97.1 | 3.0 | 2.9 | 2.4 |
| sideways lean | 97.1 | 3.0 | 2.9 | 2.5 |
| lean, then turn | 98.5 | 3.0 | 2.9 | 2.5 |
| two views agree | 92.6 | 1.6 | 1.5 | 3.7 |

**needle with tail** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 82.2 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 82.2 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 90.4 | 0.0 | 0.0 | 2.4 |
| sideways lean | 91.8 | 0.0 | 0.0 | 2.5 |
| lean, then turn | 91.8 | 0.0 | 0.0 | 2.5 |
| two views agree | 84.9 | 0.0 | 0.0 | 3.6 |
