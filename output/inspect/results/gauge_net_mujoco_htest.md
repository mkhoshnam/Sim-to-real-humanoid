# gauge_net on mujoco frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 98.0 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 79.5 | 0.6 | 0.5 | 2.0 |
| three looks, same pose | 78.2 | 0.3 | 0.2 | 4.0 |
| second viewpoint | 90.8 | 0.8 | 0.8 | 2.4 |
| sideways lean | 94.2 | 0.5 | 0.5 | 2.4 |
| lean, then turn | 94.2 | 0.5 | 0.5 | 2.5 |
| two views agree | 88.0 | 0.3 | 0.2 | 3.7 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 87.5 | 0.0 | 0.0 | 2.0 |
| three looks, same pose | 87.2 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 95.1 | 0.0 | 0.0 | 2.2 |
| sideways lean | 96.2 | 0.0 | 0.0 | 2.2 |
| lean, then turn | 96.2 | 0.0 | 0.0 | 2.3 |
| two views agree | 91.3 | 0.0 | 0.0 | 3.4 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 63.7 | 2.3 | 1.5 | 2.2 |
| three looks, same pose | 60.7 | 1.2 | 0.7 | 4.1 |
| second viewpoint | 82.2 | 2.7 | 2.2 | 2.8 |
| sideways lean | 90.4 | 1.6 | 1.5 | 2.7 |
| lean, then turn | 90.4 | 1.6 | 1.5 | 2.8 |
| two views agree | 81.5 | 0.9 | 0.7 | 4.2 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 81.0 | 0.9 | 0.7 | 2.0 |
| three looks, same pose | 81.0 | 0.4 | 0.3 | 4.0 |
| second viewpoint | 92.4 | 1.1 | 1.0 | 2.4 |
| sideways lean | 95.2 | 0.7 | 0.7 | 2.4 |
| lean, then turn | 95.2 | 0.7 | 0.7 | 2.4 |
| two views agree | 88.6 | 0.4 | 0.3 | 3.7 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 75.7 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 71.2 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 86.5 | 0.0 | 0.0 | 2.6 |
| sideways lean | 91.9 | 0.0 | 0.0 | 2.5 |
| lean, then turn | 91.9 | 0.0 | 0.0 | 2.6 |
| two views agree | 86.5 | 0.0 | 0.0 | 3.8 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.9 | 1.1 | 0.9 | 2.2 |
| three looks, same pose | 79.8 | 1.1 | 0.9 | 4.1 |
| second viewpoint | 92.1 | 1.0 | 0.9 | 2.6 |
| sideways lean | 96.5 | 0.9 | 0.9 | 2.5 |
| lean, then turn | 96.5 | 0.9 | 0.9 | 2.6 |
| two views agree | 89.5 | 1.0 | 0.9 | 3.8 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 80.1 | 0.0 | 0.0 | 2.1 |
| three looks, same pose | 78.8 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 91.1 | 0.8 | 0.7 | 2.4 |
| sideways lean | 95.2 | 0.0 | 0.0 | 2.4 |
| lean, then turn | 95.2 | 0.0 | 0.0 | 2.4 |
| two views agree | 89.0 | 0.0 | 0.0 | 3.7 |
