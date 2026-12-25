# gauge_net on isaac frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 94.8 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 72.0 | 0.7 | 0.5 | 2.1 |
| three looks, same pose | 71.2 | 0.4 | 0.2 | 4.0 |
| second viewpoint | 82.8 | 1.2 | 1.0 | 2.6 |
| sideways lean | 86.8 | 1.2 | 1.0 | 2.6 |
| lean, then turn | 88.0 | 1.1 | 1.0 | 2.7 |
| two views agree | 79.0 | 0.3 | 0.2 | 3.9 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 85.3 | 0.9 | 0.8 | 2.0 |
| three looks, same pose | 82.3 | 0.5 | 0.4 | 4.0 |
| second viewpoint | 90.9 | 0.8 | 0.8 | 2.3 |
| sideways lean | 89.8 | 0.8 | 0.8 | 2.3 |
| lean, then turn | 91.3 | 0.8 | 0.8 | 2.5 |
| two views agree | 85.7 | 0.4 | 0.4 | 3.6 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 45.9 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 49.6 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 66.7 | 2.2 | 1.5 | 3.3 |
| sideways lean | 80.7 | 1.8 | 1.5 | 3.0 |
| lean, then turn | 81.5 | 1.8 | 1.5 | 3.2 |
| two views agree | 65.9 | 0.0 | 0.0 | 4.5 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 70.6 | 0.5 | 0.3 | 2.1 |
| three looks, same pose | 68.9 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 82.0 | 1.3 | 1.0 | 2.6 |
| sideways lean | 85.1 | 1.2 | 1.0 | 2.6 |
| lean, then turn | 86.5 | 1.2 | 1.0 | 2.8 |
| two views agree | 77.9 | 0.0 | 0.0 | 3.9 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 75.7 | 1.2 | 0.9 | 2.1 |
| three looks, same pose | 77.5 | 1.2 | 0.9 | 4.1 |
| second viewpoint | 84.7 | 1.1 | 0.9 | 2.7 |
| sideways lean | 91.0 | 1.0 | 0.9 | 2.5 |
| lean, then turn | 91.9 | 1.0 | 0.9 | 2.6 |
| two views agree | 82.0 | 1.1 | 0.9 | 3.9 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 73.7 | 2.4 | 1.8 | 2.3 |
| three looks, same pose | 72.8 | 1.2 | 0.9 | 4.2 |
| second viewpoint | 86.0 | 3.1 | 2.6 | 2.8 |
| sideways lean | 89.5 | 3.9 | 3.5 | 2.7 |
| lean, then turn | 91.2 | 3.8 | 3.5 | 2.8 |
| two views agree | 82.5 | 1.1 | 0.9 | 4.0 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 69.9 | 2.0 | 1.4 | 2.1 |
| three looks, same pose | 69.9 | 1.0 | 0.7 | 4.0 |
| second viewpoint | 81.5 | 3.4 | 2.7 | 2.7 |
| sideways lean | 89.0 | 2.3 | 2.1 | 2.6 |
| lean, then turn | 89.7 | 2.3 | 2.1 | 2.7 |
| two views agree | 80.8 | 0.8 | 0.7 | 3.9 |
