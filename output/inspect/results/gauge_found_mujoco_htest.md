# gauge_found on mujoco frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 100.0 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.5 | 6.4 | 5.0 | 1.6 |
| three looks, same pose | 77.2 | 5.5 | 4.2 | 3.6 |
| second viewpoint | 99.8 | 5.0 | 5.0 | 1.9 |
| sideways lean | 100.0 | 7.2 | 7.2 | 2.1 |
| lean, then turn | 100.0 | 7.2 | 7.2 | 2.1 |
| two views agree | 87.8 | 3.4 | 3.0 | 3.5 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 81.1 | 6.0 | 4.9 | 1.6 |
| three looks, same pose | 79.6 | 4.7 | 3.8 | 3.6 |
| second viewpoint | 100.0 | 4.9 | 4.9 | 1.8 |
| sideways lean | 100.0 | 6.4 | 6.4 | 2.0 |
| lean, then turn | 100.0 | 6.4 | 6.4 | 2.0 |
| two views agree | 88.7 | 3.4 | 3.0 | 3.4 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 73.3 | 7.1 | 5.2 | 1.7 |
| three looks, same pose | 72.6 | 7.1 | 5.2 | 3.7 |
| second viewpoint | 99.3 | 5.2 | 5.2 | 1.9 |
| sideways lean | 100.0 | 8.9 | 8.9 | 2.2 |
| lean, then turn | 100.0 | 8.9 | 8.9 | 2.2 |
| two views agree | 85.9 | 3.4 | 3.0 | 3.7 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 77.9 | 4.9 | 3.8 | 1.6 |
| three looks, same pose | 77.5 | 4.9 | 3.8 | 3.6 |
| second viewpoint | 100.0 | 3.8 | 3.8 | 1.9 |
| sideways lean | 100.0 | 5.9 | 5.9 | 2.1 |
| lean, then turn | 100.0 | 5.9 | 5.9 | 2.1 |
| two views agree | 86.5 | 2.4 | 2.1 | 3.5 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 80.2 | 10.1 | 8.1 | 1.6 |
| three looks, same pose | 76.6 | 7.1 | 5.4 | 3.6 |
| second viewpoint | 99.1 | 8.2 | 8.1 | 1.9 |
| sideways lean | 100.0 | 10.8 | 10.8 | 2.0 |
| lean, then turn | 100.0 | 10.8 | 10.8 | 2.0 |
| two views agree | 91.0 | 5.9 | 5.4 | 3.5 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.9 | 12.2 | 9.6 | 1.7 |
| three looks, same pose | 78.1 | 12.4 | 9.6 | 3.7 |
| second viewpoint | 100.0 | 9.6 | 9.6 | 1.9 |
| sideways lean | 100.0 | 12.3 | 12.3 | 2.2 |
| lean, then turn | 100.0 | 12.3 | 12.3 | 2.2 |
| two views agree | 86.0 | 6.1 | 5.3 | 3.6 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 78.1 | 9.6 | 7.5 | 1.6 |
| three looks, same pose | 77.4 | 8.8 | 6.8 | 3.6 |
| second viewpoint | 99.3 | 7.6 | 7.5 | 1.8 |
| sideways lean | 100.0 | 11.0 | 11.0 | 2.1 |
| lean, then turn | 100.0 | 11.0 | 11.0 | 2.1 |
| two views agree | 84.2 | 4.9 | 4.1 | 3.5 |
