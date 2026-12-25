# gauge on mujoco frames, htest (seeds 50000-50399)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 78.5 %.

**all scenes** (400)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 39.2 | 5.7 | 2.2 | 2.4 |
| three looks, same pose | 38.8 | 5.8 | 2.2 | 4.0 |
| second viewpoint | 46.0 | 5.4 | 2.5 | 3.4 |
| sideways lean | 54.2 | 5.5 | 3.0 | 3.3 |
| lean, then turn | 54.5 | 5.5 | 3.0 | 3.8 |
| two views agree | 43.5 | 5.7 | 2.5 | 4.7 |

**no lamp reflection** (265)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 55.5 | 5.4 | 3.0 | 2.3 |
| three looks, same pose | 54.7 | 5.5 | 3.0 | 3.9 |
| second viewpoint | 62.6 | 5.4 | 3.4 | 2.9 |
| sideways lean | 62.6 | 5.4 | 3.4 | 3.0 |
| lean, then turn | 62.6 | 5.4 | 3.4 | 3.3 |
| two views agree | 58.1 | 5.8 | 3.4 | 4.1 |

**lamp reflection near the dial** (135)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 7.4 | 10.0 | 0.7 | 2.5 |
| three looks, same pose | 7.4 | 10.0 | 0.7 | 4.0 |
| second viewpoint | 13.3 | 5.6 | 0.7 | 4.5 |
| sideways lean | 37.8 | 5.9 | 2.2 | 4.0 |
| lean, then turn | 38.5 | 5.8 | 2.2 | 4.8 |
| two views agree | 14.8 | 5.0 | 0.7 | 5.9 |

**light face** (289)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 54.0 | 5.8 | 3.1 | 2.1 |
| three looks, same pose | 53.3 | 5.8 | 3.1 | 4.0 |
| second viewpoint | 63.0 | 5.5 | 3.5 | 3.1 |
| sideways lean | 74.7 | 5.6 | 4.2 | 3.0 |
| lean, then turn | 74.7 | 5.6 | 4.2 | 3.4 |
| two views agree | 59.9 | 5.8 | 3.5 | 4.6 |

**dark face** (111)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 0.9 | 0.0 | 0.0 | 3.2 |
| three looks, same pose | 0.9 | 0.0 | 0.0 | 3.9 |
| second viewpoint | 1.8 | 0.0 | 0.0 | 4.3 |
| sideways lean | 0.9 | 0.0 | 0.0 | 4.3 |
| lean, then turn | 1.8 | 0.0 | 0.0 | 5.0 |
| two views agree | 0.9 | 0.0 | 0.0 | 5.0 |

**chrome bezel** (114)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 32.5 | 21.6 | 7.0 | 2.4 |
| three looks, same pose | 32.5 | 24.3 | 7.9 | 4.1 |
| second viewpoint | 37.7 | 20.9 | 7.9 | 3.8 |
| sideways lean | 41.2 | 19.1 | 7.9 | 3.8 |
| lean, then turn | 41.2 | 19.1 | 7.9 | 4.6 |
| two views agree | 34.2 | 23.1 | 7.9 | 5.3 |

**needle with tail** (146)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 33.6 | 6.1 | 2.1 | 2.5 |
| three looks, same pose | 33.6 | 6.1 | 2.1 | 3.9 |
| second viewpoint | 38.4 | 7.1 | 2.7 | 3.5 |
| sideways lean | 48.6 | 7.0 | 3.4 | 3.4 |
| lean, then turn | 48.6 | 7.0 | 3.4 | 3.9 |
| two views agree | 35.6 | 7.7 | 2.7 | 4.8 |
