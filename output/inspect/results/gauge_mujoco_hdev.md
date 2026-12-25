# gauge on mujoco frames, hdev (seeds 40000-40199)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 79.0 %.

**all scenes** (200)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 42.0 | 3.6 | 1.5 | 2.5 |
| three looks, same pose | 40.0 | 2.5 | 1.0 | 4.1 |
| second viewpoint | 43.5 | 3.4 | 1.5 | 3.6 |
| sideways lean | 54.0 | 2.8 | 1.5 | 3.4 |

**no lamp reflection** (129)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 62.0 | 3.8 | 2.3 | 2.6 |
| three looks, same pose | 59.7 | 2.6 | 1.6 | 4.2 |
| second viewpoint | 62.8 | 3.7 | 2.3 | 3.1 |
| sideways lean | 62.8 | 3.7 | 2.3 | 3.1 |

**lamp reflection near the dial** (71)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 5.6 | 0.0 | 0.0 | 2.2 |
| three looks, same pose | 4.2 | 0.0 | 0.0 | 3.9 |
| second viewpoint | 8.5 | 0.0 | 0.0 | 4.5 |
| sideways lean | 38.0 | 0.0 | 0.0 | 3.9 |

**light face** (155)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 54.2 | 3.6 | 1.9 | 2.2 |
| three looks, same pose | 51.6 | 2.5 | 1.3 | 4.1 |
| second viewpoint | 56.1 | 3.4 | 1.9 | 3.4 |
| sideways lean | 69.7 | 2.8 | 1.9 | 3.1 |

**dark face** (45)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 0.0 | 0.0 | 0.0 | 3.5 |
| three looks, same pose | 0.0 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 0.0 | 0.0 | 0.0 | 4.3 |
| sideways lean | 0.0 | 0.0 | 0.0 | 4.3 |

**chrome bezel** (68)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 25.0 | 11.8 | 2.9 | 2.7 |
| three looks, same pose | 22.1 | 13.3 | 2.9 | 4.1 |
| second viewpoint | 25.0 | 11.8 | 2.9 | 4.0 |
| sideways lean | 30.9 | 9.5 | 2.9 | 3.9 |

**needle with tail** (73)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 38.4 | 3.6 | 1.4 | 2.5 |
| three looks, same pose | 38.4 | 3.6 | 1.4 | 4.1 |
| second viewpoint | 39.7 | 3.4 | 1.4 | 3.7 |
| sideways lean | 50.7 | 2.7 | 1.4 | 3.5 |
