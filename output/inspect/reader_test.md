# Gauge reader, test scenes (seeds 30000-30599)

A reading is wrong if it is off by more than 2 % of full scale.
Gauge geometrically visible in some lean: 100.0 % of scenes; a dial found: 97.7 %.

**all scenes** (600)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 63.8 | 0.3 | 0.2 | 2.1 |
| three looks, same pose | 63.3 | 0.0 | 0.0 | 4.1 |
| second viewpoint | 72.5 | 0.2 | 0.2 | 3.0 |

**no glare** (394)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 92.9 | 0.3 | 0.3 | 2.0 |
| three looks, same pose | 92.1 | 0.0 | 0.0 | 4.0 |
| second viewpoint | 96.4 | 0.3 | 0.3 | 2.1 |

**lamp reflection near the dial** (206)

| method | gives a reading % | wrong among readings % | wrong readings, % of scenes | frames per scene |
|---|---|---|---|---|
| one look | 8.3 | 0.0 | 0.0 | 2.3 |
| three looks, same pose | 8.3 | 0.0 | 0.0 | 4.2 |
| second viewpoint | 26.7 | 0.0 | 0.0 | 4.6 |
