# Step 32A · Can the robot see a grasp going bad before the lift? (offline observability study)

Features: robot-available only (own RGB-D mask shape features, delivered with 2-step latency; encoders, own hand command, FK grasp site, IMU, delivered estimate). Labels: simulator state, offline only. Decision at t_close + delay; only decisions before the object's 3 cm rise count.

## A. Outcomes per run (v17b unless named)

| run | n | kept | lifted | toppled before rise | sideways at rise | kept among toppled |
|---|---|---|---|---|---|---|
| is v17b_box46x46x70_s1 | 128 | 78 | 115 | 29 | 14 | 4/29 |
| is v17b_box46x46x70_s2 | 128 | 80 | 117 | 28 | 15 | 10/28 |
| is v17b_box54x54x58_s1 | 128 | 116 | 121 | 21 | 14 | 14/21 |
| is v17b_box54x54x58_s2 | 128 | 115 | 120 | 18 | 12 | 13/18 |
| is v17b_cyl46x58_s1 | 128 | 42 | 90 | 86 | 43 | 16/86 |
| is v17b_cyl46x58_s2 | 128 | 36 | 92 | 101 | 64 | 18/101 |
| is v17b_cyl46x70_lying_s1 | 127 | 21 | 113 | 127 | 93 | 21/127 |
| is v17b_cyl46x70_s1 | 128 | 36 | 87 | 81 | 29 | 6/81 |
| is v17b_cyl46x70_s2 | 128 | 32 | 88 | 85 | 38 | 8/85 |
| is v17b_cyl54x58_lying_s1 | 127 | 36 | 110 | 127 | 102 | 36/127 |
| is v17b_cyl54x58_s1 | 128 | 83 | 112 | 45 | 30 | 12/45 |
| is v17b_cyl54x58_s2 | 128 | 83 | 108 | 47 | 22 | 13/47 |
| is v17b_cyl54x70_s1 | 128 | 79 | 108 | 40 | 16 | 8/40 |
| is v17b_cyl54x70_s2 | 128 | 78 | 117 | 36 | 22 | 11/36 |
| is v19c_cyl46x58_s2 | 128 | 40 | 88 | 95 | 48 | 20/95 |
| is v19c_cyl46x70_s2 | 127 | 49 | 96 | 76 | 36 | 14/76 |
| mj v17b_box46x46x70_s1 | 127 | 99 | 112 | 38 | 14 | 22/38 |
| mj v17b_box46x46x70_s2 | 128 | 95 | 113 | 42 | 21 | 28/42 |
| mj v17b_box54x54x58_s1 | 128 | 99 | 121 | 17 | 12 | 11/17 |
| mj v17b_box54x54x58_s2 | 128 | 96 | 119 | 27 | 22 | 21/27 |
| mj v17b_cyl46x58_s1 | 127 | 12 | 96 | 93 | 62 | 7/93 |
| mj v17b_cyl46x58_s2 | 128 | 21 | 97 | 85 | 52 | 6/85 |
| mj v17b_cyl46x70_lying_s1 | 128 | 12 | 94 | 128 | 78 | 12/128 |
| mj v17b_cyl46x70_s1 | 127 | 28 | 94 | 79 | 29 | 12/79 |
| mj v17b_cyl46x70_s2 | 128 | 31 | 87 | 69 | 24 | 9/69 |
| mj v17b_cyl54x58_lying_s1 | 127 | 14 | 103 | 127 | 101 | 14/127 |
| mj v17b_cyl54x58_s1 | 127 | 72 | 107 | 32 | 20 | 3/32 |
| mj v17b_cyl54x58_s2 | 128 | 66 | 115 | 41 | 28 | 6/41 |
| mj v17b_cyl54x70_s1 | 127 | 70 | 111 | 35 | 14 | 9/35 |
| mj v17b_cyl54x70_s2 | 128 | 65 | 111 | 33 | 19 | 4/33 |
| mj v19c_cyl46x58_s2 | 128 | 19 | 98 | 84 | 54 | 8/84 |
| mj v19c_cyl46x70_s2 | 127 | 37 | 98 | 68 | 28 | 11/68 |

## B. Single shape features: toppled-before-rise vs not (AUC; upright starts, v17b, cylinders)

| engine | delay s | n | toppled | frame delivered | elev | Δelev | z extent ratio | Δz95 | n px ratio |
|---|---|---|---|---|---|---|---|---|---|
| mj | 0.1 | 1008 | 467 | 1.00 | 0.50 | 0.55 | 0.54 | 0.47 | 0.50 |
| mj | 0.2 | 1008 | 467 | 0.99 | 0.51 | 0.56 | 0.55 | 0.52 | 0.50 |
| mj | 0.3 | 1000 | 465 | 1.00 | 0.57 | 0.56 | 0.53 | 0.56 | 0.54 |
| mj | 0.4 | 834 | 441 | 0.98 | 0.63 | 0.60 | 0.56 | 0.56 | 0.51 |
| mj | 0.6 | 481 | 377 | 0.99 | 0.68 | 0.63 | 0.48 | 0.64 | 0.50 |
| is | 0.1 | 1008 | 511 | 0.99 | 0.48 | 0.54 | 0.57 | 0.59 | 0.45 |
| is | 0.2 | 1008 | 511 | 0.99 | 0.55 | 0.55 | 0.56 | 0.56 | 0.44 |
| is | 0.3 | 990 | 507 | 1.00 | 0.57 | 0.55 | 0.55 | 0.56 | 0.44 |
| is | 0.4 | 810 | 496 | 0.99 | 0.50 | 0.50 | 0.47 | 0.60 | 0.40 |
| is | 0.6 | 523 | 464 | 0.99 | 0.55 | 0.60 | 0.36 | 0.65 | 0.62 |

## B2. Observability of the current state: tilt > 45° now vs not (AUC of single shape features)

| engine | delay s | n | tilted now | elev | Δelev | z extent ratio (inv) | Δz95 (inv) |
|---|---|---|---|---|---|---|---|
| mj | 0.1 | 1517 | 90 | 0.88 | 0.77 | 0.64 | 0.54 |
| mj | 0.2 | 1516 | 155 | 0.70 | 0.69 | 0.64 | 0.58 |
| mj | 0.3 | 1489 | 268 | 0.71 | 0.68 | 0.61 | 0.59 |
| mj | 0.4 | 1160 | 265 | 0.68 | 0.59 | 0.56 | 0.65 |
| mj | 0.6 | 603 | 338 | 0.66 | 0.59 | 0.46 | 0.70 |
| is | 0.1 | 1512 | 122 | 0.80 | 0.64 | 0.62 | 0.64 |
| is | 0.2 | 1511 | 203 | 0.69 | 0.61 | 0.58 | 0.62 |
| is | 0.3 | 1437 | 289 | 0.64 | 0.59 | 0.57 | 0.61 |
| is | 0.4 | 1043 | 342 | 0.48 | 0.47 | 0.45 | 0.69 |
| is | 0.6 | 617 | 398 | 0.67 | 0.67 | 0.51 | 0.76 |

## C. Probe, label = toppled before rise (all upright objects incl. blocks; threshold at 10% false alarms on kept grasps of the training set)

| split | features | delay s | n | positives | AUC | caught | FA kept / kept | lead to rise s |
|---|---|---|---|---|---|---|---|---|
| mj s1 → mj s2 (fresh layouts) | P | 0.1 | 758 | 297 | 0.62 | 75 | 53/374 | 0.54 |
| mj s1 → mj s2 (fresh layouts) | S | 0.1 | 758 | 297 | 0.61 | 49 | 34/374 | 0.84 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.1 | 758 | 297 | 0.62 | 92 | 58/374 | 0.82 |
| mj s1 → mj s2 (fresh layouts) | P | 0.2 | 758 | 297 | 0.59 | 73 | 63/374 | 0.58 |
| mj s1 → mj s2 (fresh layouts) | S | 0.2 | 758 | 297 | 0.63 | 68 | 37/374 | 0.77 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.2 | 758 | 297 | 0.63 | 92 | 58/374 | 0.76 |
| mj s1 → mj s2 (fresh layouts) | P | 0.3 | 744 | 297 | 0.68 | 92 | 37/362 | 0.78 |
| mj s1 → mj s2 (fresh layouts) | S | 0.3 | 744 | 297 | 0.71 | 78 | 28/362 | 0.38 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.3 | 744 | 297 | 0.72 | 89 | 29/362 | 0.68 |
| mj s1 → mj s2 (fresh layouts) | P | 0.4 | 579 | 280 | 0.80 | 119 | 35/239 | 0.72 |
| mj s1 → mj s2 (fresh layouts) | S | 0.4 | 579 | 280 | 0.74 | 91 | 27/239 | 0.62 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.4 | 579 | 280 | 0.83 | 131 | 36/239 | 0.72 |
| is s1 → is s2 (fresh layouts) | P | 0.1 | 757 | 309 | 0.64 | 98 | 70/423 | 1.25 |
| is s1 → is s2 (fresh layouts) | S | 0.1 | 757 | 309 | 0.68 | 97 | 58/423 | 1.64 |
| is s1 → is s2 (fresh layouts) | PS | 0.1 | 757 | 309 | 0.71 | 117 | 68/423 | 1.36 |
| is s1 → is s2 (fresh layouts) | P | 0.2 | 757 | 309 | 0.71 | 108 | 79/423 | 1.05 |
| is s1 → is s2 (fresh layouts) | S | 0.2 | 757 | 309 | 0.68 | 94 | 57/423 | 1.54 |
| is s1 → is s2 (fresh layouts) | PS | 0.2 | 757 | 309 | 0.74 | 127 | 70/423 | 1.14 |
| is s1 → is s2 (fresh layouts) | P | 0.3 | 718 | 306 | 0.82 | 145 | 59/387 | 1.46 |
| is s1 → is s2 (fresh layouts) | S | 0.3 | 718 | 306 | 0.68 | 108 | 65/387 | 1.09 |
| is s1 → is s2 (fresh layouts) | PS | 0.3 | 718 | 306 | 0.83 | 149 | 52/387 | 1.46 |
| is s1 → is s2 (fresh layouts) | P | 0.4 | 525 | 293 | 0.87 | 88 | 20/235 | 1.54 |
| is s1 → is s2 (fresh layouts) | S | 0.4 | 525 | 293 | 0.76 | 108 | 28/235 | 1.04 |
| is s1 → is s2 (fresh layouts) | PS | 0.4 | 525 | 293 | 0.89 | 106 | 20/235 | 1.31 |
| mj s1 → is s2 (engine + layouts) | P | 0.1 | 757 | 309 | 0.47 | 49 | 48/423 | 1.09 |
| mj s1 → is s2 (engine + layouts) | S | 0.1 | 757 | 309 | 0.59 | 45 | 21/423 | 1.15 |
| mj s1 → is s2 (engine + layouts) | PS | 0.1 | 757 | 309 | 0.52 | 38 | 23/423 | 0.86 |
| mj s1 → is s2 (engine + layouts) | P | 0.2 | 757 | 309 | 0.57 | 119 | 117/423 | 0.90 |
| mj s1 → is s2 (engine + layouts) | S | 0.2 | 757 | 309 | 0.62 | 75 | 39/423 | 1.60 |
| mj s1 → is s2 (engine + layouts) | PS | 0.2 | 757 | 309 | 0.59 | 101 | 80/423 | 1.35 |
| mj s1 → is s2 (engine + layouts) | P | 0.3 | 718 | 306 | 0.73 | 112 | 54/387 | 0.88 |
| mj s1 → is s2 (engine + layouts) | S | 0.3 | 718 | 306 | 0.68 | 80 | 34/387 | 0.90 |
| mj s1 → is s2 (engine + layouts) | PS | 0.3 | 718 | 306 | 0.75 | 120 | 48/387 | 1.17 |
| mj s1 → is s2 (engine + layouts) | P | 0.4 | 525 | 293 | 0.77 | 174 | 63/235 | 1.12 |
| mj s1 → is s2 (engine + layouts) | S | 0.4 | 525 | 293 | 0.67 | 87 | 26/235 | 0.96 |
| mj s1 → is s2 (engine + layouts) | PS | 0.4 | 525 | 293 | 0.74 | 177 | 70/235 | 1.11 |
| is s1 → mj s2 (engine + layouts) | P | 0.1 | 758 | 297 | 0.60 | 176 | 174/374 | 0.98 |
| is s1 → mj s2 (engine + layouts) | S | 0.1 | 758 | 297 | 0.61 | 95 | 66/374 | 0.88 |
| is s1 → mj s2 (engine + layouts) | PS | 0.1 | 758 | 297 | 0.62 | 157 | 137/374 | 0.96 |
| is s1 → mj s2 (engine + layouts) | P | 0.2 | 758 | 297 | 0.61 | 73 | 59/374 | 0.74 |
| is s1 → mj s2 (engine + layouts) | S | 0.2 | 758 | 297 | 0.62 | 90 | 66/374 | 0.64 |
| is s1 → mj s2 (engine + layouts) | PS | 0.2 | 758 | 297 | 0.63 | 100 | 67/374 | 0.74 |
| is s1 → mj s2 (engine + layouts) | P | 0.3 | 744 | 297 | 0.67 | 102 | 64/362 | 0.82 |
| is s1 → mj s2 (engine + layouts) | S | 0.3 | 744 | 297 | 0.65 | 115 | 74/362 | 0.74 |
| is s1 → mj s2 (engine + layouts) | PS | 0.3 | 744 | 297 | 0.68 | 105 | 52/362 | 0.82 |
| is s1 → mj s2 (engine + layouts) | P | 0.4 | 579 | 280 | 0.56 | 110 | 85/239 | 0.74 |
| is s1 → mj s2 (engine + layouts) | S | 0.4 | 579 | 280 | 0.69 | 92 | 40/239 | 0.66 |
| is s1 → mj s2 (engine + layouts) | PS | 0.4 | 579 | 280 | 0.60 | 119 | 76/239 | 0.72 |
| mj s1 → mj V19c s2 (policy) | P | 0.1 | 248 | 149 | 0.58 | 29 | 3/56 | 0.56 |
| mj s1 → mj V19c s2 (policy) | S | 0.1 | 248 | 149 | 0.51 | 31 | 5/56 | 1.12 |
| mj s1 → mj V19c s2 (policy) | PS | 0.1 | 248 | 149 | 0.52 | 36 | 7/56 | 0.82 |
| mj s1 → mj V19c s2 (policy) | P | 0.2 | 248 | 149 | 0.63 | 36 | 5/56 | 0.57 |
| mj s1 → mj V19c s2 (policy) | S | 0.2 | 248 | 149 | 0.57 | 39 | 8/56 | 0.94 |
| mj s1 → mj V19c s2 (policy) | PS | 0.2 | 248 | 149 | 0.61 | 49 | 9/56 | 1.00 |
| mj s1 → mj V19c s2 (policy) | P | 0.3 | 248 | 149 | 0.64 | 43 | 6/56 | 0.47 |
| mj s1 → mj V19c s2 (policy) | S | 0.3 | 248 | 149 | 0.61 | 40 | 8/56 | 0.30 |
| mj s1 → mj V19c s2 (policy) | PS | 0.3 | 248 | 149 | 0.64 | 48 | 5/56 | 0.29 |
| mj s1 → mj V19c s2 (policy) | P | 0.4 | 223 | 144 | 0.73 | 54 | 6/44 | 0.80 |
| mj s1 → mj V19c s2 (policy) | S | 0.4 | 223 | 144 | 0.68 | 52 | 6/44 | 0.38 |
| mj s1 → mj V19c s2 (policy) | PS | 0.4 | 223 | 144 | 0.76 | 68 | 10/44 | 0.74 |
| is s1 → is V19c s2 (policy) | P | 0.1 | 249 | 165 | 0.57 | 43 | 17/89 | 0.92 |
| is s1 → is V19c s2 (policy) | S | 0.1 | 249 | 165 | 0.61 | 65 | 28/89 | 1.26 |
| is s1 → is V19c s2 (policy) | PS | 0.1 | 249 | 165 | 0.61 | 50 | 23/89 | 0.92 |
| is s1 → is V19c s2 (policy) | P | 0.2 | 248 | 164 | 0.61 | 49 | 21/89 | 0.80 |
| is s1 → is V19c s2 (policy) | S | 0.2 | 248 | 164 | 0.62 | 54 | 13/89 | 1.06 |
| is s1 → is V19c s2 (policy) | PS | 0.2 | 248 | 164 | 0.64 | 60 | 23/89 | 0.84 |
| is s1 → is V19c s2 (policy) | P | 0.3 | 247 | 163 | 0.75 | 88 | 23/89 | 1.00 |
| is s1 → is V19c s2 (policy) | S | 0.3 | 247 | 163 | 0.65 | 68 | 19/89 | 0.84 |
| is s1 → is V19c s2 (policy) | PS | 0.3 | 247 | 163 | 0.78 | 90 | 21/89 | 1.00 |
| is s1 → is V19c s2 (policy) | P | 0.4 | 226 | 159 | 0.86 | 51 | 11/77 | 0.86 |
| is s1 → is V19c s2 (policy) | S | 0.4 | 226 | 159 | 0.72 | 66 | 13/77 | 0.75 |
| is s1 → is V19c s2 (policy) | PS | 0.4 | 226 | 159 | 0.87 | 61 | 10/77 | 0.72 |

## C. Probe, label = not kept (all upright objects incl. blocks; threshold at 10% false alarms on kept grasps of the training set)

| split | features | delay s | n | positives | AUC | caught | FA kept / kept | lead to rise s |
|---|---|---|---|---|---|---|---|---|
| mj s1 → mj s2 (fresh layouts) | P | 0.1 | 758 | 384 | 0.55 | 78 | 53/374 | 0.65 |
| mj s1 → mj s2 (fresh layouts) | S | 0.1 | 758 | 384 | 0.61 | 51 | 32/374 | 0.64 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.1 | 758 | 384 | 0.61 | 107 | 57/374 | 0.72 |
| mj s1 → mj s2 (fresh layouts) | P | 0.2 | 758 | 384 | 0.51 | 70 | 60/374 | 0.52 |
| mj s1 → mj s2 (fresh layouts) | S | 0.2 | 758 | 384 | 0.61 | 76 | 40/374 | 0.72 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.2 | 758 | 384 | 0.58 | 95 | 75/374 | 0.77 |
| mj s1 → mj s2 (fresh layouts) | P | 0.3 | 744 | 382 | 0.62 | 105 | 59/362 | 0.77 |
| mj s1 → mj s2 (fresh layouts) | S | 0.3 | 744 | 382 | 0.65 | 118 | 54/362 | 0.58 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.3 | 744 | 382 | 0.65 | 143 | 65/362 | 0.77 |
| mj s1 → mj s2 (fresh layouts) | P | 0.4 | 579 | 340 | 0.64 | 137 | 50/239 | 0.72 |
| mj s1 → mj s2 (fresh layouts) | S | 0.4 | 579 | 340 | 0.65 | 106 | 36/239 | 0.70 |
| mj s1 → mj s2 (fresh layouts) | PS | 0.4 | 579 | 340 | 0.67 | 149 | 53/239 | 0.68 |
| is s1 → is s2 (fresh layouts) | P | 0.1 | 757 | 334 | 0.55 | 75 | 57/423 | 0.86 |
| is s1 → is s2 (fresh layouts) | S | 0.1 | 757 | 334 | 0.66 | 95 | 57/423 | 1.44 |
| is s1 → is s2 (fresh layouts) | PS | 0.1 | 757 | 334 | 0.66 | 98 | 50/423 | 1.24 |
| is s1 → is s2 (fresh layouts) | P | 0.2 | 757 | 334 | 0.57 | 92 | 90/423 | 0.88 |
| is s1 → is s2 (fresh layouts) | S | 0.2 | 757 | 334 | 0.63 | 89 | 61/423 | 1.46 |
| is s1 → is s2 (fresh layouts) | PS | 0.2 | 757 | 334 | 0.63 | 113 | 77/423 | 1.01 |
| is s1 → is s2 (fresh layouts) | P | 0.3 | 718 | 331 | 0.65 | 120 | 64/387 | 1.10 |
| is s1 → is s2 (fresh layouts) | S | 0.3 | 718 | 331 | 0.63 | 112 | 76/387 | 1.03 |
| is s1 → is s2 (fresh layouts) | PS | 0.3 | 718 | 331 | 0.67 | 134 | 61/387 | 1.09 |
| is s1 → is s2 (fresh layouts) | P | 0.4 | 525 | 290 | 0.70 | 103 | 37/235 | 1.46 |
| is s1 → is s2 (fresh layouts) | S | 0.4 | 525 | 290 | 0.66 | 113 | 40/235 | 1.00 |
| is s1 → is s2 (fresh layouts) | PS | 0.4 | 525 | 290 | 0.72 | 129 | 39/235 | 1.09 |
| mj s1 → is s2 (engine + layouts) | P | 0.1 | 757 | 334 | 0.50 | 20 | 11/423 | 1.10 |
| mj s1 → is s2 (engine + layouts) | S | 0.1 | 757 | 334 | 0.55 | 37 | 18/423 | 0.85 |
| mj s1 → is s2 (engine + layouts) | PS | 0.1 | 757 | 334 | 0.55 | 13 | 10/423 | 1.03 |
| mj s1 → is s2 (engine + layouts) | P | 0.2 | 757 | 334 | 0.52 | 100 | 95/423 | 1.16 |
| mj s1 → is s2 (engine + layouts) | S | 0.2 | 757 | 334 | 0.56 | 21 | 25/423 | 1.96 |
| mj s1 → is s2 (engine + layouts) | PS | 0.2 | 757 | 334 | 0.55 | 79 | 46/423 | 1.36 |
| mj s1 → is s2 (engine + layouts) | P | 0.3 | 718 | 331 | 0.61 | 158 | 124/387 | 0.84 |
| mj s1 → is s2 (engine + layouts) | S | 0.3 | 718 | 331 | 0.61 | 50 | 38/387 | 1.06 |
| mj s1 → is s2 (engine + layouts) | PS | 0.3 | 718 | 331 | 0.62 | 137 | 97/387 | 0.84 |
| mj s1 → is s2 (engine + layouts) | P | 0.4 | 525 | 290 | 0.65 | 169 | 86/235 | 0.94 |
| mj s1 → is s2 (engine + layouts) | S | 0.4 | 525 | 290 | 0.61 | 80 | 30/235 | 1.15 |
| mj s1 → is s2 (engine + layouts) | PS | 0.4 | 525 | 290 | 0.65 | 167 | 82/235 | 0.97 |
| is s1 → mj s2 (engine + layouts) | P | 0.1 | 758 | 384 | 0.52 | 162 | 135/374 | 0.51 |
| is s1 → mj s2 (engine + layouts) | S | 0.1 | 758 | 384 | 0.60 | 127 | 81/374 | 0.64 |
| is s1 → mj s2 (engine + layouts) | PS | 0.1 | 758 | 384 | 0.57 | 141 | 111/374 | 0.48 |
| is s1 → mj s2 (engine + layouts) | P | 0.2 | 758 | 384 | 0.52 | 103 | 94/374 | 0.38 |
| is s1 → mj s2 (engine + layouts) | S | 0.2 | 758 | 384 | 0.60 | 117 | 66/374 | 0.38 |
| is s1 → mj s2 (engine + layouts) | PS | 0.2 | 758 | 384 | 0.58 | 122 | 79/374 | 0.45 |
| is s1 → mj s2 (engine + layouts) | P | 0.3 | 744 | 382 | 0.58 | 119 | 78/362 | 0.78 |
| is s1 → mj s2 (engine + layouts) | S | 0.3 | 744 | 382 | 0.60 | 121 | 73/362 | 0.56 |
| is s1 → mj s2 (engine + layouts) | PS | 0.3 | 744 | 382 | 0.60 | 121 | 76/362 | 0.77 |
| is s1 → mj s2 (engine + layouts) | P | 0.4 | 579 | 340 | 0.56 | 154 | 89/239 | 0.65 |
| is s1 → mj s2 (engine + layouts) | S | 0.4 | 579 | 340 | 0.56 | 108 | 49/239 | 0.66 |
| is s1 → mj s2 (engine + layouts) | PS | 0.4 | 579 | 340 | 0.57 | 139 | 72/239 | 0.65 |
| mj s1 → mj V19c s2 (policy) | P | 0.1 | 248 | 192 | 0.54 | 41 | 5/56 | 1.04 |
| mj s1 → mj V19c s2 (policy) | S | 0.1 | 248 | 192 | 0.59 | 38 | 6/56 | 0.42 |
| mj s1 → mj V19c s2 (policy) | PS | 0.1 | 248 | 192 | 0.60 | 70 | 10/56 | 0.52 |
| mj s1 → mj V19c s2 (policy) | P | 0.2 | 248 | 192 | 0.56 | 31 | 6/56 | 0.92 |
| mj s1 → mj V19c s2 (policy) | S | 0.2 | 248 | 192 | 0.61 | 44 | 7/56 | 0.40 |
| mj s1 → mj V19c s2 (policy) | PS | 0.2 | 248 | 192 | 0.61 | 58 | 12/56 | 0.78 |
| mj s1 → mj V19c s2 (policy) | P | 0.3 | 248 | 192 | 0.62 | 80 | 15/56 | 0.40 |
| mj s1 → mj V19c s2 (policy) | S | 0.3 | 248 | 192 | 0.60 | 83 | 16/56 | 0.40 |
| mj s1 → mj V19c s2 (policy) | PS | 0.3 | 248 | 192 | 0.66 | 95 | 14/56 | 0.51 |
| mj s1 → mj V19c s2 (policy) | P | 0.4 | 223 | 179 | 0.65 | 97 | 9/44 | 0.69 |
| mj s1 → mj V19c s2 (policy) | S | 0.4 | 223 | 179 | 0.58 | 75 | 14/44 | 0.52 |
| mj s1 → mj V19c s2 (policy) | PS | 0.4 | 223 | 179 | 0.63 | 111 | 14/44 | 0.67 |
| is s1 → is V19c s2 (policy) | P | 0.1 | 249 | 160 | 0.51 | 37 | 10/89 | 0.78 |
| is s1 → is V19c s2 (policy) | S | 0.1 | 249 | 160 | 0.55 | 72 | 30/89 | 1.12 |
| is s1 → is V19c s2 (policy) | PS | 0.1 | 249 | 160 | 0.53 | 63 | 32/89 | 0.78 |
| is s1 → is V19c s2 (policy) | P | 0.2 | 248 | 159 | 0.51 | 45 | 30/89 | 0.60 |
| is s1 → is V19c s2 (policy) | S | 0.2 | 248 | 159 | 0.55 | 65 | 30/89 | 1.02 |
| is s1 → is V19c s2 (policy) | PS | 0.2 | 248 | 159 | 0.52 | 70 | 33/89 | 0.36 |
| is s1 → is V19c s2 (policy) | P | 0.3 | 247 | 158 | 0.59 | 74 | 34/89 | 0.76 |
| is s1 → is V19c s2 (policy) | S | 0.3 | 247 | 158 | 0.55 | 65 | 31/89 | 0.76 |
| is s1 → is V19c s2 (policy) | PS | 0.3 | 247 | 158 | 0.61 | 88 | 33/89 | 0.76 |
| is s1 → is V19c s2 (policy) | P | 0.4 | 226 | 149 | 0.61 | 59 | 17/77 | 0.90 |
| is s1 → is V19c s2 (policy) | S | 0.4 | 226 | 149 | 0.62 | 76 | 26/77 | 0.66 |
| is s1 → is V19c s2 (policy) | PS | 0.4 | 226 | 149 | 0.63 | 80 | 22/77 | 0.85 |