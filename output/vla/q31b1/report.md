# Step 31B.1 feasibility screen (offline, repeat-0 traces of 31A2)

Tall-cylinder requests (46 x 70 mm): 512 (both hold arms; 4 stresses x 8 seeds)

## 1. Hold arm, failed with partner kept (should match the reviewer's repeat-0 column)

| category | n |
|---|---|
| placed_lost | 18 |
| fall | 0 |
| never_drove | 10 |
| wrong_first | 4 |
| lifted_not_placed | 29 |
| reached_not_lifted | 43 |
| other | 10 |
| total | 114 |

## 2. Acquisition cohort (drove, correctly tracked at handover, grasp site reached < 4 cm, robot-known grasp instant found)

436 requests: lifted 316, not lifted 120 (track at handover over all drove requests: {'target': 472, 'ambiguous': 8, 'other': 2})

### Timeline relative to the robot-known grasp instant (valid estimate, grip command rising, site < 10 cm; offline truth) [s]

| event | group | n with event | p10 | median | p90 |
|---|---|---|---|---|---|
| grasp site < 4 cm | not lifted | 120/120 | +0.06 | +0.16 | +0.77 |
| grasp site < 4 cm | lifted | 316/316 | +0.08 | +0.18 | +0.65 |
| first disturbance (>1 cm or >5 deg) | not lifted | 120/120 | +0.04 | +0.12 | +0.18 |
| first disturbance (>1 cm or >5 deg) | lifted | 316/316 | +0.03 | +0.10 | +0.18 |
| tip > 30 deg before 3 cm rise | not lifted | 104/120 | +0.20 | +0.64 | +1.24 |
| tip > 30 deg before 3 cm rise | lifted | 134/316 | +0.13 | +0.37 | +0.81 |
| scored lift | not lifted | 0/120 | | | |
| scored lift | lifted | 316/316 | +0.42 | +0.56 | +2.00 |

Not lifted, first disturbance BEFORE the grasp instant: 9/120; lifted: 17/316
Tipped > 30 deg before lift: not lifted 104/120, lifted 134/316

Hand reopened between the first closing command and the first disturbance: 251/436 (not lifted 81/120)

### Upper bound with a perfect predictor at the robot-known grasp instant (hold arm, partner kept)

| reaction budget | failures with that much warning before the first disturbance |
|---|---|
| 100 ms | 33/42 |
| 200 ms | 4/42 |
| 300 ms | 1/42 |

## 3. Predictability from robot-observable features (label: not lifted; grouped 5-fold by layout)

- **near20**: n = 436 (120 not lifted). Logistic CV AUC **0.629** [0.528, 0.721]; constant rule 0.5. Strongest single features (AUC): est_z 0.65, rel_z 0.40, est_drift 0.59, mask_px 0.58
- **close**: n = 436 (120 not lifted). Logistic CV AUC **0.667** [0.566, 0.755]; constant rule 0.5. Strongest single features (AUC): est_z 0.67, rel_z 0.38, est_drift 0.59, rel_y 0.41
- **close+0.2s**: n = 436 (120 not lifted). Logistic CV AUC **0.645** [0.556, 0.723]; constant rule 0.5. Strongest single features (AUC): est_z 0.64, rel_x 0.63, rel_z 0.39, age 0.57

## 4. Feasibility count (hold arm, failed tall cylinder with partner kept, reached-not-lifted, correct track)

A failure counts as *catchable* if the out-of-fold score at the decision instant exceeds the threshold that flags at most X% of lifted requests, AND its first true disturbance comes at least the reaction budget after the decision instant (or never occurs before lift failure). Successes flagged = possible damage from intervening.

| decision | false-alarm cap on lifted | budget [s] | catchable / candidates | lifted flagged |
|---|---|---|---|---|
| near20 | 5% | 0.10 | 3 / 43 | 16/316 |
| near20 | 5% | 0.20 | 3 / 43 | 16/316 |
| near20 | 5% | 0.30 | 3 / 43 | 16/316 |
| near20 | 10% | 0.10 | 6 / 43 | 32/316 |
| near20 | 10% | 0.20 | 6 / 43 | 32/316 |
| near20 | 10% | 0.30 | 6 / 43 | 32/316 |
| near20 | 20% | 0.10 | 12 / 43 | 63/316 |
| near20 | 20% | 0.20 | 12 / 43 | 63/316 |
| near20 | 20% | 0.30 | 11 / 43 | 63/316 |
| close | 5% | 0.10 | 5 / 43 | 16/316 |
| close | 5% | 0.20 | 2 / 43 | 16/316 |
| close | 5% | 0.30 | 1 / 43 | 16/316 |
| close | 10% | 0.10 | 6 / 43 | 32/316 |
| close | 10% | 0.20 | 2 / 43 | 32/316 |
| close | 10% | 0.30 | 1 / 43 | 32/316 |
| close | 20% | 0.10 | 11 / 43 | 63/316 |
| close | 20% | 0.20 | 2 / 43 | 63/316 |
| close | 20% | 0.30 | 1 / 43 | 63/316 |

Candidates not in the acquisition cohort (wrong/ambiguous track or no closure command): 1/43

Reviewer's illustrative bar: >= 31 repairable pairs per 1,024 for +3 pp (with zero regressions).
