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

## 2. Acquisition cohort (drove, correctly tracked at handover, grasp site reached < 4 cm, own closure command)

436 requests: lifted 316, not lifted 120 (track at handover over all drove requests: {'target': 472, 'ambiguous': 8, 'other': 2})

### Timeline relative to the robot's own closure-command onset (offline truth) [s]

| event | group | n with event | p10 | median | p90 |
|---|---|---|---|---|---|
| grasp site < 4 cm | not lifted | 120/120 | +0.14 | +1.04 | +1.38 |
| grasp site < 4 cm | lifted | 316/316 | +0.16 | +0.71 | +1.42 |
| first disturbance (>1 cm or >5 deg) | not lifted | 120/120 | +0.08 | +0.78 | +1.36 |
| first disturbance (>1 cm or >5 deg) | lifted | 316/316 | +0.04 | +0.18 | +1.35 |
| tip > 30 deg before 3 cm rise | not lifted | 104/120 | +0.22 | +1.36 | +2.21 |
| tip > 30 deg before 3 cm rise | lifted | 174/316 | +0.14 | +0.78 | +2.32 |
| scored lift | not lifted | 0/120 | | | |
| scored lift | lifted | 316/316 | +0.46 | +1.16 | +2.67 |

Not lifted, first disturbance BEFORE the closure command: 7/120; lifted: 15/316
Tipped > 30 deg before lift: not lifted 104/120, lifted 174/316

## 3. Predictability from robot-observable features (label: not lifted; grouped 5-fold by layout)

- **close-0.3s**: n = 277 (68 not lifted). Logistic CV AUC **0.560** [0.467, 0.662]; constant rule 0.5. Strongest single features (AUC): rel_z 0.38, rel_y 0.40, est_z 0.60, est_drift 0.58
- **close**: n = 436 (120 not lifted). Logistic CV AUC **0.648** [0.554, 0.733]; constant rule 0.5. Strongest single features (AUC): est_z 0.64, rel_z 0.36, valid_frac 0.42, rel_xy 0.56
- **close+0.3s**: n = 436 (120 not lifted). Logistic CV AUC **0.610** [0.501, 0.709]; constant rule 0.5. Strongest single features (AUC): rel_z 0.38, est_z 0.61, valid_frac 0.42, hand_err 0.45

## 4. Feasibility count (hold arm, failed tall cylinder with partner kept, reached-not-lifted, correct track)

A failure counts as *catchable* if the out-of-fold score at the decision instant exceeds the threshold that flags at most X% of lifted requests, AND its first true disturbance comes at least the reaction budget after the decision instant (or never occurs before lift failure). Successes flagged = possible damage from intervening.

| decision | false-alarm cap on lifted | budget [s] | catchable / candidates | lifted flagged |
|---|---|---|---|---|
| close-0.3s | 5% | 0.10 | 1 / 43 | 11/209 |
| close-0.3s | 5% | 0.20 | 1 / 43 | 11/209 |
| close-0.3s | 5% | 0.30 | 1 / 43 | 11/209 |
| close-0.3s | 10% | 0.10 | 2 / 43 | 20/209 |
| close-0.3s | 10% | 0.20 | 2 / 43 | 20/209 |
| close-0.3s | 10% | 0.30 | 2 / 43 | 20/209 |
| close-0.3s | 20% | 0.10 | 3 / 43 | 42/209 |
| close-0.3s | 20% | 0.20 | 3 / 43 | 42/209 |
| close-0.3s | 20% | 0.30 | 3 / 43 | 42/209 |
| close | 5% | 0.10 | 4 / 43 | 16/316 |
| close | 5% | 0.20 | 4 / 43 | 16/316 |
| close | 5% | 0.30 | 4 / 43 | 16/316 |
| close | 10% | 0.10 | 10 / 43 | 32/316 |
| close | 10% | 0.20 | 8 / 43 | 32/316 |
| close | 10% | 0.30 | 8 / 43 | 32/316 |
| close | 20% | 0.10 | 17 / 43 | 63/316 |
| close | 20% | 0.20 | 14 / 43 | 63/316 |
| close | 20% | 0.30 | 14 / 43 | 63/316 |

Candidates not in the acquisition cohort (wrong/ambiguous track or no closure command): 1/43

Reviewer's illustrative bar: >= 31 repairable pairs per 1,024 for +3 pp (with zero regressions).
