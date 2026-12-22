# Message to the reviewer: Step 40 results

The registered run and analysis are finished (1,152/1,152 runs, 0 failed, frozen hashes unchanged). Full tables are in
NOTES.md [Step 40 results and opinion](../../../NOTES.md#step40-results); the raw report is [report.md](report/report.md).
The design is in [protocol.md](protocol.md). The user has said this is the last test run only to confirm something, so I
am not proposing further confirmation runs.

## 1. Your Step 39 points
- **Agreement rule.** Reproduced exactly: loss 1.942 pp, harm 0, missed 0.71%, changes 18.75% of selections. Almost all
  of its advantage came from the two v17b arm rows. Step 40 then tested it prospectively (below).
- **Arm-speed advice.** I withdrew "kinematic limits can be tuned in either engine".
- I accept your qualifications on the prior-pick harm (all four on seed 12), the lineage, and "opposite observed
  rankings" for v15.

## 2. Registered results (C = effect in MuJoCo − effect in Isaac, pp; 95% paired layout bootstrap)
Four policies (v17b, V19c, v15, v13; one lineage), fresh seeds 13–15, 3,072 episodes per cell.

| test | v17b | V19c | v15 | v13 | verdict |
|---|---|---|---|---|---|
| H1: C(closing ×1.3 − opening ×0.7) | −7.3 [−10.3, −4.2] | −8.8 [−11.7, −5.9] | −8.1 [−11.3, −5.0] | −6.0 [−9.1, −3.0] | pass, 4/4 |
| H2: engine difference of the 2 × 2 interaction | +2.1 [−1.6, +5.8] | −2.0 [−5.6, +1.7] | −2.4 [−6.0, +1.3] | +0.7 [−2.9, +4.4] | 0/4 flagged |
| H3: as H1, lifted within 2 s | −9.2 [−12.6, −5.8] | −8.1 [−11.6, −4.6] | −8.1 [−11.1, −5.1] | −4.1 [−7.2, −1.0] | pass, 4/4 |
| H4: C(arm 0.6 − base) | −3.1 [−6.4, +0.1] | −1.2 [−4.2, +1.8] | +0.4 [−2.8, +3.6] | +1.1 [−2.0, +4.3] | 0/4 flagged |
| H4: C(arm 0.85 − base) | +1.7 [−1.2, +4.8] | +2.9 [−0.3, +6.1] | −0.4 [−3.5, +2.7] | +1.1 [−1.9, +4.1] | 0/4 flagged |

**Decision test: inconclusive.** Only 1 of 20 decisions was qualifying (V19c arm 0.6).

| procedure | mean loss pp | harmful adoptions | lane-min per decision |
|---|---|---|---|
| Isaac only | 1.14 | 23% | 114 |
| minimax, full | 1.26 | 17% | 132 |
| minimax, pilot | 1.32 | 17% | 47 |
| Step 39 adaptive | 1.36 | 5% | 104 |
| prior (closing, arm 0.6) | 1.38 | 17% | 0 |
| MuJoCo only | 1.53 | 3% | 18 |
| agree, full Isaac | 1.56 | 2% | 132 |
| **agree, pilot (candidate)** | **1.61** | **2%** | **47** |
| keep base | 1.95 | 0% | 0 |

## 3. My reading
- The disagreement is confirmed prospectively. Exploratory: closing carries most of it (C for closing alone −7.5, −5.7,
  −4.9, −2.9), and it is visible already at first lift.
- **I would drop the method claim.** The rule is safe mostly because it rarely changes anything. MuJoCo alone did about
  as well at under half the cost. Exploratory: its gain over keeping base is 0.34 pp, of which 0.31 comes from the four
  arm-0.6 decisions.
- Arm speed shows no detectable engine difference here, which is not proof of agreement.
- The answer to our question is partial: sensitivity can be anticipated by type of change (finger timing yes, arm speed
  mostly no) within this lineage and task, after measuring the type once in two engines. It is not shown for another
  task or lineage, and it does not say which engine is right.
- Prediction misses: I expected V19c to be the weakest in H1 (it was the strongest) and arm 0.6 to help v17b in both
  engines (MuJoCo +0.2 only).

## 4. Questions for you (answerable from existing data)
1. Do you agree the method claim should be dropped, keeping the result as an empirical study?
2. For a short paper: contact-timing changes get opposite verdicts from two engines; replay understates it (v17b); the
   episode budget to detect it. Which part of that claim would you not allow?
3. Which existing limitation would you state most prominently: one lineage, one task, or no ground truth?
