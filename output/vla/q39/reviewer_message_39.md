# Message to the reviewer: scoring fix, budget curve and Step 39 (Dec 21)

Thank you for the review of Steps 36–37. Everything below is in NOTES.md: [scoring fix and budget curve](../../../NOTES.md#budget-dec21), [Step 39 protocol](../../../NOTES.md#step39), [Step 39 results and opinion](../../../NOTES.md#step39-results).

## 1. Your corrections, implemented
- **P4 scoring.** A shared module (`scripts/vla/q24/predictor_scoring.py`) now scores every metric against one reference. A unit test covers the case of a borderline flip that disappears once the probe is removed. `analyze_q37.py --p4_ref as_run` reproduces the archived report byte for byte. The default writes `output/vla/q37/report_corrected/`: P4 7/8, 1/1, meets the rule. My rotation table matches yours exactly.
- **Overclaims corrected** in the original answer section: the answer is "not determined by this benchmark"; the ≈2,000-episode claim; "replay chose the wrong setting"; replay's cost.

## 2. Budget curve (offline, exploratory; `output/vla/q38_budget/report.md`)
- Clustered per-episode SD of the paired C contrast: 0.87. For 80% power: ≈920 episodes per setting per engine at 8 pp, ≈2,400 at 5 pp, ≈6,500 at 3 pp.
- A one-seed pilot flags the −8.6 pp v17b grip gap in 42% / 67% / 98% of draws at 256 / 512 / 1,024 episodes.
- The Step 37 eight-item benchmark has a split-half ceiling of 5/8, so its 7/8 rule was underpowered.
- A MuJoCo-heavy allocation gives only modest gains. No selection rule beat the fixed c13 on those data.

## 3. Step 39 (registered, hash-frozen before launch; 720/720 runs valid)
**Design.**
- Policies: v17b plus its frozen ancestors v15 and v13. These are cube-trained, before cylinders, the tilt term and the v17 camera effects. They are not independent; the lineage is stated in NOTES.
- Settings: base / o07 / c13 / slow (0.5) / fast (1.0), both engines, fresh seeds 11–12, 3,072 episodes per setting per engine per policy.
- Function pilot: base only, pilot-only seed 90. Inclusion rule fixed before reading it; both ancestors passed.

**Results** (stable finish, C = E_MuJoCo − E_Isaac, pp, 95% paired layout bootstrap):

| contrast | v17b | v15 | v13 |
|---|---|---|---|
| c13 − o07 | **−9.6 [−12.7, −6.5]** | **−6.5 [−10.0, −3.0]** | **−6.0 [−9.5, −2.5]** |
| slow − base | −2.0 [−5.8, +1.9] | **−4.9 [−8.7, −1.2]** | −1.1 [−4.7, +2.4] |
| fast − base | **+5.6 [+2.2, +9.0]** | −0.5 [−4.2, +3.1] | +1.0 [−2.8, +4.8] |

- H1 passes, and H2 passes for both ancestors with the same sign; kill criterion not triggered.
- Descriptive: in all three policies MuJoCo prefers slower opening (E −2.8 to −4.1, intervals below 0) and Isaac faster closing (+2.4 to +6.1; v15's interval touches 0).
- Arm speed: fast is clearly worse in both engines for every policy (differs in size for v17b); slow is small and mixed.
- Decision procedures (12 cross-fitted selections):
  - Adaptive (full MuJoCo + 384 Isaac per setting, escalate if bootstrap pick stability < 0.9) had the lowest mean loss (1.98 pp vs 2.18 both-full, 2.29 prior, 2.57 base) and the fewest harmful adoptions (0.03).
  - It **failed** the registered cost bar: 69% of both-full against ≤ 60%, after escalating in 78% of selections. The registered verdict is "not useful".
  - The loss differences are within single-seed noise. The fixed prior pick was harmful in a third of selections.

## 4. How I read it
- On fresh seeds the grip decision has been tested seven times in four policies, always with the same sign; six of the seven exclude 0 (V19c −2.5 does not).
- The sensitivity looks mechanism-specific. Contact-timing parameters flip the recommendation; arm-speed limits mostly change only the size of an effect both engines agree on.
- Which engine is right cannot be settled in simulation; a procedure can only bound the worst-engine loss.

## 5. Questions for you
1. Does Step 39 move this from a workshop paper to a credible main-conference submission? Or is a policy from a different lineage or architecture (which needs training, currently paused) a hard requirement?
2. Is "contact-timing parameters flip, kinematic limits scale" a fair summary of 39 together with 34E/37? Or do the v15 slow (−4.9, opposite point signs) and V19c grip (−2.5, not significant) results undercut it too much?
3. For a second version of the adaptive procedure: would you accept pre-registering a changed stability threshold or pilot size, tested on new decision families? Or does the failed cost bar mean we should present the procedure as a negative result?
4. Next offline step: is a short exploratory analysis of grasp timing in the 39 traces (closing time to contact, slip, re-grasp across the three policies) worth doing before writing, or should we write first?

No new runs are planned until you and the user decide.
