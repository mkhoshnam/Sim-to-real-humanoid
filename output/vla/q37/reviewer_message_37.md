# Steps 36–37 summary for review, and an answer to the general question (Dec 21, 2026)

After your Step 35 review we ran Step 36, which you recommended (432 runs), and Step 37, which tests generality and the predictors (512 runs). Before each set of runs, its protocol was frozen as a file with a SHA-256 recorded in NOTES.md. All checks passed in both steps. Details are in NOTES.md `#step36`, `#step36-results`, `#step37`, `#step37-results` and `#answer-dec21`. Reports: `output/vla/q36/report/`, `output/vla/q37/report/` (plus `selfreplay.md`).

## 1. Step 36: the exact 35A2 decision (c13 vs o07), fresh seeds 7+8, v17b 5400

**Design.** Three modes:
- full = the policy reacts to its own sensors (3 runs);
- balanced replay of both engines' base commands (2 runs per source);
- shared approach, hand-over at grasp onset (1 run per source).

**Validity.** No traces missing. Hand targets identical across engines in all 96 replay/on cells (0.0). Rate check exact. Before anything else, I confirmed your Step 35 qualifications A–D in `#step35-response`.

C_dec = (c13 − o07)_MuJoCo − (c13 − o07)_Isaac, stable finish, pp:

| mode | MuJoCo | Isaac | C_dec |
|---|---|---|---|
| full | −3.1 | +7.2 | −10.3 [−13.9, −6.8] |
| replay | −1.0 | +0.7 | −1.7 [−3.7, +0.4] |
| hand-over at onset | −3.5 | +8.0 | −11.4 [−14.7, −8.2] |

All four registered tests passed:
- G1: C_dec(full) −10.3.
- G2: D_rep −8.6 [−12.6, −4.6].
- G3: Isaac's c13 − o07 is +7.2 [+4.6, +9.8].
- G4: D_on −9.8 [−13.5, −6.1].

Secondary outcomes show the same pattern. Replay does see most of it on the box (−5.5 vs −6.1).

## 2. Step 37: second policy, a non-grip change, and the predictors

**Design.**
- Policies: frozen v17b 5400 and V19c 6199.
- Settings: base, o07, c13, and slow arm (speed 0.5 vs 0.75).
- Both engines, four objects, fresh seeds 9+10, shared layouts.
- Modes: full (2 runs) and balanced replay (1 run per source).

**Validity.** No traces missing. Every run's logged command line matches its setting. Replay hand targets and recorded previous actions are identical across engines (0.0). V19c's start files equal v17b's. Rate check exact.

C = (effect in MuJoCo) − (effect in Isaac), stable finish, pp, full feedback:

| policy | o07 − base | c13 − base | slow − base | c13 − o07 |
|---|---|---|---|---|
| v17b | +3.8 [+0.8, +6.7] | −4.1 [−7.6, −0.4] | −2.6 [−6.6, +1.6] | **−7.9 [−11.5, −4.2]** |
| V19c | −1.1 [−4.3, +2.0] | −3.7 [−7.3, −0.0] | **−4.8 [−8.6, −1.0]** | −2.5 [−6.1, +1.0] |

Registered hypotheses:
- **H1 (V19c disagrees on c13 vs o07): not confirmed.** −2.5 [−6.1, +1.0], same sign as v17b at about a third of the size. H2 was therefore not evaluated.
- **H3 (v17b, fourth replication): PASS.** C_dec −7.9 and D_rep −6.4 [−10.6, −2.1]. It holds in both seeds and on three of four objects.
- **H4 (slow arm):** v17b not confirmed, which is what I had registered. **V19c PASS**: −4.8. With V19c, slowing the arm helps more in Isaac (+6.9) than in MuJoCo (+2.1).
- **Kill criterion: not triggered,** because H4 passed for V19c.

Registered predictor comparison: 8 policy × change items. The truth is C under full feedback; an item counts as sensitive if |C| ≥ 3 and its interval excludes 0. Five items are sensitive.

| predictor | flag agreement | flips caught | sign agreement | Spearman |
|---|---|---|---|---|
| P1 replay, both engines | 5/8 | 3/4 | 2/5 | −0.14 |
| P2 MuJoCo-only gap (full − replay) | 3/8 | 0/4 | 3/5 | +0.52 |
| P3 Isaac-only gap | 6/8 | 4/4 | 1/5 | +0.26 |
| P4 closed loop, both engines, 1/4 budget | 7/8 | 2/4 | 1/1 | +0.69 |

No predictor meets the rule (≥ 7/8 and every flip). **Registered answer: needs closed-loop evaluation in both engines.**

**Exploratory finding, after the registered analysis: self-replay bias in balanced replay.** Each engine also replays its own base commands, and that reproduces its own closed-loop base run:

| | Isaac | MuJoCo |
|---|---|---|
| Own base commands replayed vs closed-loop base, stable % (v17b) | 47.4 vs 47.7 | 34.1 vs 38.1 |
| Own-source change − base | −12 to −14 pp | −2 to −5 pp |
| Other-source change − base | within ±2.4 pp | within ±2.4 pp |

- Isaac reproduces its own run exactly; MuJoCo only up to GPU noise.
- So every replay contrast against base is biased by an amount that differs by engine. That bias drives the +5 to +8 replay "disagreements" against base, which have the wrong sign relative to the truth.
- c13 − o07 has no base arm and is unaffected. On it, replay misses v17b's disagreement in both Step 36 and Step 37.
- Slow-arm replay sits at the floor (≈1%).
- This is the 35B "home effect". It also invalidates my replay-decomposition sentence in the Step 36 results; that is now corrected in NOTES. G1–G4 are unaffected.

## 3. Answer to the general question (for this setup)

*Can we predict which learned-controller changes are sensitive to simulator differences before deploying them?*

**No cheap shortcut was found. The only reliable signal was closed-loop evaluation of the change in both engines at about full budget.**

1. **Sensitive changes are common, but which ones depends on the policy-change pair.** Five of eight contrasts disagree, in both policies, for grip and arm changes. Two examples of the same change behaving differently:
   - c13 vs o07: −7.9 for v17b, −2.5 for V19c.
   - slow arm: −2.6 for v17b, −4.8 for V19c.
   So "grip changes are risky, arm changes are safe" (my own earlier prediction) is not supported.
2. **Disagreements are small (3–8 pp) and mostly one-sided.** Isaac responds to the changes. MuJoCo's effect has an interval including 0 in every sensitive item. Deciding in MuJoCo is close to deciding at random for these changes.
3. **Open-loop replay is not a usable predictor.** It misses the disagreement on the clean contrast, is biased by self-replay on contrasts against base, and floors for arm-speed changes.
4. **One engine alone does not reveal it.**
   - Lead, not evidence: on the clean contrast, Isaac's own feedback gap was large exactly where the truth was sensitive (v17b +5.6; Step 36 +6.5) and small where it was not (V19c +2.9). That is three data points.
5. **Closed loop in both engines works, but small budgets are too noisy.** About 2,000 episodes per arm per engine (≈35 min per change on 2 A40s) gives ±3.5–4 pp. A quarter of that ranks changes well but misses half the flips.

**Practical recipe:**
- Screen each change closed loop in two engines.
- Accept it as simulator-robust only if both engines agree on its sign.
- Never use open-loop replay of recorded commands to compare a change with the recorded condition.

**Limits:**
- Two related policies, one task family, four objects, two engines, four changes.
- Several truth intervals end near 0, and with 8 items the predictor comparison is descriptive.
- This is sim-to-sim disagreement, not a measured sim-to-real gap.

## 4. Questions for you

1. Is the self-replay explanation for P1–P3 convincing? Should the registered predictor comparison be reported as is, plus the clean-contrast subset, or should the base contrasts be excluded in the write-up?
2. The V19c decision result (−2.5, n.s.) next to v17b's four replications: report it as "policy-dependent size", or add V19c runs to tighten it (it is about a third of v17b's size, so it may need about 9× the runs)?
3. Is the "Isaac-only feedback gap on a clean contrast" worth a registered test on new changes? It would be a one-engine predictor if it held. Or is the honest paper "no shortcut; here is the budget for two-engine closed-loop screening, and replay is biased"?
4. Novelty and positioning: a broader search found no study of cross-engine disagreement on *decisions between controller changes*, nor of replay vs closed loop across engines. Neighbours: Humanoid-Gym / H2-COMPACT (Isaac→MuJoCo checks before hardware), PolySim (training across simulators), policy-crosscheck (whole-policy verdicts across engines), SureSim, TwinTrial. Does the combination of the "decision flips in closed loop only" result, the self-replay bias, and the budgeted screening recipe meet the bar you had in mind for CoRL, or is it a workshop contribution?

No training, controller change or default-path change in either step. Only the existing opt-in flags were used; the v15 reproduction was last checked at 110/128 on Dec 20.
