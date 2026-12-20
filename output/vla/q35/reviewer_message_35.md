# Step 35 summary for review (Dec 20, 2026)

Since your Step 34 review we ran 35A, 35A2, 35B and 35C, 600 runs in total. Each protocol was written into NOTES.md before its runs. Details: NOTES.md `#step35a` … `#step35c-results`; reports in `output/vla/q35/report_{a,a2,b,c,c0}/`.

## 1. What we did and what came out

**35A: closing vs opening rate (seed 4, 168 runs).** Your design: separate closing and opening scales, both engines, 7 conditions.
- H1 not confirmed. On stable finish, closing and opening contribute about equally (C_close −8.7, C_open −7.4).
- H2 confirmed: the both-scaled contrast is −14.9 [−19.9, −10.2], the 3rd replication of the grip-rate disagreement.
- H3 confirmed: for sustained lift the closing rate alone carries it (C_close −17.4 [−23.2, −11.7], C_open −1.1).
- Same-layout regret: not claimed (biased). Disjoint-split regret: 5.9 [−0.7, 11.7], not established.

**35A2: held-out decision test on fresh layouts (seeds 5+6, 144 runs).** MuJoCo's pick (slower opening, o07) vs Isaac's pick (faster closing, c13), both fixed on seed 4.
- D1 and D4 confirmed: following MuJoCo's pick costs 5.6 [3.2, 7.8] pp stable finish in Isaac. This is our first evidence on untouched layouts that a decision made in one simulator costs performance in the other.
- MuJoCo's own preference for o07 is weak on stable finish (+2.1 [−0.3, +4.6]; D2 and D3 not confirmed) but clear on kept (+4.5 [2.1, 6.9]). On kept and sustained lift the engines rank the two picks in opposite order.

**35B: open-loop replay, no policy feedback (96 runs).** The 35A base actions (sources M = MuJoCo, I = Isaac) are replayed in both engines under closing ×0.7 / 1.0 / 1.3.
- Validity: identical hand targets in both engines; exact rate check.
- B1 not confirmed, clearly: the closing-rate effect on sustained lift is +27.3 in MuJoCo vs +26.9 in Isaac, C_close +0.4 [−4.0, +4.7]. The CI excludes the registered −5.
- The arm-response gap under identical commands is a constant 1.7–3.6 cm, independent of the rate.
- Side finding ("home effect"): commands work best in the engine they were recorded in, and the rate effect on finish measures is larger there. With a single source this produces a spurious disagreement of either sign (M +9.5, I −12.5 on stable finish); pooled over sources it cancels.

**35C: hand-over test (192 runs).** Identical recorded commands in both engines up to a per-env switch step, then the frozen policy acts.
- Two switch points, defined only from the policy's own recorded grip commands: on = start of the first grasp attempt; end = end of it.
- Validity: identical hand targets before the switch, and the policy takes over in 96–100% of envs.
- F1 confirmed: with a shared approach, C_close = −19.1 [−23.4, −15.0]. It holds for both sources and all four objects.
- F2 confirmed: sharing the first grasp too removes +11.6 [+6.2, +17.2] pp of it. A residual of −7.5 [−11.9, −3.1] remains, coming from the retries.

| policy in control | MuJoCo c13 − c07 | Isaac c13 − c07 | C_close (sustained lift) |
|---|---|---|---|
| whole episode (35A) | −6.5 | +10.9 | −17.4 [−23.2, −11.7] |
| from the first grasp (35C on) | −6.3 | +12.8 | −19.1 [−23.4, −15.0] |
| after the first grasp (35C end) | +6.2 | +13.6 | −7.5 [−11.9, −3.1] |
| never (35B open loop) | +27.3 | +26.9 | +0.4 [−4.0, +4.7] |

- The disagreement carries to stable finish and kept, but not to tipping before lift. Both engines tip less with faster closing by similar amounts at every hand-over point.
- Exploratory attempt breakdown:
  - On the first grasp, with feedback, Isaac turns faster closing into more first-attempt lifts (+11.8) and MuJoCo does not (+1.7).
  - After a shared first attempt, MuJoCo's retries recover slow-closing failures better (+39.5 vs +29.8 pp).
- Most of the change across hand-over points is on the MuJoCo side (+27 → +6 → −6). Isaac stays at +11 to +14 whatever the amount of feedback.

## 2. What we conclude (and what we do not)

1. The decision-relevant disagreement between MuJoCo and Isaac on this intervention is created by the closed-loop interaction of the policy with each engine. It has two stages, the first grasp (about 60%) and the retries (about 40%). Open-loop, with identical commands, the engines agree.
2. Consequence for the research question: open-loop or system-identification-style checks of an intervention would declare the simulators consistent. Detection of misleading sim-based decisions needs closed-loop tests.
3. A decision taken in one simulator costs measurable performance in the other on held-out layouts (35A2: 5.6 pp), but the effects are modest (3–8 pp). Selection regret is still not established.
4. We make no claim about which engine is closer to reality (no hardware in this phase).

## 3. Corrections since your last review (all recorded in NOTES)

- `--grasp_rate` scales closing and opening; it was mislabelled "closing rate" in 34E/34E2. This was your finding, and 35A was built on it.
- v15 default-path check after the `--replay` flag: first 101/128 (below 105–110). Back-to-back control on idle GPUs: current file 106, untouched old file 107 → Isaac variation, PASS. After `--replay_switch`: 110/128. Earlier "identical" wording corrected: only totals matched, never per-seed counts.
- Attempt definition: a first pass counted start-up grip blips (2–5 steps) as attempts and wrongly suggested a pure retry effect. Corrected to closing runs ≥ 10 steps (run lengths are bimodal); 35C was designed on the corrected analysis.
- The 35A rate-check table could not be reproduced with the script as it stood, because MuJoCo logs the post-reset hand target on an env's last alive step. Function fixed; regenerated report identical.

## 4. Questions for you

1. **Next direction.** The registered 35C rule points to "which observation carries the first-grasp feedback" (offline sensitivity of the policy on recorded observations: finger encoders vs camera estimate vs arm state, then an online test if warranted). The alternative is to move to the detect-and-reduce half of the research question, e.g. a cheap closed-loop screening test that flags an intervention as engine-sensitive before adoption, scored by how well it predicts the held-out cross-engine cost (35A2-style). Which do you see as more valuable for the paper, or both in sequence?
2. **Generality.** All mechanism evidence is for one intervention family (grip rate) and one policy (v17b 5400). Should the next confirmatory step include a second intervention (e.g. the slower arm from 34E) or a second policy (V19c) before deeper mechanism work?
3. **Regret.** Is the held-out cost (35A2) sufficient as the decision-level evidence, or should we invest in a properly powered regret estimate (more seeds, disjoint selection and evaluation)?
4. **Framing.** Is "the disagreement that misleads decisions exists only in closed loop" a claim you would put in the paper's headline, given it is shown for one intervention family so far?
