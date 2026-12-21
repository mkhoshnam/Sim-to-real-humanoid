# Step 37 protocol: does "replay misses the cross-engine decision disagreement" generalise, and can it be predicted cheaply?

Written Dec 20, 2026, before any Step 37 run. Frozen by SHA-256 in NOTES.md #step37 before launch.

## Question
The general question: *can we predict which learned-controller changes are sensitive to simulator differences before
deploying them?* Steps 35A–36 answered it for one policy (v17b 5400) and one decision family (grip rates): the two engines
pick opposite settings under full feedback, balanced open-loop replay misses it, and handing control to the policy at grasp
onset restores it. Step 37 tests (a) a second frozen policy (V19c 6199), (b) a change that does not act on the grip (slower
arm), (c) a fourth replication for v17b on fresh layouts, and (d) registers in advance how cheap predictors are scored
against the closed-loop truth (offline analysis "Step 38", no extra runs).

## Design (fixed)
- Policies: v17b `model_5400` (`output/deploy/v17b5400`) and V19c `model_6199` (`output/deploy/v19c6199`), both frozen, same
  63-input observation layout. Nothing is trained or modified.
- Settings: `base` (arm speed 0.75, symmetric grip rate), `o07` (opening ×0.7), `c13` (closing ×1.3), `slow` (arm speed 0.5).
  o07 / c13 exactly as Steps 35A2 / 36; slow exactly as Step 34E / 34E2.
- Engines: MuJoCo Warp (`mj_grasp_q31b.py`, Step 34B matched flags) and Isaac/PhysX (`run_policy.py`), as Step 36.
- Objects: cyl46x70, cyl46x58, cyl54x58, box46x46x70. Fresh layout seeds 9 and 10 (never used before), 128 layouts each.
  Isaac starts from the v17b MuJoCo base run-1 start file of the same seed/object for both policies, so all cells share
  layouts.
- Modes:
  - full = the policy reacts to its own sensors in each engine, 2 runs per cell (256 runs);
  - replay = balanced open-loop replay (`--replay`) of the base run-1 commands of each engine (sources M and I) of the SAME
    policy, 1 run per source and cell (256 runs).
  The setting (rate limiter, arm speed) is applied after the replayed raw command in both engines, so replay shows the
  open-loop effect of the same change.
- 512 runs, queue `output/vla/q37/queue.sh` (hash in NOTES), 4 lanes on 2 A40s. No code change: existing opt-in flags only
  (default path last verified 110/128 on Dec 20 05:04).
- Actor inputs: unchanged real-robot inputs only. Simulator state is used only offline for outcome labels.

## Definitions
- Outcomes as Step 36: primary common stable finish (`stable`, `analyze_q31b3.score` at 4 cm via `analyze_q34.outcomes`);
  secondary lift_hold, kept, lift3, topple. MuJoCo's terminal next-spawn sample is dropped by the loader.
- Per layout, rate = mean over runs and (replay) over the two sources; objects weighted equally.
- For policy p, mode m, engine e and contrast a − b: E = rate(a) − rate(b). Cross-engine disagreement
  C = E_MuJoCo − E_Isaac. D_rep = C(full) − C(replay).
- Contrasts: o07 − base, c13 − base, slow − base, and the decision c13 − o07 (C_dec).
- Statistics: paired layout bootstrap, stratified by seed (seed 9 draws first, then seed 10), seeds weighted equally,
  10,000 draws, `numpy.random.default_rng(3700)`; 95% percentile intervals; pp. Tolerance 3 pp.

## Registered hypotheses (primary outcome stable)
- H1 (V19c decision disagreement): |C_dec(full)| ≥ 3 pp with the 95% interval excluding 0 (two-sided; predicted negative
  as for v17b).
- H2 (V19c, replay misses it; evaluated only if H1 passes): with s = sign of C_dec(full), s·D_rep ≥ 3 pp and the interval
  of s·D_rep above 0.
- H3 (v17b, fourth replication on seeds 9+10): C_dec(full) ≤ −3 with upper bound < 0 AND D_rep ≤ −3 with upper bound < 0.
- H4 (non-grip change, per policy): |C_slow(full)| ≥ 3 with the interval excluding 0, where C_slow uses slow − base.
  Registered expectation: H4 does NOT pass for v17b (34E2: −2.7 [−8.2, +3.0]); a pass would mean arm-speed changes are as
  engine-sensitive as grip changes. D_rep for slow is reported for both policies.

## Registered predictor comparison (Step 38, offline, descriptive; answers the general question)
Items: 2 policies × 4 contrasts = 8. Truth T = C(full) with all full runs; an item is *sensitive* if |T| ≥ 3 and its
interval excludes 0; a *decision flip* is a sensitive item where E_MuJoCo and E_Isaac have opposite signs.
Predictors, each flagged with the same rule (|score| ≥ 3 pp and interval excluding 0):
- P1 replay: C(replay) (both engines, open loop, no policy in the loop).
- P2 MuJoCo-only feedback gap: G_MJ = E_MJ(full) − E_MJ(replay) (one engine only).
- P3 Isaac-only feedback gap: G_IS = E_IS(full) − E_IS(replay).
- P4 small closed-loop probe in both engines: C(full) from seed 9 run 1 only (bootstrap over seed 9 layouts); scored
  against a truth recomputed without that data (seed 9 run 2 + seed 10 runs 1–2).
Scores per predictor: number of the 8 items whose flag equals the truth flag; decision flips caught; sign agreement on
sensitive items; Spearman correlation of |score| with |T|. With 8 items these are descriptive, not tests.
Registered answer rule: the general answer is "predictable cheaply" for this setup if P1, P2 or P3, or P4 at a quarter of
the full budget, matches the truth flag on ≥ 7 of 8 items AND catches every decision flip; otherwise the answer is "needs
closed-loop evaluation in both engines" (with the budget P4 shows), and replay or one engine alone is not enough.

## Validity checks
- Missing traces; FAILED lines.
- Replay: commanded hand targets identical across engines on jointly alive samples (whole episode), and the recorded
  previous raw action (obs 40:50) identical across engines on jointly alive samples.
- Layouts: V19c's MuJoCo start file equals v17b's (object and plate start positions) for every seed/object.
- Settings: rate check of the hand target (closing / opening step) for every policy/mode/engine/setting on cyl46x70 seed 9;
  the logged command line of every run has the policy's export/run, `--speed` 0.75 or 0.5 and the rate flags of its setting.

## Precision (from Step 36 per-layout data, before launch)
See NOTES.md #step37: the half-widths for C_dec(full) with 2 runs, C(replay) with 2 sources × 1 run, and D_rep, computed by
subsampling Step 36 (stable finish).

## Outcome rules
- H1 and H2 pass: the replay-miss finding holds for a second policy.
- H1 passes, H2 fails: replay would have caught V19c's disagreement; "replay misses it" is policy-specific (report).
- H1 fails: V19c's engines agree on the decision; the decision disagreement is policy-specific. If H4 also fails for both
  policies, apply the kill criterion from NOTES (#direction-dec20): narrow the claim to a v17b grip case study.
- H3 fails: the v17b result did not replicate on seeds 9+10; report it as a failed replication before anything else.
- After Step 37: no further GPU runs in this round. The predictor comparison is run, the general answer is written in
  NOTES, and a reviewer message is drafted.
