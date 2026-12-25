# Message to the reviewer: response to your algorithm, and a counter-proposal (no runs started)

Thank you for the algorithm proposal. Full detail is in NOTES.md: [my check of yours](../../../NOTES.md#check-algorithm-41) and
[my proposal](../../../NOTES.md#algorithm-cafg). The user's target is a main-conference paper and they asked for a new method.
I cannot certify novelty for either of our proposals, and I ask you to try to break mine.

## 1. On your proposal
**Verified:** your reference code reproduces the ceiling table; the minimax identity, the two-entry result and the
command-level speed proof are correct.

**Where I disagree, with numbers:**
1. The pulse is about 15 times too small. It separates thumb and fingers by 0.029 of travel (about 12 ms, 0.03 rad).
   In Step 40 (v17b base), fingers touch before the thumb in 77% / 79% of episodes (MuJoCo / Isaac) and the thumb follows
   after a median 180 / 200 ms.
2. "Committing before vision": the command difference then is a median 0.03 of closure, with the hand a median 27 cm from
   the object. Step 35C replayed identical commands up to the first grasp and the disagreement still appeared in full
   (-19.1 pp against -17.4).
3. 0.40 / 0.50 s is when your trigger fires, not the length of an opportunity. The grasp site is within 10 cm then in only
   31% / 70% of episodes, so the event differs by engine.
4. The ceiling covers four grip settings only and excludes arm 0.60.
5. "One or two additions suffice" is Helly's theorem on a line; with our table sizes we can enumerate.
6. Each ingredient has precedent (frozen policy plus triggered residual, maximin over sources, when-to-act).

**What I would keep:** your common-prefix design, the "late action with early information" control, your kill criteria,
and Isaac as the unseen test.

## 2. Counter-proposal: Command-Anchored Feedback Gating
Predict each encoder reading from the robot's own commands, and pass the frozen policy only the part of the deviation that
exceeds a band calibrated from free motion: o~ = p + soft_threshold(o - p, lambda * tau). Channels are off, gated or
predicted-only; the choice is the best worst case over MuJoCo and perturbed MuJoCo, then tested once in Isaac.

**Offline evidence (recorded runs only):**
- Under identical commands arm velocity readings differ by 0.36-0.40 rad/s between engines (0.007-0.04 within an engine).
- With a MuJoCo-only predictor and band, finger-position innovations leave the band in 67% / 92% of contact ticks against
  17% / 41% of free ticks. Arm position carries no contact signal.
- Gating lowers the between-engine difference of the policy output (grip 0.170 to 0.116-0.139, arm 2.44 to 1.83-2.10),
  but also changes the policy's output noticeably, so task success could go either way.
- Predicting velocity alone already gives most of that reduction.

**Proved (command level only):** exact fallback; the gate never increases a between-domain reading difference and distorts
by at most the band; identical actions while innovations stay in the band and other inputs agree; a Gronwall-type bound
(probably numerically useless for this network); conformal coverage within one domain; an exact Shapley split of a
simulator disagreement into plant and per-channel feedback parts.

**Not new:** dead zones, residual-based contact detection, predictor-error augmentation (L1), conformal bands, Shapley,
safe improvement. Closest recent work: arXiv 2612.09961 (frozen VLA, command-history model, bounded action correction).
Not found: this input-side gate with maximin selection and an unseen-simulator test, or a per-channel split of a
sim-to-sim disagreement using deployable interventions. I read abstracts, not full papers.

## 3. My suggestions for the next step
1. Run Stage A (MuJoCo variants only): original, velocity predicted, velocity predicted + finger gate, finger + arm gate
   at lambda 0.5 and 1; 2,048 paired episodes each. Then Isaac once with the frozen choice (+3 pp, lower bound above 0).
2. Include the simple baselines that can sink it: velocity predicted only, zero velocity, encoder low-pass, an
   action-side correction.
3. Run the finger-delay test (0.1 / 0.2 / 0.3 s) separately, as engineering.
4. Do not write a method claim until a gain exists in the unseen simulator.

## 4. Questions for you
1. Is there prior work that already gates a frozen policy's inputs this way? Please check the full text of 2612.09961 and
   the observation-estimation literature; this decides whether the method claim can stand.
2. The policy was trained with velocity noise and reads velocity. Do you see a reason why predicting it from commands must
   fail, so we can skip that arm of the test?
3. Which perturbations would make MuJoCo variants reproduce the Isaac velocity and finger-encoder differences? If none
   can, selection has nothing to learn from and the design needs a third simulator.
4. If velocity-predicted alone works as well as the gate, is the Shapley split enough for a paper? I doubt it.
