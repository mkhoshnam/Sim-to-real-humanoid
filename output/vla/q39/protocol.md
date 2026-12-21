# Step 39 protocol: do the grip disagreement and its decision consequences generalise, and can a cost-aware procedure choose settings as well as full two-engine evaluation?

Status: FROZEN (Dec 21). Drafted before the function pilot finished; only this status line and the pilot paragraph in
§2 were added after it. Binding from the SHA-256 recorded in NOTES.md #step39 before launch. Background: [scoring fix and budget curve](../../../NOTES.md#budget-dec21),
[independent review](../../../NOTES.md#review-37-dec21).

## 1. Rules that do not change
- Actor inputs only from the real-robot pipeline (encoders, IMU, own last action, camera-derived estimates). Simulator
  state only in offline scoring. No training. Frozen policies are only read. No replay mode (it was not cheaper and is
  biased by self-replay; Steps 35–37).
- Primary outcome: common stable finish (`analyze_q34.outcomes`, MuJoCo's next-spawn sample dropped). Same flags as
  Step 37: `--no_finger_offset --plain_hold --obj_inertia` (MuJoCo); `--no_delay --latency 2 --frame_period 2
  --nominal_colors` (Isaac, starting from the v17b MuJoCo base run-1 start file of the same seed and object).

## 2. Policies (inclusion fixed before the pilot is read)
- v17b 5400: positive control, the policy every earlier step used.
- v15 4799 and v13 4400: frozen ancestors of v17b trained on cubes only, before cylinders, the tilt term and the v17
  camera effects were added. They are the most different controllers available without new training, but they share
  architecture, inputs and early training with v17b. They are **not** independent policies, and no result may be
  described as such.
- Inclusion rule, applied to the base-only function pilot (seed 90, one run, four objects): a policy enters Step 39 if
  all 8 of its traces exist with valid command lines, and its pooled base stable finish is ≥ 15% in each engine. The
  pilot measures no change effect. A policy that fails is reported as excluded with its pilot rates.
- Pilot result ([report](pilot/report.md), 24/24 traces valid): pooled base stable finish MuJoCo / Isaac: v17b 40.4 / 43.4,
  v15 38.5 / 40.8, v13 43.4 / 43.0. **v15 and v13 both included.** Per-episode agreement with v17b on the same layouts is
  65–70%, about what v17b shows against its own repeats (Step 37: 66–77%). So the ancestors may behave much like v17b on
  this task; the test can still show it.

## 3. Design
- Settings (two decision families, each with the incumbent `base` = arm speed 0.75, nominal grip rates):
  - F1 grip: `o07` (opening ×0.7), `c13` (closing ×1.3).
  - F2 arm speed: `slow` (0.5), `fast` (1.0). Both lie inside the trained range 0.5–1.0.
- Fresh layout seeds 11 and 12 (never used; seed 90 only in the pilot). 3 runs × 4 objects × 128 layouts per seed:
  3,072 episodes per setting per engine per policy.
- Jobs: policies × 5 settings × 2 engines × 4 objects × 2 seeds × 3 runs (240 per policy). Cost estimate from the Step
  36/37 lane logs: about 4.1 h wall per policy on two A40s with four lanes.
- Precision (closed form from the budget curve, per-episode SD 0.87): SE of C ≈ 1.6 pp; 80% power for |C| ≈ 4.4 pp.

## 4. Registered tests (95% paired layout bootstrap, seed-stratified, 10,000 draws, rng 3900)
C = E(MuJoCo) − E(Isaac) for a contrast a − b; flagged = |C| ≥ 3 pp and the interval excludes 0.
- **H1 (positive control).** v17b, C(c13 − o07) ≤ −3 pp with upper bound < 0 (fifth replication).
- **H2 (beyond v17b's training distribution).** For each included ancestor, C(c13 − o07) flagged. Reported with
  sign; same sign as v17b is the expectation. Each ancestor is its own test, with no pooling and no correction (stated).
- **H3 (arm-speed family).** For each policy, C(slow − base) and C(fast − base) flagged (count reported, sign reported).
- **Kill criterion for this line of work.** H1 passes but H2 and H3 flag nothing outside v17b → the disagreement is
  specific to v17b's grip behaviour. Then stop the generality work, write up the narrow result and return to the
  manipulation system.

## 5. Decision-procedure comparison (registered rules, descriptive verdict)
Decision problems: policy × family (F1: {base, o07, c13}; F2: {base, slow, fast}).
Two-fold cross-fitting: select on one seed, evaluate on the other, then swap; results are averaged over the two folds.
- **Loss** of a chosen setting s on the evaluation seed: L(s) = max over engines of (best rate in that engine −
  rate of s). **Harmful adoption**: s ≠ base with an evaluation-seed effect vs base ≤ −2 pp in either engine.
  **Missed improvement**: base kept although some setting improves on base by ≥ 2 pp in both engines.
- **Cost**: lane-minutes from the measured per-episode cost (MuJoCo 0.54 s, Isaac 3.33 s).
- Procedures (selection-seed data only; a subsample of n episodes takes the first n of a random order of the seed's
  (layout, object, run) episodes, the same for every setting and Isaac a subset of MuJoCo; 200 orders, rng 3901,
  averaged; full-size procedures use all episodes):
  - `base`: always keep the incumbent (cost 0).
  - `prior`: the earlier evidence pick: c13 in F1 (Step 35A), slow in F2 (Steps 34C/E pooled best). Cost 0.
  - `mj_only`: all 1,536 MuJoCo episodes per setting; pick the highest MuJoCo rate (ties keep base).
  - `is_only`: the same in Isaac.
  - `both_full`: all 1,536 per setting in both engines; pick the minimum estimated L.
  - `adaptive` (the candidate method): MuJoCo 1,536 + Isaac 384 per setting. Pick the minimum estimated L.
    Stability = share of 200 paired layout-bootstrap resamples of the data used (rng 3902) that give the same pick.
    If stability < 0.9, escalate: Isaac 1,536 for the pick and the runner-up (second-lowest estimated L), the third
    setting keeps its 384, then pick again by estimated L. If stability is still < 0.9, keep base (or the pick, if it
    is base). Cost counts only what was used.
- **Verdict rule.** `adaptive` is called useful in this setup if over all problems and folds (a) its mean loss is within
  0.5 pp of `both_full`, (b) its mean cost is ≤ 60% of `both_full`, (c) its harmful adoptions are ≤ those of
  `both_full`, and (d) its mean loss is ≤ `prior`'s + 0.5 pp. Otherwise report the negative result. With 2–3 policies
  × 2 families the procedure comparison has 4–6 problems: it is a feasibility check, not a general claim.

## 6. Reporting
All registered rows are reported whatever their outcome. Exploratory analyses are labelled as such. Validity before
analysis: every trace present, every log's first line `CMD:` matching its policy, setting and flags; rate and speed
checks on the first-run traces; v15/v13 Isaac traces start from the v17b start files.
