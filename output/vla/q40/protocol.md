# Step 40 protocol: can a cheap "both engines must agree" rule pick controller changes safely on new decisions, and how do closing and opening combine across engines?

Status: FROZEN when its SHA-256 is recorded in NOTES.md #step40 before launch (Dec 22). Background: [Step 39 results](../../../NOTES.md#step39-results),
[Step 39 review](../../../NOTES.md#review-39-dec21). User (Dec 21): "do this last tests and then we can think if we should
start writing".

## 1. Why this test
Step 39 showed that the two engines recommend opposite grip settings for three related policies. Two things remain open.
1. **Method.** After seeing Step 39, the review found a simple rule that looked good: evaluate in MuJoCo, take a small
   Isaac sample, adopt the change only if both engines prefer it, otherwise keep the current controller. But that rule
   was chosen after seeing the data, and Step 39 contained only one change that clearly helped in both engines. So we
   could not tell whether the rule finds real improvements or just refuses everything. This test fixes the rule in
   advance and gives it new decisions, some likely to help and some likely to hurt.
2. **Mechanism.** Faster closing and slower opening were never combined. The 2 × 2 design (base, c13, o07, both)
   shows whether the engines disagree about closing, about opening, or about how the two interact.

## 2. Rules that do not change
- Actor inputs only from the real-robot pipeline. Simulator state only in offline scoring. No training. Frozen policies
  are only read. Same flags as Steps 37/39: MuJoCo `--no_finger_offset --plain_hold --obj_inertia`; Isaac `--no_delay
  --latency 2 --frame_period 2 --nominal_colors`, starting from the v17b MuJoCo base run-1 start file of the same seed
  and object.
- Primary outcome: common stable finish (`analyze_q34.outcomes`).

## 3. Design
- Policies: v17b 5400, V19c 6199, v15 4799, v13 4400 (one lineage; not independent).
- Settings (base = arm speed 0.75, nominal grip rates):
  - `c13`: closing ×1.3. `o07`: opening ×0.7. `co`: closing ×1.3 **and** opening ×0.7 (new).
  - `s06`: arm speed 0.6 (new). `s085`: arm speed 0.85 (new). Both inside the trained range 0.5–1.0.
- Fresh layout seeds 13, 14, 15 (checked unused) × 2 runs × 4 objects × 128 layouts: 1,024 episodes per seed, 3,072
  per setting per engine per policy. 1,152 runs, about 20 h on four lanes. No pilot: all policies and flags already ran
  in Steps 37/39.

## 4. Registered tests (stable finish unless stated; C = E_MuJoCo − E_Isaac; 95% paired layout bootstrap, seed-stratified, 10,000 draws, rng 4000; flagged = |estimate| ≥ 3 pp and interval excludes 0)
- **H1 (replication on fresh seeds).** C(c13 − o07) is negative and flagged in at least 3 of the 4 policies.
- **H2 (2 × 2 interaction).** Within each engine I_e = co − c13 − o07 + base; ΔI = I_MJ − I_IS. Reported per policy,
  flagged count. Descriptive: per engine, whether co beats both single changes.
- **H3 (early acquisition, secondary).** Sustained close lift by 2 s: six consecutive live samples (100 ms at 50 Hz),
  all within samples 0–99, with object height > 3 cm above its first sample and grasp distance d_g < 6 cm. C(c13 − o07)
  on this metric is negative and flagged in at least 3 of 4 policies. Falls reported alongside.
- **H4 (new arm-speed candidates).** C(s06 − base) and C(s085 − base) per policy, flagged count.
- Precision (budget-curve closed form): SE of a contrast's C ≈ 1.6 pp; of ΔI ≈ 2.3 pp.

## 5. Decision test (registered rules)
**Decisions.** One decision per policy and candidate: adopt the candidate or keep base. Candidates c13, o07, co, s06,
s085 → 20 decisions. Families reported separately: grip-old (c13, o07; also tested in Step 39), grip-new (co), arm-new
(s06, s085).
**Folds.** Select on one seed (1,024 episodes per setting per engine), evaluate on the other two pooled (2,048), for each
of the three seeds. A decision's result is the mean over its three folds. Summaries average decisions equally.
**Scoring on the evaluation seeds.** r_e = stable rate of base / candidate in engine e.
- Loss of a choice: max over engines of (max(r_e(base), r_e(cand)) − r_e(choice)).
- Harmful adoption: candidate adopted and min over engines of (r_e(cand) − r_e(base)) ≤ −2 pp.
- Missed improvement: base kept and min over engines of (r_e(cand) − r_e(base)) ≥ +2 pp.
- Qualifying decision: in all three seeds pooled, min over engines of (r_e(cand) − r_e(base)) ≥ +2 pp.
**Procedures** (selection-seed data only; Isaac pilot = the first 256 of a random order of the seed's 1,024 episodes,
shared by both arms; 200 orders, rng 4001; ties keep base).
- `agree_pilot` (**the candidate method**): all 1,024 MuJoCo episodes + the 256-episode Isaac pilot; adopt iff the
  candidate's rate exceeds base's in both engines.
- `keep_base`: never adopt (cost 0).
- `prior`: adopt c13 and s06 (the directions of earlier picks), keep base for the others (cost 0).
- `mj_only`, `is_only`: all 1,024 episodes in one engine; adopt iff the candidate's rate is higher there.
- `agree_full`: as agree_pilot with all 1,024 Isaac episodes.
- `minimax_full`: all episodes in both engines; adopt iff the estimated loss of adopting is lower than of keeping.
- `minimax_pilot`: as minimax_full on agree_pilot's data (equal cost to agree_pilot).
- `adaptive39`: Step 39's rule, for two options: minimax on the pilot data. If its pick is stable in < 90% of 200 paired
  layout-bootstrap resamples (rng 4002), use all 1,024 Isaac episodes for both arms and pick again. If still < 90%,
  keep base.
- Cost: lane-minutes from 0.54 s (MuJoCo) and 3.33 s (Isaac) per episode, both arms counted.
**Verdict for agree_pilot.** "Useful in this setup" if all hold:
(a) mean loss ≤ minimax_full's + 0.5 pp; (b) cost ≤ 60% of agree_full's (structural, 35.5%); (c) harmful adoptions ≤
minimax_full's; (d) mean loss below keep_base's; (e) among selection rows whose evaluation seeds show a qualifying
improvement, missed improvements ≤ 50%. **Inconclusive** if fewer than 3 of the 20 decisions are qualifying: (e) then
cannot be assessed. Reported in every case: agree_pilot's advantage over keep_base with the v17b s06 decision excluded,
and per family. If it fails or its gains vanish outside one decision, the method claim is dropped and only the empirical
result is kept.

## 6. My predictions (recorded before data)
H1 passes (V19c the weakest). H2: no reliable engine difference in the interaction for most policies (60%). H3 passes.
H4: s06 helps v17b in both engines; s085 mildly hurts. agree_pilot: lower loss than keep_base, few harmful adoptions; a
50% chance of "inconclusive" for lack of qualifying decisions.

## 7. Reporting
Every registered row is reported whatever its outcome; exploratory analyses are labelled. Validity before analysis:
1,152 traces present, every log's first line `CMD:` matching policy, setting, flags and the v17b start file.
