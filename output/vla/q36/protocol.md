# Step 36 protocol: does balanced open-loop replay miss the actual 35A2 decision? (frozen before any run)

Written Dec 20, 2026, before any Step 36 run or pilot. Its SHA-256 is recorded in NOTES.md #step36 at freeze time. Any
later change is a deviation and is reported as such.

## Question
35A2 found, on held-out layouts, that MuJoCo's pick (o07: opening rate x0.7) costs Isaac 5.6 [3.2, 7.8] pp of stable
finish against Isaac's pick (c13: closing rate x1.3). 35B/35C studied only c13 vs c07. The independent Step 35 review
(NOTES.md #step35-review) asks whether replay of identical commands would have missed this exact decision. Here the same
three frozen settings are evaluated under full feedback, balanced open-loop replay and a shared-approach hand-over, on
fresh layouts.

## Frozen design
- Policy: frozen v17b `model_5400` (MuJoCo: run `2026-12-11_21-42-35_v17b_real`; Isaac: `output/deploy/v17b5400`).
- Settings (frozen in 35A on seed 4, unchanged since): base (1.0 / 1.0), o07 (closing 1.0 / opening 0.7), c13 (1.3 / 1.0).
- Layout seeds 7 and 8 (never used before in any matched-layout step). Objects cyl 46x70, cyl 46x58, cyl 54x58,
  box 46x46x70. 128 layouts per seed and object. Settings otherwise as 35A2 (MuJoCo: `--no_finger_offset --plain_hold
  --obj_inertia --speed 0.75`; Isaac: `--init_from` the MuJoCo base run-1 start file, `--no_delay --latency 2
  --frame_period 2 --nominal_colors --speed 0.75`).
- Modes:
  - full: the policy acts throughout. 3 runs.
  - replay: open-loop replay of the full-mode base run-1 actions of one engine (source M = MuJoCo, I = Isaac; 35B
    construction, `make_replay_q35b.py`), both sources, applied in both engines with the condition's rates. 2 runs per source.
  - on: the same source commands until the start of the source's first grasp attempt (closing run >= 10 steps;
    `make_replay_q35c.py onset`), then the policy (`--replay_switch`). 1 run per source.
- Budget: 144 + 192 + 96 = 432 runs (`output/vla/q36/queue.sh`). No simulator state enters any command; the switch
  schedule uses only recorded policy commands. Sim state only for offline labels.

## Outcomes
- Primary: common stable finish (`analyze_q31b3.score` at 4 cm, the same scorer as 35A2: `stable`).
- Secondary: sustained lift (>= 3 cm above start for >= 5 consecutive alive samples), native kept, lift >= 3 cm.

## Statistic
- Per engine and mode: E = rate(c13) - rate(o07), averaged per layout over runs, sources (replay, on) and objects with
  equal weight.
- Decision disagreement: C_dec(mode) = E_MuJoCo - E_Isaac (negative = c13 favoured more in Isaac).
- Direct paired changes: D_rep = C_dec(full) - C_dec(replay); D_on = C_dec(on) - C_dec(replay); also C_dec(on) - C_dec(full).
- 95% paired bootstrap over layout indices, 10,000 draws, stratified by seed (indices resampled within each seed, the
  same draw for all cells of that seed), seeds weighted equally; `numpy.random.default_rng(3600)`.
- Practical tolerance: 3 pp.

## Registered hypotheses (primary outcome, pooled over seeds, objects and sources)
- G1 (replication under full feedback): C_dec(full) <= -3 pp with upper bound < 0.
- G2 (main): balanced replay misses it: D_rep <= -3 pp with upper bound < 0.
- G3 (decision cost replicates): in Isaac under full feedback, E_Isaac(full) > 0 with lower bound > 0.
- G4 (secondary): shared approach then feedback recovers it: D_on <= -3 pp with upper bound < 0.

## Reporting (no pass rule)
- Each engine's c13 - o07 in each mode, each source separately, each seed and object; the setting each engine would
  choose in each mode (sign of E). Equivalence statement for replay only if the whole 95% interval of C_dec(replay) lies
  within +-3 pp.
- Decomposition per mode into (c13 - base) and (o07 - base) engine differences.
- Secondary outcomes as above. Validity: identical commanded hand targets across engines before the switch (replay: whole
  episode); rate check (closing / opening steps); missing traces.

## Outcome rules
- G1 and G2 pass: balanced replay misses the disagreement on the actual decision. Next: Step 37 (second policy, V19c),
  then the detection-method comparison (Step 38).
- G1 passes, G2 fails: replay would have flagged this decision (or is too imprecise); narrow the claim to the closing
  contrast and to lift; report which.
- G1 fails: the 35A2 decision disagreement does not replicate on fresh layouts; stop and report.

## Precision (from existing per-layout data, before launch)
The 35A2 C_dec on stable finish (2 seeds, 3 runs) was -7.68 [-11.00, -4.26] (SE ~1.7). The review's seed-4 full-minus-replay
difference for the closing contrast on stable finish was -7.21 [-12.96, -1.42] (one seed; SE ~2.9); two seeds give SE ~2.1,
95% half-width ~4.1 pp. If C_dec(full) ~ -7.7 and C_dec(replay) ~ -1, D_rep ~ -6.7 and P(D_rep <= -3 and upper bound < 0)
is about 0.85-0.9.
