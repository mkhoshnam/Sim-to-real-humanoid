# Which instruction is worth a second look?

**G1 + Dex3 · Research decision memo · 18 December 2026**

**Recommendation.** Keep one research question. When moving the robot's camera can also disturb the task, can a robot tell from the instruction and its own sensors whether to act now, wait for another frame, or move for a better view? Measure completion and collateral movement through the end of manipulation. Start by trying to disprove that the instruction adds value beyond a cheap rule.

Imagine the same red cylinder and red block at the edge of a table. Only a clear block is visible. A turn for “pick up the cylinder” can reveal the target. For “pick up the block” the identical turn can sweep the hand into the other object. If a method looks on every difficult *scene*, it will make the same choice for both instructions. We can test that mistake directly.

**Decision today.** Run a small prospective test in simulation before spending time training. Our historical data support a difference between the two decisions. They also show that predicting a better decision than our current threshold is hard. There is a candidate scientific contribution here. We have no evidence yet of a new deployable method improving the reference, or of transfer to hardware.

## 1. What others have already done

This is a targeted search for disconfirming work through 18 December 2026. I searched conference records, arXiv abstracts and papers, including recent preprints. I looked for combinations of active perception, grasping and next best view, value of information, stopping and deferral, embodiment and camera movement, counterfactual instructions, view budgets, collision and disturbance, robot inspection and sim-to-real. I checked the most similar control designs directly. The scope is selective. A missing exact match does not establish priority, and arXiv postings below should be treated as preprints unless a proceedings record is linked.

| Prior work | What it already covers | Consequence for our design |
|---|---|---|
| [Closed-loop next-best-view grasping](https://arxiv.org/abs/2207.10543) and [affordance-driven view planning, CoRL](https://proceedings.mlr.press/v229/zhang23i.html) | Seeking additional observations to make grasping possible or improve affordance estimates | A robot turning for an occluded grasp is established. Include a visibility-based baseline. |
| [Value of Assistance for Grasping](https://icaps24.icaps-conference.org/program/workshops/planrob/ICAPS_WS_PlanRob-24_2.pdf) and [ActPerMoMa](https://arxiv.org/abs/2310.00433) | Evaluating observations by their expected benefit for grasp success and trading information against manipulation utility along a path | A scalar “value of looking” objective is already familiar. Measure what happens when the robot has to move its own body to get the information. |
| [Eye, Robot, CoRL](https://proceedings.mlr.press/v305/kerr25a.html), [PDC](https://arxiv.org/abs/2505.12278) and [Learning to See While Learning to Act](https://arxiv.org/abs/2606.23625) | Learning gaze alongside action, including whole-body humanoid behaviors and coupled viewpoint/action inference | A learned look controller, a humanoid or a different backbone alone offers little distinction. |
| [I-Perceive](https://arxiv.org/abs/2603.00600), [Active Perception for Embodied Disambiguation](https://arxiv.org/abs/2608.13605) and [Imagine then Verify](https://arxiv.org/abs/2609.23504) | Language-conditioned camera poses, seeking further evidence or asking for clarification, and directing a limited view budget toward useful grasp regions | Even instruction-conditioned viewing and targeted evidence collection have direct precedents. Include a simple noun-conditioned rule. |
| [Understanding Active Perception in MLLM-Based Robot Policies](https://arxiv.org/abs/2612.20083) and [When to Make a Decision](https://arxiv.org/abs/2610.23891) | Choosing whether and where to acquire views. The former evaluates generated views, including an RGB-D variant. The latter is a proposal for task-sufficient decisions. | Do not pitch “when and where” as new. Physically execute every observation action and include its cost. |
| [Look Before You Act / ActiveAlign](https://arxiv.org/abs/2610.23378) | Moving for a view changes the starting distribution for manipulation. The paper includes a matched-state camera-extrinsics control as well as data controls and policy adaptation. | This is a close threat to the broad causal story. Keep the low-level expert fixed. Test the routing of actual motions between instructions, and separately test whether refreshing identity helps given the same motion. |
| [Camera placement for an off-the-shelf policy](https://arxiv.org/abs/2612.08282) | Camera utility can change with instruction or checkpoint, even for unobstructed external cameras | Policy-dependent utility is established. Our claim would require physical movement, downstream disturbance and an online decision that works across layouts. |
| [LIBERO-CF](https://arxiv.org/abs/2602.17659), [RoboInF](https://arxiv.org/abs/2611.30555) and [Encoded but Not in Control](https://arxiv.org/abs/2610.06235) | Alternative instructions at fixed starts and tests of whether language actually changes behavior | Same-scene word swaps are essential controls. Our specific intervention changes which request pays for sensing while keeping the requested manipulation unchanged. |
| [KnowNo](https://arxiv.org/abs/2307.01928) and [real-world RL of active perception](https://arxiv.org/abs/2512.01188) | Calibrated help decisions and active policies learned with additional training sensors | Count failures to act and incorrect commitments alongside accepted successes. Do not promise calibrated risk under shift. Keep the proposed decision inputs reproducible on the G1. |
| [SIMPLER](https://arxiv.org/abs/2405.05941) and [pose accuracy versus grasp reliability](https://arxiv.org/abs/2609.13235) | Simulator rankings require validation and accurate pose estimates can still yield poor grasps | Cross-engine agreement is a useful stress test. It cannot certify hardware performance. |

**Where I see room.** In the work reviewed I did not find the full test below. Hold the available motion budget fixed across alternative requests on the same layout. Change only how the observer assigns the motion. Always give the manipulator the true requested instruction. Then measure whether the gain survives clearance, delay, abstention and manipulation to completion. The unit of interest is the value of connecting language to a physical sensing decision. Prior work covers most individual pieces. A convincing paper needs a result that survives a strong rule, multiple tasks and an independent replication, or a systematic finding about when that rule suffices.

## 2. What the recordings actually tell us

### Design and restrictions

- [Step 28A](../output/vla/q28/report.md) used seeds 10800–10807. [Step 28A2](../output/vla/q28a2/report.md) used 10900–10907. Each contains 256 layouts, two separate resets with different instructions per layout and three repeats. This review reads four arms in A and seven in A2, 264 files and 16,896 episode records. There are **512 distinct layout keys** across the two archives. No new rollouts.
- Each layout has a same-colour block and cylinder, a named plate and a right-edge bias. The paired episodes share nominal object and plate data. Renders, robot states and physics can diverge. There is no shared memory across requests. These runs precede the task-done hold. The word “hold” in the old arm names means a stationary recheck **before** manipulation.
- The principal contrast uses `always` (turn to −0.35 rad) and `hold` (stationary recheck drawn from a turn-time distribution). Both apply the absolute threshold on the second view. Neither clears the arm. A2 also permits `always_rank` vs `hold_rank`, which accept a ranked choice with two candidates regardless of absolute score. Duration is matched in distribution. Posture and contacts can differ.
- I grouped requests using a third run's **first** delivered camera estimate on the same layout, repeat and instruction. A uses `look_raise` and A2 uses `none`. For cylinder the agreement is the selected cylinder score. For block it is one minus that score. The current `abs` decision asks for another view below 0.5. All first readings in this subset had one or two candidates. The decision disagreed with the comparison runs' own first scores on at most 10 of 1,536 requests per always/hold arm. A third run avoids selecting cases from the outcome arm, but its images still differ.
- Kept means the requested placement succeeds at the end. Strict also requires no recorded movement of the other object under the existing metric. Both strict means both independently reset requests satisfy strict in the same repeat. We use `other_moved`, never the incomplete pre-handoff displacement field. Thus a movement association does not identify *when* the motion occurred.
- All new contrasts are exploratory and selected after reading earlier reports. Intervals are descriptive 95% percentiles from 10,000 paired layout resamples, preserving both requests and all repeats. These intervals omit uncertainty across new generators, training runs and shared batch effects. No multiplicity correction or new confirmatory significance claim.

### Finding A. The same turn can help one request and harm another

Strict successes per **request**, with a turn versus a stationary recheck. Brackets give the difference in percentage points.

| First delivered evidence | Step 28A | Step 28A2 |
|---|---|---|
| One candidate contradicts the noun | 161 vs 32 of 249, **+51.8** [42.0, 61.8] | 156 vs 35 of 279, **+43.4** [32.8, 53.6] |
| Two candidates, neither clears 0.5 | 93 vs 60 of 132, **+25.0** [8.3, 41.4] | 106 vs 76 of 139, **+21.6** [7.2, 36.5] |
| One candidate clears 0.5 | 145 vs 178 of 243, **−13.6** [−23.7, −3.5] | 161 vs 201 of 287, **−13.9** [−23.8, −4.3] |
| Two candidates, best clears 0.5 | 611 vs 598 of 912, +1.4 [−3.5, 6.5] | 549 vs 549 of 831, 0.0 [−5.5, 5.2] |

For the lone matching candidate in A2, ordinary kept was 198 vs 209, while other-object movement was 84 vs 33. With rank on both views, strict still fell by 12.2 points [−22.1, −2.7]. Conversely, when the lone candidate contradicted the noun, abstentions fell from 231 to 25 on turning under the legacy recheck. Much of the gain is access to an acceptable choice. It does not show that a turn improves every grasp.

**Strong objection.** Our current controller already clears the arm when needed and normally acts on a confident choice. In A, raising before an unconditional turn reduced movement from 71 to 30 in the lone matching group while kept went from 186 to 157. Strict changed by only +2.5 [−7.5, +12.6]. In A2 the actual conditional raised-arm controllers differed by +11.5 [−2.4, +25.2] per-request strict on the 139 two-candidate contradictions. The overall registered difference in both kept was +2.3 [−1.7, +6.2]. **We have not shown a 14-point fix for the current system.**

### Finding B. An instruction-specific allocation test

Take the pairs in which exactly one request would call for a turn under `abs`. Choose the logged turn outcome for that request and the stationary outcome for its partner. Reverse the assignment, keeping each manipulation instruction intact. The average of those two products is the exact expected score of a fair coin allocating one turn per pair. This offline construction is diagnostic. No deployed robot gets its partner's instruction or result.

| Two-reset strict successes | A | A2 | A2 with rank recheck |
|---|---:|---:|---:|
| Eligible pair-repeats (distinct layouts) | 369 (125) | 394 (133) | 394 (133) |
| Turn on weaker evidence | **177** | **187** | **195** |
| Turn on stronger evidence | 47 | 57 | 69 |
| Random assignment, expected | 112 | 122 | 132 |
| Always spend the turn on cylinder / block | 120 / 104 | 120 / 124 | 129 / 135 |
| Both turn / both wait, different budgets | 158 / 52 | 153 / 74 | 161 / 98 |
| Difference vs random on eligible subset | +17.6 [13.4, 21.8] | +16.5 [12.9, 20.2] | +16.0 [12.4, 19.6] |
| Difference vs random on **all 768** pair-repeats | +7.4 [4.4, 10.4] | +8.5 [5.6, 11.4] | +9.8 [7.1, 12.5] |

On all pairs, the random control shuffles the two **existing** action assignments, leaving both unchanged if both requested the same action. It preserves zero, one or two turns per pair, a stronger control than comparing arbitrary turn rates. In A2 the two-candidate-only subset with exactly one turn still gives +9.1 [2.3, 16.0] vs random (121 pair-repeats). For 260 pairs with one detected candidate on each request the gap is +19.6 [15.3, 24.0]. The remaining 13 have different candidate counts across the two resets. This is limited evidence beyond a single missing candidate.

These are products of separately recorded outcomes. Noise may be correlated within GPU batches, and exchanging decisions across separate runs cannot recreate closed-loop trajectories, a common image or the changed posture. The coin gets the per-pair count for analysis only. The comparison estimates the importance of assigning the available turns under this construction. It does **not** show an improvement over `look_raise_abs + done_hold`.

### Finding C. Is there room for a better policy?

I tested whether the repeatable differences could actually be predicted. In the A2 `always` vs `hold` archive, the synthetic `abs` routing chose 418 turns, giving 355/768 both strict. The **real** `look_raise_abs` controller scored 397/768 both strict in that archive. It can act immediately, clears the arm and uses its own observation. These are different pathways. Use 355 only as the comparator within the reconstruction.

| Offline selector | Turns / 1,536 | Both strict / 768 | Change vs synthetic abs |
|---|---:|---:|---:|
| Single contradiction only | 279 | 332 | −3.0 pp |
| Absolute 0.5 gate | 418 | 355 | reference |
| Agreement scores, count and noun | 410 | 359 | +0.52 [−0.13, +1.30] |
| Same plus chosen image position | 399 | 353 | −0.26 [−1.95, +1.43] |
| Use outcomes of the other two repeats, same turn count | 418 | 404.48 on average | +6.44, unavailable online |
| Pick using this very trial's outcome | 354 | 489 | +17.45, invalid for deployment |

The first two statistical probes were fitted on A alone by ridge regression to the recorded turn-minus-wait strict outcome. They use best and weakest agreement, noun, group indicators and interactions. The second adds u, v, their squares and product for the selected RGB component. The threshold is chosen on A to match its turn count. Both are then applied unchanged to A2. Shrinkage is fixed at 32 with no tuning. No checkpoint is saved. The A2 intervals condition on this fit. Outcomes are evaluation labels, never features. These are retrospective feasibility checks after seeing both archives, not an independent trial.

For the other-repeat check, rank each held repeat's requests by the sum of the two remaining strict outcome differences, then favor the absolute rule on ties and break residual ties randomly. Spend exactly the absolute rule's number of turns for that repeat, averaging 250 tie draws. The analogous lift is +4.72 pp on A and +5.53 pp with the A2 rank recheck. This uses repeated-layout identity and other outcomes. It is **forbidden in control**, is neither a bound nor a prediction on unseen layouts, and might exploit persistent simulator nuisance variables. The much larger same-trial number illustrates why selecting “recoverable” failures in hindsight is misleading.

**Decision.** There is reproducible heterogeneity in the archive. A small score model does not extract much more than `abs`. The two findings can both be true. The most useful next information would be whether a *physical* cue such as the arm's path across visible clutter explains residual cases after clearance. Training a large policy now would have a weak rationale.

## 3. What to do next, in order

### 28B.0 — Check the experiment can distinguish alternatives

This is a draft for registration before any simulation. No seeds have been reserved or jobs launched. All thresholds below are proposed research choices. Do not silently relax them after looking at outcomes.

1. **Freeze the system.** Keep v17b 5400, the learned shape selector, the existing absolute rule, delivered-frame timing, `--clear raise` for turns and `--done_hold` as the reference. Keep 12 seconds from episode start, the same control rates, latency, reacquisition and timeout rules, and the same terminal metrics. The frozen reference must have its own arm.
2. **Pilot the design.** Start with 64 fresh layouts, stratified across clear, clipped, arm-obscured and close-distractor scenes, 16 per family. Two target-present instructions per layout, two repeats with GPU and order crossed. Keep object size, requested shape, difficulty and position independent of seed number. Add separate absent-target trials with a same-colour distractor and a truly empty candidate set. Exclude these from target-present success and report incorrect commitments and abstention separately. Keep every generated evaluation trial including fall, timeout and failed reacquisition.
3. **Check the first observation.** In a prefix-only pass store frame IDs, delivered RGB-D hashes, timestamps, both noun scores, candidate counts, encoder history and control state before action. Use one real delivered RGB observation to compute what the two noun tests would request for the *audit*. During a rollout every controller sees only its delivered observations. If first frames diverge, keep randomized assignment and all outcomes, record discordance and label subgroup results exploratory. Never simulate a look by teleporting the camera.
4. **Do not manufacture left/right balance.** The [geometry audit](../NOTES.md#review-28b-yaw) found zero nominal left misses and 371 vertical misses at −0.65 rad. First check whether the same starting yaw actually permits different useful moves. A left/right claim waits until rendered scenes and outcomes show opposite benefits at matched yaw. Compare the fixed endpoint −0.35, a yaw-only policy and fixed relative turns before learning directions. Otherwise keep a single turn option. A stationary recheck versus a turn is already a meaningful choice.
5. **Protect against false positives.** Verify that actuator traces before the decision are invariant to the instruction and controller assignment apart from measured noise. Log pre-handoff disturbance in every arm, plus total `other_moved`, falls, first wrong lift, releases without fresh estimates, intervention time, waist excursion, abstentions, camera losses and hold timing. Never exclude failures for lacking a successful observation. Reject the instrumentation if outcome fields leak into a selector, pairing fails, pre-decision commands depend on random arm assignment, or a required metric is missing.

### 28B.1 — Test whether language improves the use of motion

**Mechanism experiment.** Give every request a second observation in this experiment. Compare a stationary recheck with a real turn, clearing the arm as in deployment for turning. Match time to a predeclared duration distribution, charge all delays to the episode, and report actual durations. Keep the noun used to grasp and place correct in every condition.

- **Requested noun.** Compute the `abs` decision from the delivered image and the requested noun. Turn if unresolved. Otherwise recheck in place.
- **Randomized noun control.** The two-noun vocabulary is fixed in advance. Use a preassigned fair coin, independent of the scene, to swap block and cylinder **only at the turn decision**. Use the same coin for the two reset trials by experimental scheduling. Nothing about the partner's image, outcome, true target, layout or simulator ID is given to the controller. Even a fake noun for the control can be computed from the actual instruction alone. In an identical image this preserves the pair's total number of turns exactly. With delivered-image variation verify realized per-arm counts, time and displacement. If substantially unmatched, report the imbalance and withhold the equal-budget claim. Include an always-swapped diagnostic to increase sensitivity.
- **Strong alternatives.** Run fixed recentering, a stationary recheck, and a scene-only gate using the count and unordered set of the two noun agreement scores, calibrated on dev to the same aggregate turn rate. Include the same fixed noun priority controls as the audit. The coin alone is a mechanism control and a weak competitor.
- **Deployment experiment.** In a separate comparison allow immediate action. Compare the unchanged full reference, an immediate-action baseline, stationary recheck when uncertain and the best fixed control. All use the same release checks and done hold. Any candidate for improvement has to beat the reference here. The mechanism experiment cannot promote a controller.

**Measurement.** Preserve both kept as the project endpoint. For the mechanism question register both strict as primary since the prediction concerns disturbance. Report the two independently and never substitute one after observing results. Estimate paired policy differences with whole-layout resampling including repeat and instruction structure. Report the eight or more seed-block effects separately and a seed-block sensitivity. The pilot estimates variance, action rates and feasibility. It is too small to establish superiority.

**Proposed gates.** Continue to a confirmatory experiment only if at least 16/64 present layouts have different noun decisions on a common view and the pilot suggests ≥5 pp better both strict than the randomized noun control with no directional loss in both kept. Require plausible variation across at least two scene families. If the motion rates differ by more than 2 pp, first resolve the mismatch. A mixed pilot remains exploratory. On fresh confirmation require a positive lower 95% bound against both randomized and scene-only controls with multiplicity handled in advance, and a useful effect (proposed ≥3 pp). Use a separate untouched test for any new policy. A practical promotion should improve both kept by ≥3 pp with lower bound above zero, exclude more than 2 pp deterioration in both strict and more than 1 pp increase in falls or wrong first lifts. Set a time budget before seeing results. Smaller or uncertain changes keep the reference.

**Cost.** For a paired difference with layout standard deviation s, a rough 80% power estimate at two-sided 5% is (2.80s/0.03)² independent layouts for a 3 pp effect. Archived both-strict differences suggest about 979 layouts for two similar conditional arms and 2,048 for A2 turn versus stationary. These are orientation figures, not a budget for every arm. Recompute from the pilot including multiple comparisons and seed/block dependence, target a larger effect if scientifically justified or accept inconclusive evidence. Repeats do not create new layouts.

### 28B.2 — Determine why the action helped, only if needed

A turn can help by revealing a candidate, updating identity, changing track quality or changing the starting pose for the grasp. Step 28A already ran `keep` and `always`. The former abstained when the first target could not be defended, retained an old track and had different failure paths. The old +18.2 pp difference in both kept does not identify a pure visual effect.

Use a small factorial control on requests with a usable first track determined **before** intervention. Cross stationary/turn with retain/re-rank identity. For each physical action keep arm preparation, acquisition times, detector computation, tracking, final pose commands and timeout identical across identity treatments. Process the second image in both, but allow a new semantic choice only in the re-ranking branch. Retention uses encoder reprojection and observed RGB-D association, with abstention on lost identity. Never lock a simulator slot. Check the difference between refresh effects after a turn and after waiting. This isolates the incremental effect of allowing a semantic update under those rules. Both branches still receive visual tracking. Report no-first-track requests separately as an access problem. If the contrast disappears after clearance or with stationary refresh, narrow the claim.

## 4. Two other ideas worth keeping

**A. Predict the physical cost of the view.** This is the more promising extension if 28B passes. On matched perception scores the planned arm path may be close to a visible distractor in some starts and clear in others. Estimate a swept region from the robot's own proposed commands, nominal link geometry and encoder FK. Compare it with delivered depth and colour components, accounting for latency and unknown regions. Test whether this cheap measurement helps decide between waiting, clearing and turning compared with a blanket clearance rule. First verify that risk varies *after* existing clearance. If residual harmful cases are too rare to meet the improvement gate, stop. A learned model would have to beat a simple distance threshold and a direct outcome regressor on held-out families. [Whole-body gaze for collision avoidance](https://ihavoutis.github.io/publications/2022/2022RAL_finean.pdf) makes a broad collision-aware gaze claim weak. The opportunity is measuring whether this extra signal changes strict instruction completion at a fixed sensing cost.

**B. Transfer the question to inspection only after it survives manipulation.** A simulated bank of similar gauges can make the requested instrument's identifier legible from one view and the dial legible from another. Test whether another view increases correct *asset plus reading* reports or creates a confident reading of the wrong asset. Compare one fixed view, always zoom, confidence-only recheck and an identity-preserving recheck, with explicit unreadable cases. [Kiefer's public robotics page](https://www.kiefer.gr/technology/robotics) mentions gauge reading. This does not establish a company requirement. [Under Pressure](https://arxiv.org/abs/2404.08785) covers gauge interpretation and [Embodied-AD](https://arxiv.org/abs/2612.24290) covers robotic acquisition in industrial inspection. A generic gauge reader or another industrial multiview demo is weak. Only pursue this as a second test of the same decision if identity switches can be measured and strong geometric tracking does not already solve them. We have no gauge data or performance result.

**What waits.** The [31B.3 evidence](../NOTES.md#step31b3-results) shows a real diameter effect and elevated tilt at lift. The two simulators disagree on the dominant loss stage. Those facts do not justify another PPO reward change. The VLA inference work, late-fall hold and sensor-only tracking remain engineering assets. Keep them intact. Leave end-to-end retraining, learned yaw direction and robot experiments out of this phase.

## 5. Reproduction and limits

From the repository root on Denver, CPU only, with the original JSONs present, the following verifies the archive and regenerates only the derived analysis.

```bash
sha256sum --quiet -c output/vla/view_value_review/inputs.sha256
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B scripts/vla/q24/view_value_review.py
```

[Audit script](../scripts/vla/q24/view_value_review.py) · [All counts and intervals](../output/vla/view_value_review/audit.json) · [Input checksums](../output/vla/view_value_review/inputs.sha256). In the JSON, `t` denotes the first arm, `s` the second arm in each comparison. `one_turn` contains the assignment test. `selector` contains the retrospective mixtures. For synthetic decisions use only the instruction, first-view component count, classifier scores and the chosen component's RGB centroid. Ground truth enters offline pairing checks, outcome measurement and statistical response labels only. The outcome lookups are explicitly unusable diagnostics. This review changes no runtime inputs, controllers, checkpoints or environment defaults.

**Bottom line for a paper.** A convincing result would show that language changes the value of moving to sense even after matching time, decision frequency and simple visibility controls, that the effect has a physical mechanism, and that it survives new layouts and a second task or platform. If a single confidence rule wins, report its limits honestly. If the effect vanishes against the strong controls, keep the engineering result and close this claim.
