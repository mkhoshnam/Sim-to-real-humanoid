# Shared notes: G1 + Dex3 pick-and-place (read this first)

This is the single place for the plan, status, results and lessons, written for later sessions and for the user.
Keep it current and delete anything that stops being useful: dead runs, obsolete scripts, outdated notes. Videos of
good policies and milestones only go in `output/video/`.

## 1. Goal (from the user, 2026-12-04)
- **Task:** a humanoid (Unitree G1 + Dex3 hand) picks up a cube from a random place and puts it on a plate at a random
  place.
- **Training:** real RL training (PPO), in MuJoCo and/or Isaac. Ideally train in one simulator and transfer
  **zero-shot** to the other.
- **HARD RULE: sim-to-real.** No simulator-privileged information in the policy, and nothing else that would block
  transfer to the real robot. Anything harmless for sim-to-real is allowed. In practice:
  - simulator state may be used in the critic and the rewards (training only);
  - the deployed actor uses only real-robot signals.
- **Videos:** all in `output/video/`, only good policies and milestones.

## 2. Plan and status
| # | Step | Status |
|---|---|---|
| 1 | Env: G1+Dex3 model, head D435 camera, depth→object perception, DR, rewards (mjlab / MuJoCo Warp) | ✅ done |
| 2 | PPO training until reliable pick-and-place on random layouts | ✅ done: v4 95% (wide layout) |
| 3 | Realism: speed limits, command latency, smooth motion | ✅ v6 `model_1200` 91% at roughly half the speed. v6 stopped at it2976 |
| 4 | Evaluate later v6 checkpoints against the it1200 baseline | it1200 is the baseline (export in `v6/export`). it2800 checked 2026-12-04, see Runs |
| 5 | Run the MuJoCo-trained actor in native Isaac / PhysX | ✅ v6 zero-shot: 89% clean, 91% with sensor noise (64 envs), 0 falls, after fixing an Isaac reset bug (section 2b). It used simulator labels, so it must be redone for v8 |
| 5b | Realistic start: the policy starts from wherever the arm rests (hanging at the side, or near the ready pose), no move-to-ready script | ✅ v7b `model_1800`: 91% mixed, 93–95% arm hanging, 91% ready, ≤2% falls |
| 5c | **No simulator in the actor** (user rule): masks from colour thresholds on rendered colour images with a camera model; gravity from raw gyro + accelerometer | ✅ v8b `model_2600`: about 88% in MuJoCo from any start, falls ≤1.2%. Isaac zero-shot (64 envs): clean 78%, with the camera model 53% (cube often missed, see 2b) → v9 |
| 6 | Close the sim-to-real gaps | See [the detailed test and training plan](#10-sim-to-real-test-and-training-plan). Start with approach accuracy and free-cube grasping. |
| 7 | Real-robot deployment script (unitree_sdk2 / ROS 2: D435 colour segmentation → perception → ONNX → rate limiter → arm_sdk + Dex3) | later; needs the hardware setup |
| 8 | **Moving cube** (user, 2026-12-05): harder task, the cube is pushed elsewhere while the robot reaches; adaptive curriculum; still no simulator in the actor | ✅ v13 `model_4400` (section 2c) |
| 9 | **Collision avoidance / safety** (user question, 2026-12-06) | analysed, not started: see section 5b. Proposed order: runtime safety layer + Isaac self-collision, then a colliding pusher (hand) in training, then table obstacles |
| 10 | **Language-conditioned manipulation** | **Dec 16. [Step 28A2](#step28a2-results): with one confidence rule on both views, turning helps only when the first view has no defensible target; look − always-act +18.9 pp both kept (replicated); reference = look_raise_abs. Focus moved to grasping ([Step 30](#step30-orient)): V19a/b STOP; [V19c passed the MuJoCo shape screen](#step30-p3-results) but [does not transfer to Isaac](#step30-p4-results) (both kept +0.4 pp); v17b stays.** [Step 28A](#step28a-results): arm clearance adopted (removes turn disturbance, outcomes unchanged). **Dec 15. [Independent review of Steps 26–27](#review-26-27). Conditional look improved both-kept by 13.8 pp over always-act on fresh edge scenes. Always-look had the highest raw completion. Turning sometimes moves the object before the grasp controller starts. Next proposal covers turn clearance, fresh recovery and matched controls. No new runs launched.** Original plan: idea parked: use v13 as the expert in sim to generate demos (Isaac RTX images at VLA resolution ~224², proprio, actions, language "put the red cube on the blue plate", successes only, all DR kept) → LeRobot format → fine-tune GR00T (supports G1 + dexterous hands) or π0/π0.5 (openpi), SmolVLA if GPU-limited; same 10-dim action space at 50 Hz as action chunks (inference 50–150 ms); evaluate with the existing Isaac/MuJoCo tests; add a few hundred real demos. Fits the hard rule (camera + proprio only). Expect below-RL success at first; gains language and non-colour-coded objects |

**FROZEN (user, 2026-12-11): v15 `model_4799` + `v15_bodysafe/export` + `output/dev/safety/safety_cfg_v15.json`; also v12, `v13_init`, v13 `model_4400`. Never modify or delete; new work starts from copies. Re-confirmed 23:50 ("keep them intact and never touch them"); file list, checksums and reproduction: section 2h. Shared-code changes must keep the default code path identical (opt-in flags) and be re-verified with the reproduction in section 2g.** **Handoff (Dec 18)** [Setup and archives](HANDOFF.md). **21 Dec · [Independent Step 39 review](#review-39-dec21)** · Registered results reproduced. Grip rankings reverse in all six policy/seed cells, with v15 Isaac individually uncertain. New exploratory findings include an early lift gap, all four prior harms on seed 12 and a pilot agreement rule at 35.5% cost. No adoption or new runs. **Original handover follows.** **Dec 22 19:00 · [Step 40 results and opinion](#step40-results)** · 1,152/1,152 valid. Closing-versus-opening disagreement confirmed on fresh seeds in four policies (H1 and H3 pass, 4/4); no detectable engine difference in arm speed 0.6 / 0.85 or in the 2 × 2 interaction; agreement rule **inconclusive**, method claim not supported. **Last proof-only test (user). Nothing is running.** Next: the user decides on writing. **Dec 21 22:00 · [Step 39 results and opinion](#step39-results)** · 720/720 valid. **The grip disagreement generalises:** C(c13 − o07) v17b −9.6 [−12.7, −6.5] (H1, 5th replication), v15 −6.5 [−10.0, −3.0], v13 −6.0 [−9.5, −2.5] (H2 both PASS); in all three, MuJoCo prefers slower opening and Isaac faster closing. Arm speed mostly agrees in direction (fast clearly worse everywhere; flagged size gaps v17b fast +5.6, v15 slow −4.9). The adaptive procedure had the lowest loss (1.98 pp) and fewest harmful adoptions but failed its registered cost bar (69% vs 60% of full two-engine cost). The fixed prior pick was harmful in a third of selections. Nothing running; next steps await the user's decision. **Dec 21 (later) · [Scoring fix and budget curve](#budget-dec21)** · P4 rescored against one reference: 7/8, 1/1, meets the registered rule, but only on its own split; as-run report reproduced byte for byte and kept. Budget curve (offline, six seeds): detecting the −8.6 pp grip gap from one seed takes ~1,000 episodes per setting per engine (98% vs 67% at 512); 80% power needs ≈920 / 2,400 / 6,500 episodes for 8 / 5 / 3 pp. The Step 37 eight-item benchmark has a split-half ceiling of 5/8, so its 7/8 rule was underpowered. MuJoCo-heavy allocation gives only modest gains; no selection rule beats the fixed c13. Nothing running. **Dec 21 · [Independent review and scoring correction](#review-37-dec21)** · [Step 37](#step37-results) 512/512. The v17b grip effect replicated. Balanced replay understated the gap while giving the same point-estimate choices. The original P4 verdict mixes reference sets. Consistent probe exclusion gives 7/8 and 1/1 on its specified split, but no seed-disjoint split passes. No dependable shortcut or minimum budget established. Pooled v17b c13 minus o07 on seeds 5–10 was −2.26 pp in MuJoCo, +6.35 in Isaac. Next question proposed only — choose a setting at measured cost with explicit loss limits. See the [original answer](#answer-dec21), [reviewer message](output/vla/q37/reviewer_message_37.md) and [earlier direction](#direction-dec20) for provenance. **Dec 20 · [Step 36 results](#step36-results)** · all four registered tests PASS on fresh seeds 7+8 (432 runs, valid): under full feedback the engines pick opposite grip settings for the actual 35A2 decision (C_dec −10.3 [−13.9, −6.8]; following MuJoCo costs Isaac 7.2 pp stable finish); balanced replay of identical commands does not show it (−1.7 [−3.7, +0.4]; full − replay −8.6 [−12.6, −4.6]); handing over to the policy at grasp onset restores it fully (−11.4). Exception: on the box replay sees most of it. One policy so far; next Step 37 (second policy V19c). Nothing running. [Response to the review](#step35-response): all four qualifications accepted. [35D](#step35d) (offline, bounded): at grasp onset the engine difference in the policy's grip decision enters mainly through the arm-velocity encoders, independent of rate; the rate-dependent part has no consistent dominant input, so the branch stops. **Dec 20 · [Independent Step 35 review](#step35-review)** · [35C](#step35c-results) F1 and F2 reproduced. On sustained lift, the cross-engine closing-rate difference shifts by −17.9 pp [−24.4, −11.6] from balanced replay to full feedback. Sharing the first closing run attenuates the gap by 11.6 pp. Retry timing supports a later contribution, with no unique 60/40 causal split. The held-out 35A2 choice also changes opening speed, which matters for stable finish. Proposed next steps are a bounded offline input check and a fresh matched c13 vs o07 decision test. No new runs launched. [Original reviewer message](output/vla/q35/reviewer_message_35.md). **Dec 20 · [Step 35B results](#step35b-results)** · open-loop replay of identical commands in both engines (96 runs): without the policy the engines AGREE on the closing-rate effect on sustained lift (MuJoCo +27.3, Isaac +26.9, difference **+0.4 [−4.0, +4.7]**; B1 and B2 not confirmed). The closed-loop disagreement (35A: −17.4) therefore comes from the policy's feedback. Exploratory: most of the closed-loop difference already exists by the end of the first grasp attempt (c13 − c07 by attempt 1: MuJoCo −2.0, Isaac +12.6). Identical commands still leave the wrist 1.7–3.6 cm apart between engines. Next: 35C hand-over test (identical commands up to the start / end of the first grasp, then the policy). **Dec 20 · [Step 35A2 results](#step35a2-results)** · held-out decision test on fresh seeds 5+6 (144 runs): following MuJoCo's grip choice costs **5.6 [3.2, 7.8] pp** stable finish in Isaac (D1, D4 confirmed); MuJoCo's own preference is weak on stable finish (+2.1 [−0.3, +4.6], D2 not confirmed) but clear on kept (+4.5 [2.1, 6.9]). Nothing running. **Dec 20 · [Step 35A results](#step35a-results)** · 168 runs, seed 4: grip-rate disagreement replicated a 3rd time (H2, −14.9 [−19.9, −10.2]); for lifting, the closing rate alone carries it (H3: C_close −17.4, C_open −1.1); for stable finish, closing and opening contribute about equally (H1 not confirmed). MuJoCo's best choice is slow opening, Isaac's fast closing; held-out cost of following MuJoCo 5.9 [−0.7, 11.7] pp, not established. v15 recheck PASS (110/128). Disk: deleted 11 GB of per-episode npz traces of finished Steps 24–31A2 (reports, JSON and logs kept). **Dec 19 · [Step 34E2 results](#step34e2-results)** · confirmation on new layouts (seed 3, 120 runs): H1 CONFIRMED (grip rate ×1.3, which scales closing AND opening, on stable finish: MuJoCo −3.2, Isaac +3.5, difference −6.6 [−11.5, −1.8]); H2 NOT confirmed (slow arm difference −2.7 [−8.2, +3.0], same direction); H3 half (V19c agrees; grip ×0.7 now disagrees, +7.7 [+3.2, +12.1]); H4 CONFIRMED (per-trial excess > 0 on all 4 objects). Pooled regret 4.6 [0.0, 10.7], rule not met. Seeds 2+3 (descriptive): Isaac rewards a faster grip rate strongly (gr13 − gr07 = +11.5 pp), MuJoCo does not (−1.1); difference −12.7 [−16.5, −9.1], same sign on all four objects. Correction after the 2nd review of Dec 19: `--grasp_rate` limits closing and opening symmetrically in both engines, so this is a grip-rate effect, not a closing-speed effect. Nothing running. **Dec 19 · [Step 34C/E](#step34ce)** · 34E (fresh layouts, 120 runs): the engines disagree on the effect of 2 of 4 changes on stable finish; faster grip closing ×1.3 is −3.3 pp in MuJoCo and +5.5 in Isaac (difference −8.7 [−13.5, −4.1]); slower arm +2.1 vs +7.6. Pooled best choice is the same (slow arm, regret 0); tall narrow cylinder regret 6–9 pp. Per-trial disagreement replicates on fresh layouts. 34C: identical body parameters; solver, damping, integrator, self-collision and a settled start do not remove the early arm-response gap or the outcome disagreement. **Dec 19 · [Step 34A/B](#step34)** · v15 default-path check PASS (109/128). Removing the three MuJoCo-only differences (finger offset, balance feedback, cube inertia) does not reduce cross-engine disagreement (topple excess change −5.9 to +5.0 pp, stable finish 0 to +3.7, CIs mostly include 0). Redrawing finger offsets per run drops repeat AUC 0.92 → 0.78. Without any policy, holding the start pose already gives a 20–27 mm wrist gap within 0.2 s despite identical nominal parameters. Reference unchanged, nothing running. **Dec 19 · [Step 33 independent review](#step33-review)** · [Overnight data](#step33) show excess disagreement between engines on matched starts, also on the common stable finish. Repeat-based AUC measures ranking from known starts. No sensor limit established. More than half the +0.4 s positives had already toppled. Re-standardization reduces alarms on successes but also timely warnings on failures. [Step 32A](#step32a) interventions remain unproven. Reference unchanged. Check v15 before committing the new Isaac changes. No new runs launched in review. **Dec 18 · [Research review and new offline evidence](#view-value-review)** · Assigning the turn by instruction beat random allocation at the same turn count in two archive reconstructions. Simple score models showed no clear improvement over the absolute rule. [Literature, caveats and 28B pilot](docs/ACTIVE_PERCEPTION_REVIEW.md). Reference unchanged. Nothing launched. **Dec 18 · [Step 31B.3 complete](#step31b3-results)**. Matched scoring on 5,376 saved trials confirms a diameter gap in both engines. Narrow cylinders were much more tilted at lift. Loss stages differed by simulator. The opt-in startup change missed its threshold and stays off. [31B.1 v3](output/vla/q31b1_v3/report.md) removes raw mask timing leakage and still stops. Six Isaac checks complete, v15 success 109/128, no pending jobs. Keep v17b 5400 + `look_raise_abs` + `--done_hold`. [31B.3 plan](#step31b3) · [31B.2 protocol](#step31b2) · [Report](output/vla/q31b3/report.md). **Status (Dec 18, Step 31A2 reviewed)** [Independent review and proposed feasibility test](#step31a2-review) · [Protocol](#step31a2) · [Results](#step31a2-results). Keep v17b 5400 + `look_raise_abs` + `--done_hold` as the simulation reference. All four stress comparisons passed the registered margins. Observed falls after placement fell from 30 to 0 across stresses. Repeat 0 had 25 mismatches in 1,651 live firings, 18 already present at expert handover. The required diagnosis is below. No new runs launched. **Status (Dec 17, Step 31A reviewed)** [Independent review and proposed next experiments](#step31a-review). Reference = v17b 5400 + look_raise_abs + `--done_hold` under the [registered adoption rule](#step31a-live). [Live results](#step31a-results) show late falls 10 → 1, same 1,125/1,536 kept requests, both kept 412 → 424 of 768. V19c stays rejected. Trigger firings can occur without a correct lift. Check robustness and recovery first, then matched 31B. No new runs launched. Earlier: **Status (Dec 17, independent review)** [Phase 4 audit and next steps](#step30-p4-review). V19c failed the Isaac promotion test. v17b + `look_raise_abs` remains the reference. Under abs, 41 vs 11 placements were followed by a fall, while losses without a fall were 67 vs 74 (V19c vs v17b). All 15 traced V19c abs placement losses with a fall kept the target within 1 cm horizontally up to the fall. Diagnose late balance separately from tall-cylinder acquisition. Retain the comparison checkpoints. [Registered results](#step30-p4-results). No new runs launched. Earlier: **Status (Dec 16, 21:30 Berlin)** [Step 30 Phase 3 results](#step30-p3-results): **V19c (topple term, 35% cylinders) PASSES the shape screen**: standing cylinders +6.6 pp, blocks +5.6, falls −1.0; it repeats on 6 new seeds; pusher L4 +1.8, L0 −3.1 (at end −0.5). The V19d control (no topple) is worse than v17b, so the gain is not just extra training. Reviewer approved (Dec 17): V19c exported to `output/deploy/v19c6199`; [Phase 4 Isaac comparison](#step30-p4) (96 runs + 12 MuJoCo L0 jobs) running in `pp_q30i`. Earlier (18:44) V19c and V19d were started on the two A40s, with 45 MuJoCo jobs queued in `pp_v19cd_eval`. [Independent 28B geometry check](#review-28b-yaw) found a bottom-edge confound and an absolute-yaw shortcut. [Phase 3 decision and queue](#step30-p3). V19c tests the topple term at 35% cylinders. V19d is matched extra training without that term. v17b stays frozen. Step 30 Phase 2 screen done ([results](#step30-p2-results)): V19b (topple penalty) standing cylinders +7.4 pp, dropped off table −5.7, but blocks −3.5 and pusher success −2.9/−4.4; V19a weaker. Both STOP under the pre-registered gate (no export, no Isaac). 28B geometry: from the start pose only the right edge can hide a reachable object ([28B prep](#step28b-geometry)). [Reviewer review of 28A2 and V19 handoff](#review-28a2-v19). [28A2](#step28a2-results) complete. V1 +9.4 pp, B1 +18.9 pp. Use `look_raise_abs` as the working reference under the adoption rule. The 186 lone/lone rejections stayed below threshold on both views. [Step 30](#step30-p2) tests grasp acquisition after the [wrapper screen](#step30-p1-dev). Step 28A finished ([results](#step28a-results); 216 runs, protocol PASS): arm clearance `raise` ADOPTED for conditional look (pre-handoff disturbance >1 cm 5.0% → 0.8%, both kept +0.3 [−4.0, +4.4]); not for always-look (both kept −4.0). See the 28A2 review for the revised interpretation of the turning benefit. Always-look no longer beats look on fresh seeds (−0.3) and costs 6× the time.  Step 27 finished ([results](#step27)): on fresh seeds with the sensor-consistent controller, look − always-act both-kept +13.8 pp [+9.2, +18.4] (H1 confirmed); look beats wait (+9.1) and abstain (+13.2); look vs always-look −5.5 [−11.2, +0.1] (no claim; always-look slower, more disturbance).  Step 26b finished ([results](#step26b)): the timing-corrected controller removes stale releases (97% → 2%) but does not improve outcomes; by the pre-registered rule always-act keeps legacy timing, look-fixed passes narrowly. Looking again beats always-act by +7 to +9 pp kept (CIs exclude 0) with 3 repeats.  Step 26 audit ([results](#step26)): head RGB from Isaac RTX is never bit-repeatable, even on the same GPU. The policy replay matched on both GPUs at batch 64. Identical runs disagreed on about 19.5% of outcomes with equal aggregate GPU totals. The cause of 19 early physics differences remains open. Step 25 finished. Both registered tests failed. Looking again recovered 19 of 34 triggered requests, all strict, in an exploratory analysis. No promotion or new jobs. See [Step 25 independent review and Step 26 plan](#step25-review) in §2i for the corrected counts, timing audit and research roadmap. v7 two-step A remains the VLA reference. No robot motion. Candidate v17b `model_5400` packaged in `output/deploy/v17b5400/`. Reference v15 (frozen).** Final policy now v15 `model_4799` (`2026-12-11_14-03-05_v15_bodysafe/export`, same inputs as v13).** v14 timing experiment: no difference. v16 pusher clearance: negative result, stopped. **Previous final (fallback): v13 `model_4400`** (moving cube; export `2026-12-05_18-37-18_v13/export`, 63 inputs incl. camera-based cube velocity, deploy speed 0.75). MuJoCo (384 envs, `check_pusher.py`): cube moved elsewhere during the reach (stage 4, 16–17 cm p50 before the grasp) 76.8–82.6% vs v12 71.1%; static 78.1–82.0% vs v12 76.3%. Isaac zero-shot (2×64, v11b colours, strict 4 cm rule), v13 / v12: clean static 83.6 / 81.3, clean moving 83.6 / 86.7, noise static 70.3 / 63.3, noise moving 64.8 / 63.3; mean 75.6 / 73.6; falls 2.7 / 2.0%. Videos: `output/video/v13_it4400_mujoco_push4.mp4`, `output/video/v13_it4400_isaac_push4.mp4`. Fallback: v12 `model_3800` (`v12/export`, 60 inputs).

**Open issues after v13:** (a) in Isaac the moving-cube gain is small (v12 already handled moved cubes there: 86.7% vs v13 83.6% clean, v13 better with noise); (b) Isaac falls slightly higher for v13 (2.7% vs 2.0%, mostly one seed's layouts); (c) pale cubes are not detected in Isaac at all (25% of episodes with the v12/v13 colour range): use clearly saturated cubes on the robot; (d) the camera velocity estimate is rough (error ~0.17 m/s at 0.27 m/s: latency + occlusion), real-camera check needed. v12 issues below still apply.

**Open issues after v12:** (a) in Isaac 11–17% of placements land 4–6.5 cm from the plate centre (Isaac perception bias ~1 cm); (b) grasp is a fingertip pinch on the cube's upper half (hand turned with the index finger on top, thumb at the cube's top edge); centring it needs a different hand orientation; (c) noise case: the cube is still unseen at the start in 36% of Isaac episodes and those succeed 52%.

## 2c. v13 moving cube (2026-12-05/06): summary
- **Request (user):** make the task harder and adaptive while keeping it realistic and the hard rule (only real-robot
  inputs): the cube moves while the robot reaches; start easy (small moves along the reach direction), end with the
  cube moved to somewhere else in reach, not in the direction the hand is going. Train on top of the current policy
  and keep the existing checkpoints intact.
- **World (sim only, `src/g1pp/pusher_core.py`, shared by MuJoCo and Isaac):** a person / stick pushes the cube on
  the table: horizontal force ≤5 N from a velocity controller toward a target (friction feed-forward, anti-tip
  torque), never a teleport. The push starts when the hand comes within a per-stage random distance of the cube (or at
  a random time) and stops at the target, after 3 s, or as soon as the robot touches the cube. A grasped or carried
  cube is never moved. Targets stay inside the reachable layout and the push path keeps ≥13 cm from the plate. A
  visual-only capsule (skin-coloured hand or neutral stick, random size; no collision) is rendered behind the cube,
  so the camera sees the occluder and, for skin tones, reddish pixels near the cube.
- **Curriculum (`mdp/pusher.py`, `Curriculum/push/*` in the logs):** 30% static episodes; stages 1 short push along
  the approach (3–6 cm), 2 any direction (3–8 cm), 3 longer sideways/back (6–15 cm), 4 anywhere else in reach
  (≥12 cm, not within 60° of the approach, 0.2–0.4 m/s, started earlier, up to 2 moves). Level +1 when stage-L
  success ≥ 0.85 × static success over 1500 episodes. Level 4 was reached at ~it3930 (130 iterations after the start).
- **Actor change (allowed by the rule):** + cube velocity (3) from consecutive camera estimates
  (`EstimateTracker(with_vel=True)`: finite difference over the measured frame gap, low-pass 0.5, ≤1 m/s, 0 after a
  0.25 s gap). 63 inputs. DESIGN.md table updated. Critic: + push state (5).
- **Warm start that keeps v12 intact:** `scripts/dev/grow_checkpoint.py` copied v12 `model_3800` into
  `logs/rsl_rl/g1_pick_place/v13_init/` with zero-weight columns (and zero Adam moments) for the new inputs, so the
  network starts exactly as v12. v12's directory was never written.
- **Result, final `model_4400`:** MuJoCo 384 envs: cube moved elsewhere 76.8–82.6% (v12 71.1%), static
  78.1–82.0% (v12 76.3%); Isaac 2×64 with v11b colours: mean of 4 conditions 75.6% (v12 73.6%), clearly better with
  sensor noise and a static cube (70.3 vs 63.3%), slightly worse clean + moving (83.6 vs 86.7%); falls 2.7% vs 2.0%.
  `model_4800` was equal in MuJoCo but fell 5.7% in Isaac. Details per check: v13 row in section 7.
- **Evaluation notes:** a 384-env MuJoCo eval varies ±4 points between runs (`check_pusher.py` has no fixed seed);
  64-env Isaac runs vary more, so pair seeds and pool. Isaac with the v12/v13 colour range loses 25% of episodes to
  pale cubes that are never detected (both policies): compare with `--appearance_from` the v11b spec.

## 2d. Camera timing review and v13 hardware replay (2026-12-11)

The original v13 tracker could present the first image immediately, even when the sampled camera latency
was four control steps. It also drew separate phases and delays for cube and plate detections from the
same image. Both affect what the controller can know while reaching for a moving cube.

MuJoCo and Isaac now deliver both detections from an exposure together after the configured delay.
Startup and partial resets clear pending frames. Dropped packets advance age while a delivered image
can report a missed cube and a visible plate. Both simulators use the same `RGBDTracker` as recorded
camera replay. It uses exposure timestamps for velocity and ignores duplicate and out-of-order images.
Age still measures time since the last accepted detection at the control loop. The network receives
the same 63 features. A fresh export of `model_4400` matched the archived ONNX byte for byte.

| MuJoCo, seed 41, 128 trials per cell, v13 it4400 | Original timing | Shared RGB-D timing |
|---|---:|---:|
| Static, successful placement / falls | 102 / 3 | 103 / 1 |
| Level-4 push enabled, successful placement / falls | 103 / 2 | 97 / 3 |

These are counts over scheduled episodes. A push can be pre-empted by a grasp. The camera change also
changes random draws, so the common seed does not guarantee identical layouts or noise histories.
On seed 42 the corrected stream gave 100/128 static placements and 3 falls. With level 4 enabled,
a push started in 107/128 episodes. Across all 128 level-4 episodes, 120
reached the grasp criterion, 104 lifted, and 92 placed. The updated evaluator counts pushes during
the scored episode. Disregard the older `cube_moved_frac` field, which sampled after automatic resets.
[MuJoCo metrics](output/dev/camera_timing)

Isaac with sensor noise, level-4 pushes, seed 1 and v11b colours produced **46/64 placements and
3/64 falls**, versus 41/64 and 0/64 in the archived run. The same 4400 ONNX ran in both. The new
run's median/p90 reported horizontal cube speed was 0.052/0.162 m/s when the cube's horizontal world
speed was below 0.01 m/s. This includes motion of the pelvis-relative camera estimate. A still-cube
clip with the waist moving would help distinguish frame-transform and timing errors from true motion.
The single-seed comparisons establish that the pipeline runs, with mixed task outcomes.
[Updated Isaac run](output/isaac/v13_4400_shared_rgbd_push4_noise_s1.json) ·
[Archived Isaac run](output/isaac/isaac_v13_it4400_push4_noise_v11bcol_s1.json)

**Physical measurement to do next.** Record short D435 clips of a still cube, a cube moved across
the field of view, and a cube briefly hidden by the hand. Save aligned depth and colour, intrinsics,
waist encoder angles at each exposure, and capture and arrival times on a common monotonic clock.
`scripts/real/check_perception.py RECORDING --sequence --calib camera_calib.json` reports median
and p95 transport delay and the 13 camera inputs at every 50 Hz tick. The checker applies the fitted
depth scale and camera mount. Optional tape measurements are used for scoring alone. A synthetic
recording tests the full replay path, including changing those references without affecting the features.
The 20–80 ms training range and real velocity error still need hardware measurements.

Then compare commanded and encoder-measured hand closure during an unassisted tabletop grasp and lift.
The loss between grasp and lift in the seed-42 run makes retention a candidate for measurement.
The simulated counts alone cannot distinguish slip, early closure and a hand that reached the wrong spot.

## 2e. Plan of 2026-12-11 (user: "continue, do all of them, check every half an hour"; VLA parked)
Agreed with the review of 2d: keep the shared-RGB-D timing fix, keep v13 `model_4400` as the baseline, real camera
data before more PPO where it decides training ranges; safety layer before any powered grasp trial.
1. **Matched-control fine-tune (running since 13:37, GPU 1):** two runs from v13 `model_4400`, same budget (400 it,
   entropy 0, seed 1): `v14a_shared` (corrected timing, task `G1-Dex3-PickPlace-Cam`) and `v14b_legacy` (original
   v13 timing restored as `perception.LegacySimStream`, task `G1-Dex3-PickPlace-Cam-LegacyTiming`, control arm
   only). Evaluate both finals + frozen 4400 under the corrected timing on pooled seeds (`check_pusher.py --seed`,
   3×128, level 4 + static), then Isaac (2×64, v11b colours, noise + clean).
2. **Runtime safety layer** (`src/g1pp/safety.py`, sim test `scripts/dev/check_safety.py`): workspace / joint-limit
   clamp on the commanded targets, measured-torque and joint-speed guards, IMU tilt guard, camera watchdog, e-stop;
   must not trip in normal episodes and must catch injected faults.
3. **Isaac self-collision on** (`run_policy.py --self_collision`) and re-test.
4. **D435 recording tool + protocol** (still / cube moving / waist sweep / hand occlusion; common clock), feeding
   `scripts/real/check_perception.py --sequence`. **Written, untested (no hardware):** `scripts/real/record_d435.py`
   (RealSense global time = host clock, aligned depth, waist encoders from `rt/lowstate` interpolated at capture,
   `--dry_check`), protocol + pass criteria in `docs/real_recording_protocol.md` (A).
5. **Grasp-trial logging plan** (commanded + measured fingers, side video) for the first powered grasp test.
   **Written, untested:** `scripts/real/log_robot_state.py` (passive: lowstate, `rt/arm_sdk`, Dex3 state + cmd, host
   clock) and the trial procedure in `docs/real_recording_protocol.md` (B).
6. Then the colliding pusher (collision plan step 3).
- **Eval note (13:30):** `check_pusher.py --seed` is not bit-repeatable on GPU (same seed: 79.7% / 78.1%, falls
  2.3% / 0%): pool ≥3 seeds. 4400 at level 4, seed 7: legacy timing 78.1%, shared 79.7% / 78.1%.

## 2f. Runtime safety layer and the arm-on-torso finding (2026-12-11)
- **`src/g1pp/safety.py`** (pure torch, robot side): `SafetyMonitor.step(q, dq, tau, q_cmd, grav_b, frame_age,
  estop)` → safe arm target + flags. Uses only robot signals (encoders, `tau_est`, IMU quaternion, the commanded
  target, camera frame age, e-stop). Checks: soft joint limits + target slew clamp (copy of the rate limiter),
  workspace (torch FK of grasp site + wrist from the MJCF, `Chain.from_mjcf`, matches MuJoCo to 2e-7 m; box, torso
  keep-out cylinder, table keep-out from two setup constants: table top height and front edge in the pelvis frame),
  sustained speed / torque / tracking error, tilt, camera watchdog (hold, no latch), e-stop. Faults latch: arm held
  at the measured pose, hand keeps its last command. `mode="observe"` = flags only.
- **`scripts/dev/check_safety.py`**: `--phase calib` (observe; signal distributions → calibrated config),
  `observe` (false trips), `inject --fault table|table_ws|push|camera|slap` (enforce, half the envs injected).
  `--contacts` replays sampled states on CPU MuJoCo and tallies right-arm contact pairs.
- **Finding (v13 `model_4400`, 128 envs, level 4, seed 1):** the right upper arm (`right_shoulder_yaw_link`)
  touches the torso in **40% of all steps (89% of episodes)**; an arm motor is at ≥95% of its torque limit in 8.5%
  of steps (>0.5 s in 34% of episodes), mostly the shoulder roll pinned at 25 Nm with up to 0.8 rad tracking error
  while carrying. Arm commanded targets also enter the torso cylinder and go >3 cm below the table top. So the monitor
  trips in about half of normal episodes, correctly: the policy leans its arm on its own body. MuJoCo has right
  arm vs body collisions on (robot.py contype), Isaac had them off (so Isaac let the arm pass through the torso).
  On the robot this is sustained full torque into its own torso: fix in training before calibrating the monitor.
- **v15 `v15_bodysafe`** (tmux `pp_v15`, GPU 1, started 14:03, task `G1-Dex3-PickPlace-Cam-BodySafe`): from v13
  `model_4400`, corrected timing, 400 it, entropy 0, seed 1 (matched to v14a; only difference the penalties).
  New reward terms (rewards only, sim contact/torque): `arm_body` (contact sensor right-arm subtree vs pelvis
  subtree, force above 2 N, weight −1) and `torque_sat` (Σ relu(|τ|/effort − 0.7)², weight −20). Default task has
  them at weight 0 (`make_env_cfg(body_safety=0)`).
- **Finding 2: the gripper runs into the person's hand / stick (the pusher).** `check_pusher.py` now reports the
  hand-pusher clearance (right hand + wrist body origins to the capsule axis minus radius). v13 4400, level 4, 128,
  seed 1: inside the capsule in **19%** of pushed episodes, < 3 cm in 28% (success 78.1%). The v13 world makes the
  pusher vanish the instant the push ends (when the robot touches the cube), so there was nothing to avoid.
  With a realistic withdrawal (`--withdraw 0.5`: the hand / stick pulls back along its axis at 0.3 m/s for 0.5 s,
  still visible): inside in **50%**, < 3 cm in 70%, pushed success 79 → 74%.
- **v16 world + reward (written, opt-in, not trained yet):** `PushWorld(withdraw_s, withdraw_speed)` (+ `visible`,
  default 0 = v13 behaviour, Isaac uses `visible` too), reward `pusher_clear` (Σ relu(4 cm − clearance)/4 cm while
  visible, weight −1, reward only). Task `G1-Dex3-PickPlace-Cam-Safe` = body safety + pusher safety. The actor
  can only infer where the pusher is from the cube's motion (it is behind the cube along the push); no new input.
  Plan: fine-tune from the v15 final once GPU 1 is free.
- **Isaac self-collision:** `run_policy.py --self_collision` (PhysX self-collisions on). `--hold` stand test with
  self-collisions on: stands, fell 0%.
- Check 14:19: v14a / v14b it4504, both level 4, windows top-stage 0.77 / static 0.78 (identical), success reward
  6.6 / 7.3, falls 0.19 / 0.09, drops 0.19 / 0.22, std 0.29, no NaN. v15 it4428: level 2, success reward 7.1,
  `arm_body` −5.6/episode (rising as episodes lengthen), `torque_sat` −0.16. Iteration time 36 s (3 runs + Isaac on
  GPU 1): v14 ends ~17:20, v15 ~18:00.
- Check 14:55: v14a / v14b it4572, level 4, windows top 0.77 / 0.77, static 0.76 / 0.79, success reward 6.5 / 7.0,
  falls 0.19 / 0.19, std 0.28, 32 s/it: still equal. **v15 it4492: `arm_body` −5.6 → −0.23/episode, `torque_sat`
  −0.16 → −0.007 (penalties learned in ~60 it), level 3, windows top 0.78 / static 0.78, success reward 6.7**: no
  cost to the task so far; check_safety on `model_4600` when saved. Isaac self-collision on, v13 4400 push 4 clean
  v11b colours seed 0: **87.5%, fell 1.6%** (self-collision off, same seed: 87.5%, fell 0%); seed 1 running.
  Seed 1: 68.8%, fell 4.7%, dropped 3.1% (off: 79.7%, fell 7.8%). **Pooled 2×64: self-collision on 78.1% vs off
  83.6%** (−5.5, at the edge of 64-env noise; consistent with the arm leaning on the torso). From now on Isaac tests
  of new policies use `--self_collision` (closer to MuJoCo and the real robot); compare v15 vs 4400 that way.
- Check 15:25: v14a it4632 / v14b it4636, level 4, windows top 0.77 / 0.78, static 0.76 / 0.80, success reward
  6.7 / 7.0, falls 0.13 / 0.19, std 0.27–0.28, 27.5 s/it (ends ~16:45). v15 it4556: **level 4**, windows top 0.77 /
  static 0.78, success reward 6.8, `arm_body` −0.05, `torque_sat` −0.004, falls 0.31 in the last iteration (watch).
- Check 15:55: v14a it4696 / v14b it4700, level 4, windows top 0.76 / 0.79, static 0.78 / 0.79, success reward
  7.6 / 6.8, falls 0.09 / 0.06: still equal, end ~16:45. v15 it4620 level 4 (windows 0.77 / 0.76, falls 0.22).
  **`check_safety.py` v15 `model_4600` vs v13 4400 (128, level 4, seed 1): arm-body contact 40% → 2.0% of steps
  (episodes 89% → 71%, now brief touches), arm torque ≥95% of limit 8.5% → 0.26% of steps, >0.5 s saturated 34% →
  0.8% of episodes; latched trips in successful episodes 53% → 3.9% (default thresholds; the rest: tilt 3%, speed
  1%); success 77.3 → 79.7% (one seed), fell 1.6%.** Sustained max torque now well under the limits (shoulder roll
  18 Nm of 25). Still flagged (non-latching): workspace in 63% of successful episodes (targets inside the 12 cm torso
  cylinder 33%, targets > 3 cm below the table top 39%, from pressing down while grasping; real site stays ≥ 1.7 cm
  above the table): the workspace limits must be calibrated on v15 before enforce mode (next).
- Check 16:25: v14a / v14b it4760, windows top 0.79 / 0.80, static 0.78 / 0.79, success reward 7.1 / 7.3, falls
  0.22 / 0.09 (single iteration), end ~16:43. v15 it4684 (windows 0.76 / 0.76, falls 0.31, end ~17:20). Pooled eval
  queued (tmux `pp_v14eval`, `output/dev/v14_eval/`: 4400 / v14a final / v14b final × seeds 1–3 × level 4 / 0, 128
  envs, corrected timing); starts when both finals exist.
- Check 16:55: v14a / v14b finished (`model_4799`); pooled eval running (8/18 done; first seed noisy as expected).
  v15 at it4784. Queued (`pp_v15eval`, `output/dev/v14_eval/v15_then_v16.sh`): when v15 `model_4799` exists, start
  **v16** (`pp_v16`, task `-Safe`, from v15 final, 400 it, entropy 0) and evaluate v15 final with the same 3-seed
  protocol + `check_safety.py`.
- **Result 17:25, matched timing fine-tune (item 1), pooled 3 seeds × 128 (384 episodes, SE ≈ 2 pts), corrected
  timing, moving (level 4) / static, falls:** 4400 78.4 / 79.2 (2.1 / 2.9%), v14a (corrected) 77.6 / 77.6
  (1.8 / 2.1%), v14b (legacy) 77.9 / 78.9 (1.0 / 1.6%), v15 (body safety) 76.3 / 77.9 (2.1 / 0.8%). **All equal
  within noise: 400 more iterations under either timing gained nothing, and the timing fix costs nothing.** No v14
  winner, so no v14 Isaac test. v14a / v14b runs, consoles and the legacy-timing code path (`LegacySimStream`,
  task `-LegacyTiming`, `check_pusher --timing`) deleted; eval JSONs kept in `output/dev/v14_eval/`.
- **v15 final (`model_4799`, export in `v15_bodysafe/export`):** same success as 4400, arm-body contact 2.1% of steps
  (4400: 40%), torque saturation 0.2% of steps, no episode > 0.5 s saturated (4400: 34%), latched trips in successful
  episodes 2.9% (default thresholds). **Candidate final, pending Isaac** (`pp_isaacv15`, v15 vs 4400, self-collision
  on, push 4, clean + noise, 2×64, `output/dev/v14_eval/isaac_v15_log.txt`).
- **v16 `v16_safe`** (tmux `pp_v16`, started 17:00): from v15 `model_4799`, task `-Safe` (pusher withdraws 0.5 s,
  `pusher_clear` penalty), 400 it (to it5199), entropy 0, 9 s/it alone. it4931: level 4, success reward 7.0,
  `pusher_clear` −0.03/episode.
- Check 17:55: Isaac (self-collision on, push 4, v11b colours) seed 0: clean 4400 90.6% / v15 89.1% (fell 0 / 1.6%),
  noise 4400 57.8%, rest running. **v16 first try too weak:** `model_5000` (200 it) with the withdrawing pusher
  (`check_pusher --withdraw 0.5`, level 4, 128, seed 1): hand inside the pusher in 43.6% of pushed episodes, < 3 cm
  68% (v15 final: 43.4% / 66%), success 78.9% (v15 75.0%). Penalty was −0.03/episode. **Restarted 17:59** from v15
  `model_4799` with `pusher_clear` weight −10 (−0.5/episode at the start); first run deleted.
- Check 18:25: v16 it4907, level 4, windows top 0.76 / static 0.78, success reward 6.7, `pusher_clear` −0.26
  (from −0.5: learning), falls 0.19, 14 s/it (with Isaac). Isaac (self-col, push 4, v11b colours), 4400 / v15:
  s0 clean 90.6 / 89.1, s0 noise 57.8 / 59.4, s1 clean 82.8 / 81.3 (equal so far); s1 noise running. The 30-min check
  prompt was updated to the current plan (v16, Isaac v15, safety calibration).
- **Isaac v15 vs 4400 done (self-collision on, push 4, v11b colours, 2×64 pooled), 4400 / v15:** clean 86.7 / 85.2,
  noise 64.8 / 65.6, falls 2.7 / 3.9%. Equal. **Decision: final policy = v15 `model_4799`** (same success in MuJoCo
  and Isaac, arm no longer leans on the torso, torque saturation gone). v13 `model_4400` stays as the fallback.
- **v16 stopped, negative result (19:00).** With weight −10 the training penalty halved, but at `model_5000` the
  hand was inside the withdrawing pusher in 52% of pushed episodes (v15 43%). Why: when the cube is pushed towards
  the robot the person's finger is right behind the cube's far face, so any grasp wraps fingers onto it, and the
  actor has no input that shows the pusher (only the cube's motion). A penalty cannot teach avoidance of something
  the policy cannot perceive. The realistic fix is on the person side (they pull their hand away as the robot
  comes) or a new actor input (hand / person detection), a bigger design change. Run, `-Safe` task and the
  `pusher_clear` reward deleted; `PushWorld(withdraw_s)` and `check_pusher --withdraw` kept as diagnostics.
- **Safety monitor calibration on v15** (`output/dev/safety/safety_cfg_v15.json`, `check_safety.py --phase calib
  --write_cfg`, 256 envs): robust thresholds (p99 over episodes of each episode's sustained max ×1.2), 0.2 s grace
  after start. Fixes found on the way: the table keep-out starts at the table's front face (the start pose hangs
  below the edge), the body keep-out is the G1 collision model in the torso frame (torso capsule r 0.09 + head
  sphere r 0.06, moves with the waist), and a target outside the workspace is still taken if it goes no deeper
  (no deadlock when starting inside a keep-out). Calibrated: floor margin 6 cm (the policy presses targets ≤ 4 cm
  into the table while grasping, p99; the real site stays ≥ 1.3 cm above), body margin set to 2 cm (in ~1% of
  carries v15 commands the hand into its head sphere, cube held up near the face: blocked by the monitor).
  False-trip check (fresh seed) and injected faults (table, table_ws, push, camera, slap; enforce mode) running in
  tmux `pp_safety`.
- **Safety monitor results (v15 final + `safety_cfg_v15.json`, 256 envs; inject = half the envs injected at 2.4 s,
  enforce mode):**
  | Test | Result |
  |---|---|
  | Normal episodes (observe, fresh seed 12) | latched in 4.6% of successful episodes (tilt 3%, speed 3%, torque 2%); every fall latched, median 8 steps before the fall |
  | `table`: arm driven down into the table, floor keep-out off | latched 96% (torque guard 89%), median 0.8 s after the start of the injection; real site stopped ≥ 2.3 cm above the table |
  | `table_ws`: same with the table keep-out on | keep-out flags 48%, latched 65% (the 6 cm floor margin still allows pressing; torque guard catches it) |
  | `push`: 250 N shove on the pelvis for 0.4 s (84% fall) | tilt latch 89%, latched before every fall, but only ~2 steps ahead (tilt is a late guard; normal tilt p99 0.29 rad leaves no room to lower 0.35) |
  | `camera`: no frames for 1 s | arm target held exactly (max change 0.0), resumes after; success 71% vs 76% control |
  | `slap`: 60 N on the wrist for 0.1 s | latched 48% (speed guard), 6 steps after |
  | Control halves (enforce, no fault) | success 69–80%, latched 4–6% |
  Open: the floor margin is loose because the policy presses targets into the table; slaps are caught half the time.
- **Videos (v15 milestone):** `output/video/v15_it4799_mujoco_push4.mp4`, `output/video/v15_it4799_isaac_push4.mp4`
  (self-collision on, v11b colours, 8 envs). Temporary scripts / logs deleted.
- **User 2026-12-11 ~19:30: freeze the good results; next direction = more realistic and harder task / scene /
  policy, ideas only for now** (suggested: camera depth-noise realism, object variety, recovery after drops, then
  memory policy, clutter + image input, new tasks). Waiting for the user's choice. Queued: `--hold` stand
  test + v13 4400 push 4 clean, v11b colours, 2×64 (tmux `pp_selfcol`, `output/dev/safety/isaac_selfcol.log`).

## 2g. v17 realism stage 1: full report (2026-12-11 19:35–23:30)
User: "freeze the good ones … make the policy, task and scene more realistic and harder" → my ordered list, then
"go exactly with the order that you already suggested": (1) camera realism + object variety + recovery = **v17** →
(2) memory policy (GRU) → (3) table clutter + image (CNN) student → (4) colour-commanded pick, bowl / stack /
handover. At 23:10 the user questioned whether to continue v17 and asked for this full report, a reviewer message
and a check that the previous findings are intact and reproducible.

**Hard-rule check.** Everything in v17 is world-side (camera emulation, object shapes, physics events). **Actor
inputs are unchanged** (63: joints 17 + 17, IMU 6, last action 10, camera objects 13), DESIGN.md table unchanged.
The slip trigger reads sim state (carried, lift, distance to plate) — that is world emulation (like the pusher),
never an input. The camera still sees only rendered RGB + depth; masks come from colour thresholds.

### What was built
Task `G1-Dex3-PickPlace-Cam-V17` = `make_env_cfg(body_safety=1.0, realism=True)`; default tasks unchanged in intent.
- **Camera** (`perception.SimPerceptionNoiseCfg`, values in `env_cfg.CAMERA_EXTRA`; default off): auto-exposure gain
  settles over 1–6 frames per episode, motion blur (blend up to 30% of the previous raw frame), smooth depth warp up
  to 6 mm at 1 m (×z², bilinear 3×5 field, D435 "wavy plane").
- **Objects** (`mdp.object_shapes`, startup, per env): 65% blocks 4–7 cm per side (aspect ≤1.6), 35% cylinders
  r 2–3.3 cm, height 4–8 cm; 20% of cylinder episodes spawn lying. The object body holds a box and a cylinder geom,
  the inactive one shrunk to 3 mm inside (`scene.TINY`); broadphase bounds recomputed. Plate 12–20 cm (×0.75–1.25).
  Rest / place heights from the orientation-aware support half-height (`common.object_support_half`), per-env plate
  size (`common.plate_half`); success radius = clamp(plate half − 4 cm, 2 cm, 4 cm) (= 4 cm on the 16 cm plate).
- **Recovery** (slip in `mdp/pusher.cube_pusher`, armed by `reset_pusher(slip_p=0.25)`): while carried ≥2 cm high
  and ≥8 cm from the plate, hazard 0.1/step, a pulse (random sideways + down) of mass × 30–80 m/s² (≤20 N), ≤8
  steps, stops once the object is out of the hand. Summed with the pusher wrench (one writer); non-finite wrenches
  zeroed. Knocks the object out in 99% of slips (object speed p50 1.0 m/s, max 3.8 m/s).
- **Eval** `scripts/dev/check_v17.py`: one episode per env; success by block / standing / lying cylinder and small
  (<14 cm) / large plate, slip rate, knocked-down, regrasp, success after slip, drops by kind, object speed sanity,
  non-finite count, spawn rest-height error; `--no_realism`, `--slip_p`, `--frames`.

### Runs
- v17 `v17_real` (from a read-only copy of v15 `model_4799`, 20:19): **crashed at it5136, NaN in the critic obs.**
  Cause: the first slip was a fixed 8–20 N for 8 steps — on 30 g objects that is ~670 m/s², tens of m/s once free.
  Fixed as above (mass-scaled, stops when free); `model_5000` kept as the restart point, `model_4800` deleted.
- v17b `v17b_real` (from v17 `model_5000`, 21:42, to it6300, ~10 s/it, GPU 1): stable, no NaN. Training success
  reward 3.4 (it4819) → 3.6 (it5103) → 3.8–4.0 (it5196–5488): **flat since ~it5100**; drops 1.5–2.2 (flat), falls
  0.13–0.38 (noisy), std 0.25 → 0.17. (v15 in its own world ran at success reward ~7.)

### Results (MuJoCo, push level 4, 128 envs per seed; one seed ≈ ±4 points)
| | v15 zero-shot (old slip) | v17 `model_5000` (old slip) | v17b `model_5200` (new slip) |
|---|---|---|---|
| success, per seed | 48.4 / 50.8 / 45.3* | 39.8 / 49.2 / 50.0 | 51.6 / 54.7 / 58.6 |
| pooled | ~50 (s1–s2) | 46 | **55** |
| block | 51–63 | 49–66 | 66–73 |
| standing cylinder | 28–40 | 27–36 | 24–44 |
| lying cylinder | 11–24 (n 9–18) | 0–22 | 10–44 (n 9–11) |
| small plate <14 cm | 27–44 | 34–39 | 42–58 |
| dropped off table | 17–38 | 21–31 | 23–27 |
| — standing cyl / lying | 31–57 / 65–100 | 44–65 / ~80 | 48–68 / 64–70 |
| — block | 1–18 | 3–9 | 0–9 |
| fell | 1.6–3.9 | 0.8–3.9 | 1.6–3.1 |
(*s3 was with `--slip_p 1`.) v15 in its own world (same script, `--no_realism`): 72.7–75.8%.
With every episode armed (256 envs, s4): v17 `model_5000` new slip: success after slip 68%, regrasped 59%. A fair
v15 baseline under the new slip is queued (`output/dev/v17/v15_newslip_*.json`); the old-slip v15 number (26%)
is not comparable.

### Reading
- Camera realism, block sizes, plate sizes and slips are learnable: blocks +8 points over v15 zero-shot, small plates
  better, regrasp after slips happens.
- **Cylinders do not improve** (~600 iterations): they get tipped / knocked and roll off the table (terminates the
  episode). That is ~25% of all episodes and almost all the remaining gap.
- Suspected causes, not yet separated: (a) the level-4 pusher pushes a tall cylinder like a cube → it tips and rolls
  (world artefact, not the policy's fault); (b) no rolling resistance in MuJoCo (condim 4, pyramidal) → a tipped
  cylinder rolls far more freely than a real can on a table; (c) the policy's cube approach (top / side pinch)
  knocks cylinders over; (d) off-table = termination, so the policy never practises recovering a fallen cylinder.
- Training reward is flat and std is shrinking: running to it6300 is unlikely to fix (a)/(b).

### Step 1 + 2 (2026-12-12 00:00–00:40): v17b `model_5400` vs v15, and why v15 fails
Export of v17b 5400: `2026-12-11_21-42-35_v17b_real/export` (63 inputs, same contract). Results `output/dev/step12/`,
Isaac `output/isaac/step12_*.json`. Both evaluators now report `failure_breakdown` (first failing stage per failed
episode: fell, object_off_table, never_seen, not_reached, not_lifted, lost_in_carry, placed_off_centre, not_released;
fractions of all episodes, additive output only).
| test | v15 | v17b 5400 |
|---|---|---|
| MuJoCo pushed (3×128) | 77.1 (77.3 / 73.4 / 80.5) | **81.5** (81.2 / 82.0 / 81.2) |
| MuJoCo static (3×128) | 77.1 | 77.6 |
| MuJoCo v17 world, new slip (3×128) | 48.7 (block 60, standing cyl 35) | 49.8 (block 66, standing cyl 29) |
| Isaac clean push 4, same session (2×64) | 77.3 (75.0 / 79.7) | **89.1** (89.1 / 89.1) |
| Isaac noise push 4, same session (2×64) | 67.2 (62.5 / 71.9) | **71.9** (67.2 / 76.6) |
| falls | 1–9% | 0–5% |
Isaac varies a lot between sessions (v15 clean per seed across three sessions: 75–89%): compare within a session.
**v17b 5400 = lead candidate for the cube task; v15 stays the frozen reference.** **Corrected after review
(2026-12-12 01:00):** not "better everywhere" — better on pushed cubes in both simulators (MuJoCo 313 vs 296/384,
Isaac clean 114 vs 99/128); static MuJoCo tied (298 vs 296/384); standing cylinders worse (36 vs 44/122); Isaac
noise: placed at least once 92 vs 86/128 but **still placed at the end 85 vs 83/128** (7 of v17b's placements are
undone later vs 3 for v15). End-of-episode success is the deployment metric from now on (`success_at_end`; added to
`check_pusher.py` too).
**v15 failure breakdown** (% of episodes), MuJoCo pooled 768 / Isaac noise 128: not lifted (hand reached and closed,
object not lifted) **8.5 / 7.0**; not released 3.9 / 5.5; off-centre 3.1 / 3.9; never seen 2.7 / 3.1; lost in carry
1.3 / 3.9; fell 1.2 / 4.7; not reached 1.7 / 2.4. "Not lifted" is v15's largest category. **Corrected after review:**
this does not hold for v17b in noisy Isaac (counts /128: not released 10, not reached 9, never seen 6, not lifted 4,
lost in carry 3), and the label only says the site came within 4 cm without a carry — not that the fingers closed.
No grasp / reward change until `check_grasp_fail.py` (closure, contacts, push-away, camera error at close) has
separated mistimed close, poor grip and camera-driven miss.

**Reviewer summary (2026-12-12, external review of notes, scripts and saved results):** keep 5400 as lead, v15 as
reference; actor contract verified (no privileged input found); cylinders stay a separate experiment until a physical
rolling / grasp measurement; next evidence to trust most = (a) a recording from the mounted D435 replayed with policy
motion disabled (still cube → moved → briefly occluded), (b) a supported static-cube trial logging commanded vs
measured finger closure **and opening**, after the hardware controller and monitor are verified. Caveats: the
recorder stamps arrival before RGB-D alignment and waist samples at host callback time, so its delay covers only part
of the path to the actuator; the safety calibration is for v15 in sim, not 5400. Actions taken: end-of-episode metric,
recorder timestamps after alignment, safety re-calibration for 5400 in sim (copy of the config), protocol updated.

### Real-robot prep (2026-12-12 00:40)
- `scripts/real/record_d435.py`: also stamps `aligned_s` (after depth-to-colour alignment), reports `align_ms`, a
  `delay_note` (capture→arrival→aligned only; perception, inference, command transport and motor response are not
  in it), and logs the robot's LowState `tick` with the waist samples (`encoder_host_vs_tick_jitter_ms`: host receive
  stamping vs the robot clock). `log_robot_state.py`: lowstate `tick` stored too.
- `tests/test_real_scripts.py` (new, hardware-free): fake RealSense + fake Unitree SDK; runs the recorder end to end,
  feeds the clip to `check_perception.py --sequence` (cube / plate detected 100% on synthetic frames), runs the
  logger (4 topics, ticks). **2/2 OK.** It cannot check real timing, exposure or colours.
- **Robot-side policy core `src/g1pp/runtime.py` (08:40, new):** `PolicyRuntime(export_dir)` = deploy_spec +
  policy.onnx → joint targets from real inputs only (encoder q/dq, raw IMU gyro/acc → `imu.GravityEstimator`, the 13
  camera features from `perception.py`, own last action). Rate-limited arm targets from the encoders at trial start
  (deploy speed 0.75), hand synergy with the rate limit, held joints at the default pose, GRU hidden state carried and
  zeroed by `reset()`; its own torch ONNX executor (MLP + GRU). No hardware library: the Unitree driver and the safety
  monitor wrap it. **Check `scripts/dev/check_runtime.py`** (runtime drives the MuJoCo env with its own actions, sensor
  noise off, 16 envs × 300 steps): observations (joint pos/vel, IMU, last action), arm targets and hand targets
  **identical to the env (max error 0.0)** for v17b 5400 (MLP, 4800 env-steps) and the distilled GRU (v17 world, 4448
  env-steps). The only difference found was training's per-episode hand-speed randomisation (deploy uses nominal 5/s).
  Still missing for hardware: the driver loop (LowCmd/arm_sdk weight ramp, Dex3 command, 500 Hz interpolation) and the
  live perception loop around it.

### Safety monitor for v17b 5400 (sim; 2026-12-12 00:50; v15 config untouched)
Calibration (256 envs, s11, level 4, same procedure as v15) → `output/dev/safety_v17b5400/safety_cfg_v17b5400.json`.
v17b vs v15: arm–body contact 0.95% vs 2.1% of steps (better); torque ≥95% of limit 0.5% vs 0.2% of steps (1.6% of
episodes); commanded hand target below the table top p99 7.7 cm vs ~4 cm → floor margin 0.097 vs 0.06; body margin
0.015 vs 0.02; torque limits lower on waist pitch / elbow, higher on shoulder roll; false latch in successes 3.8% with
default thresholds. Validation (observe s12 + 5 injected faults) running in tmux `pp_safety`.
Grasp diagnosis: the first run (48 rendered envs) hit its 25-min timeout and wrote nothing; re-running with 12
rendered envs (tmux `pp_grasp`, then v15 for comparison).

### Grasp diagnosis → v18 (2026-12-12 01:20)
`scripts/dev/check_grasp_fail.py` (256 envs, level 4, s1; `output/dev/grasp_fail/`). "Not lifted" episodes: v17b 31
(12%), v15 27 (11%). In them the hand **does close (97–100%) and pinch (100%)**, lifts only 2.3–2.5 cm (successes
6.4–6.9) and **loses the pinch below 3 cm (97–100%; successes ~50%)**; at the first close the object centre is
further out from the grasp site (v17b 3.5 vs 2.4 cm along the finger axis; v15 2.7 vs 1.9), more often tilted >20°
(68–89% vs 53–55%); ~1 close attempt (no retry; the hand ends open ~50 cm away, i.e. it carried on empty). Camera
error at close: v17b failures 3.3 vs 2.5 cm (valid 77 vs 91%), v15 no difference. **Cause: shallow fingertip grasp
that slips out early in the lift + no regrasp; not a mistimed close, camera only a minor factor for v17b.**
(`pushed_away_cm` is confounded by the level-4 pusher: ignore.) Rendered close-ups had no failure among the 12
rendered envs.
**Safety validation for v17b** (observe s12 + injected faults, 256 envs; `output/dev/safety_v17b5400/`), v15 / v17b:
false latch in successes 4.6 / 2.5%; falls latched 100 / 100% (lead 8 / 6 steps); table 96 / 98%; table_ws 65 / 83%;
push 93 / 90%; camera hold OK / OK; slap 48 / 44%. **v17b safety config validated in sim.**
**v18 `v18_grasp`** (task `G1-Dex3-PickPlace-Cam-V18` = v17 world + `make_env_cfg(secure_grasp=1)`): reward-only
`close_far` (−2/step while >50% closed with the object centre 3.5–10 cm from the grasp site, before carry) and
`grasp_slip` (−20 on the step a pinch is lost below 3 cm of lift, before carry). Default tasks unchanged (terms absent
when secure_grasp = 0). Resumed from v17b `model_5400`, 800 it. Adopt only if better than v17b 5400 on the full
evaluation (MuJoCo L4/L0 × 3 + failure breakdown + v17 world + Isaac paired, end-of-episode success) and not worse
elsewhere.

### Stage 4 prep: memory (GRU) policy (2026-12-12 03:40)
rsl_rl supports a recurrent actor (`RNNModel`, GRU) and teacher→student distillation (`DistillationRunner`, DAgger:
the student acts, the teacher labels every step; teacher loaded straight from a PPO checkpoint).
- `rl_cfg.ppo_runner_cfg_gru()`: GRU 256 over the same 63 actor inputs, MLP head (256, 128), init std 0.15; critic
  unchanged (MLP). `rl_cfg.runner_cfg_for_checkpoint(path)`: picks MLP / GRU from the checkpoint; the evaluators
  (`check_pusher`, `check_v17`, `check_grasp_fail`, `check_safety`) use it (identical for MLP checkpoints).
- `scripts/dev/distill_gru.py`: distils the MLP candidate in the v17 world, then writes a PPO checkpoint (GRU actor =
  student, critic = the teacher run's critic, fresh optimizer) for task `G1-Dex3-PickPlace-Cam-V17-GRU`.
  Smoke test (64 envs, 2 it) OK; evaluator loads the GRU checkpoint.
- Deployment path (04:00): `export_policy.py` picks MLP / GRU from the checkpoint; for a GRU the ONNX has inputs
  `obs [1,63]`, `h_in [1,1,256]`, outputs `actions [1,10]`, `h_out [1,1,256]` (ops: GRU, Squeeze, Unsqueeze + the MLP
  ops), and `deploy_spec.json` gets a `recurrent` block (hidden shape; h = 0 at start / each new trial). Isaac
  `run_policy.py` (`OnnxMLP`) now runs GRU/Squeeze/Unsqueeze with torch and carries one hidden row per env (MLP path
  unchanged). Check: Isaac executor vs a torch GRU + MLP rebuilt from the checkpoint, 50 steps × 8 envs, max diff
  2e-7. MuJoCo evaluators: one episode per env from a zero hidden state, so no reset handling is needed there. The
  robot loop (not written yet) must do the same: carry h_out → h_in every 20 ms, zero it at the start of each trial.
- Spec fix (04:25): exports were built from the default world, so `perception.train_camera_model` of v17/v17b/v18
  exports listed AE lag / blur / depth warp as 0. Documentation only (no runtime reads it; Isaac `--noise` uses its
  own model, identical for all exports). `export_policy.py` now reads the run's `params/env.yaml` and, for v17+ runs,
  writes the camera extras and a `training_world` block. The packaged `output/deploy/v17b5400/` spec is left as it is
  (candidate files are not modified); its camera model actually included AE lag 1–6 frames, blur ≤0.3, warp ≤6 mm.
- Plan: after the v18 decision, distil the chosen MLP (300 it), fine-tune with PPO, evaluate (adopt only if better,
  especially with Isaac noise, where perception gaps matter most).

### Stage 4b: transfer-robust GRU (2026-12-12 10:00, user: "ok do that")
GRU 6199 vs v17b in Isaac s0 (64): clean 52 vs 63, noise 36 vs 44. Where it loses: **not_reached 5 vs 1 (clean) /
10 vs 6 (noise), not_released 4 vs 0 / 6 vs 2**, slower (2.2 vs 1.9 s to success); camera error identical (2.2 cm).
So the gap is arm / hand motion, not perception: the GRU likely uses MuJoCo's exact joint response. Meanwhile it
halves MuJoCo not_lifted (4.7 vs 8.3%), so memory is also the best lever on the grasp problem found earlier
(no regrasp after a slip).
- `make_env_cfg(dyn_dr=True)` (opt-in, default unchanged), task `G1-Dex3-PickPlace-Cam-V17-GRU-DR`: arm PD gains
  ×0.6–1.4 (was 0.85–1.15), hand gains ×0.5–1.5 (was 0.7–1.3), joint friction 0–0.15 (was 0–0.05), new joint armature
  ×0.5–2 and joint damping +0–0.3 on the 17 upper-body joints. Checked: values vary per env as intended.
- Run `gru_dr`: PPO from GRU `model_6199` (copy; lr 1e-5 fixed, entropy 0, 800 it), tmux `pp_grudr`.
- Adopt only if it beats v17b 5400 in the same-session Isaac pair and is not worse in MuJoCo.

### Previous findings: integrity and reproduction (23:10)
- Frozen files unchanged (mtimes before the v17 work): v15 `model_4799` + `export/` (17:25) +
  `output/dev/safety/safety_cfg_v15.json` (19:07); v13 `model_4400` + `export/`; v12 `model_3800` + `export/`;
  `v13_init`. Unit tests 12/12 OK (safety 9, camera timing 3).
- Code changes that touch the default (v15) task: (1) a 3 mm, 1 g cylinder geom inside the cube (body mass is set
  by DR anyway; one more geom shifts seeded random streams); (2) rest / place height follow the cube's orientation
  (identical for a cube lying flat; different when tilted in the hand); (3) success radius per plate (identical at
  16 cm); (4) slip off by default; (5) new camera effects off by default (the code paths are skipped; only extra
  random draws at reset); (6) cube colour DR also paints the hidden cylinder.
- **Reproduction (23:10–23:45), same commands as the originals: ALL PREVIOUS RESULTS REPRODUCE** (after one fix).
  First pass was low on every v15 seed (moving 73.2 vs 76.3, static 72.7 vs 77.9; 6/6 seeds lower). Cause: change
  (2) — with the orientation-aware rest height a cube tilted in the hand needs more height before `carried` latches
  (lift > 3 cm), so some carries never counted. Fix: the default task uses the old definition (cube half height);
  the orientation-aware one is on only in the v17 world (`object_shapes` sets `shapes_on`). After the fix:
  | | original | reproduced |
  |---|---|---|
  | MuJoCo v15, cube pushed (3×128) | 76.3 (76.6 / 74.2 / 78.1) | **77.3** (77.3 / 76.6 / 78.1) |
  | MuJoCo v15, static (3×128) | 77.9 (81.3 / 75.0 / 77.3) | **77.6** (76.6 / 78.1 / 78.1) |
  | MuJoCo v13 `model_4400`, pushed (3×128) | 78.4 | **82.0** (77.3 / 82.8 / 85.9) |
  | Isaac v15 clean push 4, self-collision (2×64) | 85.2 (89.1 / 81.3) | **85.9** (82.8 / 89.1) |
  Falls 0–3% throughout (same as before). Isaac code was not touched by v17. All v17 numbers above used the v17
  definition (unchanged by the fix). Results: `output/dev/repro/fix1_*.json`, `output/isaac/repro_v15_*.json`.
- **Decision pending (user):** stop v17b and diagnose the cylinder drops (pusher vs rolling vs policy), or keep blocks
  only and go to stage 2 (memory). Reviewer opinion requested.

## 2h. FROZEN results: where the files are (never modify, move or delete; user 2026-12-11)
Root on denver: `~/Mohammad/pick_place` (= `/raid/home/than/Mohammad/pick_place`; locally the sshfs mount
`/home/mohammad/Denver/Mohammad/pick_place`). Runs are in `logs/rsl_rl/g1_pick_place/`. New work only reads these
(e.g. `--agent.resume True --agent.load-run <run> --agent.load-checkpoint <file>` writes a new run dir).
SHA-256 (first 16 hex) taken 2026-12-11 23:55, to check integrity later with `sha256sum`:

| What | Path (under `logs/rsl_rl/g1_pick_place/` unless absolute) | SHA-256 |
|---|---|---|
| **v15 final policy** (checkpoint) | `2026-12-11_14-03-05_v15_bodysafe/model_4799.pt` | `2117c8be6919b23a` |
| v15 deploy export (ONNX + spec, 63 inputs) | `2026-12-11_14-03-05_v15_bodysafe/export/policy.onnx`, `deploy_spec.json` | `018b9c8db4ad0849`, `59e3ff8d581e68bf` |
| v15 safety monitor config | `output/dev/safety/safety_cfg_v15.json` | `4ec8bffdd9fdd828` |
| v13 fallback (moving cube) | `2026-12-05_18-37-18_v13/model_4400.pt`; `export/` (= `export_4400`) | `16b43c7b0e943af9`; onnx `6b3eb720c5a44678`, spec `0a175801d86efb0d` |
| v12 (static cube, 60 inputs) | `2026-12-05_12-04-36_v12/model_3800.pt`; `export/` | `e8174f7c7c6c1039`; onnx `ba9751565c010a9a`, spec `5bec9a752449b65a` |
| v13_init (v12 grown to 63 inputs) | `v13_init/model_3800.pt`; `export/` | `c1d8cd03f434a889`; onnx `c46220be01afda76` |

**Frozen candidates added 2026-12-12 11:45 (user: "freeze the ones that we know they are the best and not only one, we
need some candidate").** Same rules: never modify, move or delete; new work starts from copies.

| Candidate | Why | Files (under `logs/rsl_rl/g1_pick_place/` unless absolute) | SHA-256 |
|---|---|---|---|
| **v17b `model_5400` — lead candidate** (MLP, 63 inputs) | Best in Isaac in every same-session pair (final session 2×64: clean 119/128, noise 94/128; v15 99 / 86 in step12); MuJoCo L4 76–82%, L0 77–81%, v17 world ~50%; safety config validated in sim | `2026-12-11_21-42-35_v17b_real/model_5400.pt`; `export/policy.onnx`, `export/deploy_spec.json`. Its true start is `2026-12-11_20-19-37_v17_real/model_5000.pt` (`49188710a2f5206b`, frozen too); the `model_5000.pt` inside the v17b folder is v17b's own first save (different weights) | `737718909fc3d37d`; onnx `ceba0ef5478b8a11`, spec `d17ddd8cb125ad1a` |
| v17b deploy package | Copies for the robot PC (+ safety cfg, README, sums); copies match the originals | `/…/output/deploy/v17b5400/` (policy.onnx, deploy_spec.json, model_5400.pt, safety_cfg.json, README.md, SHA256SUMS) | safety cfg `c6caeffed94100aa` (= `output/dev/safety_v17b5400/safety_cfg_v17b5400.json`, also frozen with its calib/observe/inject JSONs) |
| **GRU `model_6199` — memory candidate** (GRU-256, same 63 inputs) | Best in MuJoCo where memory matters (final pair: L4 82.0 vs 78.6, v17 world 53.1 vs 49.5, not_lifted 4.7 vs 8.3%) but worse in Isaac (clean 100 vs 119, noise 80 vs 94): candidate for memory work, not for the robot yet; no safety calibration for it | `2026-12-12_06-35-19_gru_ft_lr1e-5/model_6199.pt`; `export_6199/policy.onnx`, `deploy_spec.json` (has the `recurrent` and `training_world` blocks) | `bc6a856e35c44c3b`; onnx `3eaf5fc9f864c5eb`, spec `d961d52cf1aed206` |
| GRU distilled `model_5400` | Start of every GRU run (distilled from v17b 5400); needed to reproduce the GRU line | `2026-12-12_04-52_gru_distill_v17b/model_5400.pt` (+ `export/`, `distill_300.pt`) | `00249b237b398e18` |

Plus the earlier frozen set above: v15 `model_4799` (previous final, reference), v13 `model_4400`, v12 `model_3800`.
Known caveat: the v17b `deploy_spec.json` lists the training camera model without the v17 extras (documentation only,
section 2g "Spec fix"). Result files for the candidates: `output/dev/v18eval/`, `output/dev/gru/final/`,
`output/isaac/{v18eval,grufinal}_*.json`.

**Backup and clean-up (2026-12-12 13:25, user: "freeze the top checkpoints and scripts and have a good backup … remove
what didn't work or isn't needed … with a readme").** Step-by-step README: `docs/CANDIDATES.md` (linked from
`README.md`). Backup (read-only, 139 MB, 533 files with `SHA256SUMS`; frozen checkpoints, exports, training configs,
deploy package, safety configs, the evaluation results behind the numbers, milestone videos, `src/`, `scripts/`,
`tests/`, `docs/`, `assets/`, `NOTES.md`, `pyproject.toml`, `uv.lock`): on denver
`~/Mohammad/pick_place_backups/2026-12-12_candidates/` (README `00_README_BACKUP.md`) and as an 86 MB archive on the
local machine's own disk `/home/mohammad/backups/pick_place/2026-12-12_candidates.tar.gz` (sha256 `3018550a1f447468…`).
Not backed up (re-creatable): `.venv`, `third_party/mujoco_menagerie`, Isaac Lab, event files.
Deleted: run dirs v4, v6, v7, v7b, v8, v8b, v9, v10, v11 (superseded; no checkpoints were left in them), v18 and
GRU-DR (failed), the lr-1e-5 copy of the distilled GRU (re-creatable, CANDIDATES.md §4), distillation intermediates
`model_0/100/200/299`; their console logs; v18 / GRU-DR evaluation files (v17b's results from the same sessions kept).
After the clean-up all frozen checksums were re-checked: unchanged. Project now 98 MB logs + 33 MB outputs.

Needed for the Isaac reproduction (keep too): `2026-12-05_08-58-09_v11b/export/deploy_spec.json` (the v11b colour
ranges used by `--appearance_from`). Other v15 files in its run dir (`model_4400.pt` = copy of v13 4400 used as the start, `model_4600.pt`, `eval/`,
tfevents) stay as they are.

**Reference results and their files** (reproduced 2026-12-11 23:45, section 2g):
| Result | Value | Files |
|---|---|---|
| MuJoCo v15, cube pushed, level 4, 3×128 | 76.3 original / 77.3 reproduced | `output/dev/v14_eval/v15_L4_s*.json`, `output/dev/repro/fix1_v15_L4_s*.json` |
| MuJoCo v15, static, level 0, 3×128 | 77.9 / 77.6 | `output/dev/v14_eval/v15_L0_s*.json`, `output/dev/repro/fix1_v15_L0_s*.json` |
| MuJoCo v13 4400, pushed, 3×128 | 78.4 / 82.0 | `output/dev/v14_eval/v13_4400_L4_s*.json`, `output/dev/repro/fix1_v13_4400_L4_s*.json` |
| Isaac v15 clean push 4, self-collision, v11b colours, 2×64 | 85.2 / 85.9 | `output/isaac/isaac_v15_it4799_push4_clean_v11bcol_selfcol_s*.json`, `output/isaac/repro_v15_push4_clean_v11bcol_selfcol_s*.json` |
| Isaac v15 noise push 4, 2×64 | 65.6 | `output/isaac/isaac_v15_it4799_push4_noise_v11bcol_selfcol_s*.json` |
| Safety calibration / fault tests (v15) | section 2f | `output/dev/safety/` (cfg, calib, observe, inject JSONs, `run_tests.log`) |
| Videos | — | `output/video/v15_it4799_{mujoco,isaac}_push4.mp4`, `output/video/v13_it4400_{mujoco,isaac}_push4.mp4`, `output/video/v12_it3800_isaac_speed075.mp4` |

**How to reproduce** (from the root, `export PATH=$HOME/.local/bin:$PATH`, GPU 1):
- MuJoCo: `CUDA_VISIBLE_DEVICES=1 uv run python scripts/dev/check_pusher.py --run logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe --checkpoint model_4799.pt --level 4 --num_envs 128 --seed 1 --out <json>`
  (seeds 1–3; `--level 0` = static; ~1 min each on a free GPU). Pool seeds: one seed varies ±4 points.
- Isaac: `CUDA_VISIBLE_DEVICES=1 scripts/isaac/run.sh scripts/isaac/run_policy.py --export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export --num_envs 64 --push_level 4 --self_collision --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --seed 0 --name <name>` (seeds 0–1; add `--noise` for the noise case; ~8 min each).
- Script used tonight: `output/dev/repro/run.sh`. Unit tests: `uv run python -m unittest tests/test_safety.py tests/test_camera_timing.py`.
- Rule: shared-code changes keep the default task path identical (new behaviour behind opt-in flags, e.g.
  `realism=True`), then re-run the MuJoCo reproduction and compare with this table.

## 2i. VLA track (2026-12-12, user: "fine tune the action head of the VLA", simulation only for now)

**Latest review, Dec 15.** See [Step 25 independent review and Step 26 plan](#step25-review) below. The next proposed work is a repeatability and camera-timing audit. Keep the queue stopped pending a new decision. Earlier launch messages below are historical.

### Independent review and Steps 22–23 · Dec 15, simulation only

**Decision.** Keep v7, two denoising steps and controller A as the reference end-to-end VLA. Keep v8, its dataset and all recordings for comparison. No v9 continuation. Instead test a narrow research question. Can a robot learn which object a shape word names from demonstrations in which colour alone was sufficient, then manipulate the correct object when colour becomes ambiguous? Use the existing frozen v17b controller to test whether that distinction survives reaching, occlusion and placement.

#### What the overnight evidence supports

I verified the six stage checksum manifests, reproduced all six Markdown reports, and did a separate episode-level recount in `scripts/vla/q22/audit.py`. The output is `output/vla/q22/audit.log`. There are several important qualifications to the FULL REPORT below.

* The main v8 contrast is −1.82 percentage points, 50 wins against 57 losses, exact paired p = .562. An approximate paired episode interval is −7.11 to +3.46 points. Strict success went the other way, 141 vs 135, +1.56 points, p = .581. Kept placements with displacement of another object fell from 35 to 22. Neither metric establishes improvement. The end-position test also misses transient collisions.
* Post hoc pooling gives 96 wins vs 133 losses over 1,024 rows, p = .0172. Flipping the two instructions of a layout jointly gives .0196. Flipping whole seed groups, grouping all three paired families sharing seeds, gives .0166. Pooled strict success is 88 vs 111, p = .119. The ordinary-success deficit is credible on this particular mixture. These sensitivity checks do not replicate training, resolve differences in family difficulty or justify a claim that the recipe generally hurts. The seed test has only 12 groups.
* My first suspect is the shift in training distribution coupled to continued optimization. No individual ingredient has been isolated. The recovery windows include context before takeover but have no learner-command supervision there. The two thin heights can produce inconsistent actions, but they alone do not explain why colour and plate tasks also moved. A control that continues v7 on the original data for 3,000 steps with the same LR and original prefix mix would be more informative than immediately training another new recipe. If this line resumes, compare matched training seeds across that control, sampler-only and data-only arms. One extra replica gives a useful sanity check and a poor estimate of training variance. There is no established five-point cutoff.
* Matched noise cost was 3.12 points with an approximate interval of −2.27 to +8.52, p = .299. The camera model is a proxy. The overnight tests cannot show that real sensor noise is small. Likewise two denoising steps change both the plan and the timing. Faster inference is useful, but its fraction of the benefit is unresolved. The Step 16 null result is local to these commitments, timing draws and policies.
* Failure stage is an outcome, not a causal diagnosis. A bad target estimate can look like poor control. The colour rule plus v17b got 124/128 on object pairs and 117/128 on plate pairs in clean scenes with unambiguous colours. The one-query relay picked the requested hue in only 95/128. None of these figures is an estimate on the noisy main distribution. The 8 mm lower grasp helped the thin teacher by 5.78 points, 83/46, p = .00143. Keep that correction separate from the shape experiment.
* **New matched instruction test.** Compare row 2 of each original Step 18 pair with the same row of its Repeat run. The instruction changes while the scene, row and action seed stay fixed. Among rows with identifiable choices in both, object colour changed the first lift in 38/39, shape in 9/51, and plate colour changed the uniquely observed plate in 42/42. The unchanged first-row control changed in 0/50, 0/51 and 0/40 respectively. Across all 64 changes, both choices were correct for 38 object, 8 shape and 42 plate changes. This is stronger evidence of weak shape sensitivity than the earlier within-batch 39/49 statistic. Excluding failed reaches inflates conditional choice scores, so always include both-completed outcomes. The original clean shape scenes also changed width and height with shape.

#### Step 22 · Learn the missing distinction without new simulator annotations

The training data previously made colour nearly sufficient. That is also an opportunity. Use the colour word as weak supervision for which pixels to crop and the noun as weak supervision for what the crop is. This uses the same demonstration frames and commands a person could record. No new expert trajectories or labelled masks are required.

1. `scripts/vla/q22/extract.py` opens only the first RGB frame of each v5 video and reads its instruction. Out of 4,709 episodes, 4,013 explicitly name a block, cube or cylinder. The largest connected component in the named hue produced 3,715 usable examples, 2,342 blocks and 1,373 cylinders. The other 298 named examples lacked a qualifying component. This is a selection bias. A crop can be wrong even when it passes the filter.
2. `vision.py` independently resizes both axes to 32×32. Only silhouette and relative brightness within that silhouette enter the CNN. Hue, absolute size, aspect ratio, position, mesh identity and action targets are absent. Normalization reduces easy shortcuts. Lighting, shadows, viewpoint and rendering artifacts can still correlate with class. The parser supports the fixed six-colour vocabulary, block/cube and cylinder. It is not a general language model.
3. `train.py` trains for 24 epochs, seed 2200, class-weighted BCE, AdamW, horizontal flips, noise, contrast and smoothing. The fixed final epoch got 710/755 (94.0%) on the reserved every-fifth-episode subset after fitting 2,960 crops. Of 455 blocks, 432 were correct. Of 300 cylinders, 278 were correct. This is an in-distribution diagnostic on filtered crops. It says nothing about unobserved, ambiguous or physical scenes by itself.
4. `identity.py` scores the two largest same-colour components on the first usable 456×256 head RGB frame and picks the one most consistent with the noun. At 128×72, restrict the current hue mask to a 12 pixel radius around the selected image location, then update the centre from observed pixels. Hold on missed frames. The original RGB-D depth trimming, delayed delivery and estimator in `src/g1pp/perception.py` feed v17b. Its weights and action interface stay fixed. A missing initial detection is retried for at most eight capture opportunities. There is no success-based retry. With only one candidate the method accepts it, even if it is the wrong one. Long occlusions, camera motion and intersecting tracks can lose identity. This is a local tracking baseline.
5. The pilot uses 9700–9701, the Step 21 clean shape pairs, with frozen v7 results reused. This is development evidence. No new selection based on individual test outcomes. Each layout must succeed for both commands to pass the main metric. A single correct placement can come from always choosing the easier side.

**Transfer sensitivity.** I also perturbed the 755 held-out crops after fitting. Correct predictions fell from 710 to 616 with the brightness channel removed, 582 with five-pixel blur on the normalized 32×32 input, and 668 after reducing detail to 12×12 then resampling. Removing the silhouette channel gave 300. These are input perturbations of one fitted network. Retraining a silhouette-only model would answer a different question. The blur sensitivity is a reason to stress real capture quality in simulation. The exact diagnostic and log are `output/vla/q22/crop_diagnostic.py` and `crop_diagnostic.log`.

**No simulator privilege.** `docs/DESIGN.md` records the interface. The only learned labels are words in the demonstrations. The actor path uses head RGB-D, text, encoders, IMU, previous commands and camera-derived track state. Step 22 diagnostics compare the first available camera estimate with positions for scoring only, after building the packet. This value never enters a mask, controller, training label, fallback decision or retry. Layout, episode index, candidate count from the scene, shape IDs, object poses, contacts, phase, success and future frames are unavailable to selection and control. Episode index is used for file lookup and splitting only. Generator, scorer and controller share a process in Isaac. The sensor-side module has no scene argument. There is no real hardware command path here.

**Reading the tables.** Both kept and both strict count layout pairs. Strict adds no other object displaced over 3 cm at the end. Both first lifts checks only object identity, so plate tests require the completion metric. First estimate counts the closest object to the first usable camera estimate over all episodes. Missing estimates count as failures. VLA has no such interface. Kept, wrong first lift and falls count individual episodes. Exact tests operate on discordant pairs of layouts and the bootstrap resamples whole layouts. Within-seed dependence can still narrow intervals. Report per-seed counts too.

<!-- Q22_22 -->

| Method | Both kept | Both strict | Both first lifts correct | First estimate correct | Kept | Wrong first lift | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| learned | 40/64 | 40 | 43 | 107/128 | 99/128 (77.3%) | 19 | 1 |
| v7 | 2/64 | 2 | 7 | — | 56/128 (43.8%) | 47 | 0 |

- Learned both-kept counts out of 32 per seed 9700 → 19, 9701 → 21.
- learned vs v7 on keeping both instructions +59.4 pp (layout bootstrap 95% interval +46.9 to +71.9), 38 wins / 0 losses, exact p = 7.276e-12.

<!-- END_Q22_22 -->

**The most actionable pilot finding.** `visibility.py` splits episodes by how many components passed the image filter. With two candidates the system kept 84/92 and made three wrong first lifts. With one candidate it kept 15/36 and made 16 wrong first lifts. On all 36 single-candidate episodes, the nearest object to the initial estimate was on the positive-y side. The other side was near the view boundary. This points to a visibility or detection issue. The logs do not establish whether cropping, occlusion or the hue threshold caused it. These are observational strata, not randomized treatments.

A post hoc check accepts a singleton only when its class agrees with the noun at a score threshold of 0.5. Keep the two-candidate decisions unchanged. On the pilot this retains 110/128 attempts, all 99 placements and three wrong first lifts instead of 19. Skipped attempts count as unsuccessful. This is a replay calculation with no evidence about active recovery or actual motion after abstention. I fixed 0.5 as the holdout diagnostic before any Step 23 results. Check the same counts on noisy scenes. Do not select a threshold on those scenes. A system that quietly avoids every difficult episode is not an improvement.

#### Step 23 · Challenge the mechanism

The new test fixes the controller and changes the selection method. The **primary contrast** is learned ranking versus normalized contour circularity on both-kept success, two-sided exact paired p < .05 and improvement required. It is deliberately harder to claim a learning contribution than beating the VLA alone. Secondary comparisons diagnose object area, tracking, and the overall alternative to end-to-end control. No automatic promotion.

* 10200–10203, 128 layouts / 256 commands per arm with sensor noise. Within each layout the block width and cylinder diameter are equal, heights equal, material colours identical. The nominal width × height in mm is 54×58, 46×70, 64×46 or 58×52 according to seed. These are new dimension combinations. Shape can still affect projected area, reflections and graspability. Each arm gets the same layouts, with physical reset verification by seed and matched scene metadata. The two instructions within a layout can have different noise draws. Width is confounded with seed across size groups.
* Compare learned ranking plus local tracking, contour circularity plus the same tracking, largest component regardless of noun, learned ranking with the image window fixed, and the frozen v7 two-step reference with controller A. Only the VLA comparison changes both sensing and control. It cannot isolate the value of the scorer. The end-to-end policy uses RGB and its own delayed planner. The split system has depth and a faster control loop. Both use simulated camera noise, with different camera pipelines. The selector runtime is logged but not added to simulated latency. This is a genuine limitation for later hardware work.
* Colour-object controls 10300–10301 and plate controls 10310–10311 compare learned tracking to the original text-to-hue rule with v17b. These detect regressions on already-solvable tasks. The 28 batches and all settings are frozen in `holdout.json`. The report and marker update passed an isolated fixture test before any validation results were available. Check first-lift errors and falls even if completion improves.

<!-- Q22_23 -->

| Method | Both kept | Both strict | Both first lifts correct | First estimate correct | Kept | Wrong first lift | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| size_learned | 51/128 | 46 | 63 | 208/256 | 158/256 (61.7%) | 45 | 5 |
| size_largest | 0/128 | 0 | 1 | 129/256 | 100/256 (39.1%) | 118 | 5 |
| size_round | 29/128 | 27 | 37 | 147/256 | 112/256 (43.8%) | 101 | 5 |
| size_static | 3/128 | 3 | 59 | 208/256 | 38/256 (14.8%) | 47 | 1 |
| size_v7 | 8/128 | 8 | 20 | — | 95/256 (37.1%) | 83 | 3 |
| color_learned | 58/64 | 58 | 60 | 125/128 | 122/128 (95.3%) | 0 | 2 |
| color_hue | 58/64 | 56 | 62 | 125/128 | 122/128 (95.3%) | 0 | 2 |
| place_learned | 51/64 | 51 | 60 | 128/128 | 114/128 (89.1%) | 0 | 3 |
| place_hue | 47/64 | 47 | 57 | 128/128 | 111/128 (86.7%) | 0 | 6 |

- Learned both-kept counts out of 32 per seed 10200 → 14, 10201 → 6, 10202 → 17, 10203 → 14.
- size_learned vs size_round on keeping both instructions +17.2 pp (layout bootstrap 95% interval +8.6 to +25.8), 28 wins / 6 losses, exact p = 0.0001951.
- size_learned vs size_largest on keeping both instructions +39.8 pp (layout bootstrap 95% interval +31.2 to +48.4), 51 wins / 0 losses, exact p = 8.882e-16.
- size_learned vs size_static on keeping both instructions +37.5 pp (layout bootstrap 95% interval +28.9 to +46.1), 48 wins / 0 losses, exact p = 7.105e-15.
- size_learned vs size_v7 on keeping both instructions +33.6 pp (layout bootstrap 95% interval +24.2 to +42.2), 46 wins / 3 losses, exact p = 6.981e-11.
- color_learned vs color_hue on keeping both instructions +0.0 pp (layout bootstrap 95% interval -9.4 to +7.8), 4 wins / 4 losses, exact p = 1.
- place_learned vs place_hue on keeping both instructions +6.2 pp (layout bootstrap 95% interval -6.2 to +18.8), 11 wins / 7 losses, exact p = 0.4807.

Fixed single-candidate filter diagnostic on the noisy size-matched set. These are hypothetical omissions from recorded trials.

```text
size_learned
1 candidates 94 kept 36 wrong lift 42 initial correct 47 scoring only, nearest side Counter({'positive y': 94})
2 candidates 162 kept 122 wrong lift 3 initial correct 161 scoring only, nearest side Counter({'positive y': 82, 'negative y': 80})
post-hoc single candidate agreement filter, threshold / attempts / kept / wrong first lift
0.0 256 158 45
0.5 209 158 3
0.75 209 158 3
0.9 208 158 3
1.0 162 122 3
```

- Primary comparison against circularity passed. No change to deployment status.

<!-- END_Q22_23 -->

**Claude's independent check of Steps 22–23 (2026-12-15 08:30).**
* *Rule:* `identity.py` receives only rendered head RGB (with noise), the instruction and a frame-ok flag; no scene handle.
  The expert's colour mask hue comes from parsing the instruction (`colours_from_text`), not from the simulator target.
  Simulator object positions are read only after the sensor packet is formed, for scoring. Training labels are
  instruction words on v5 first frames. Rule intact.
* *Numbers:* recomputed from the raw Step 23 JSONs: learned 158/256 kept, both 51/128; round 29; largest 0; static 3;
  v7 8; learned vs round 28/6 (p = 0.0002), vs v7 46/3. All match the published block.
* *Reading:* (1) This is the first change since Step 15 that clearly improves anything, and the learned part matters:
  it beats a hand-made circularity cue, not only v7. (2) The realistic number is the noisy size-matched one: 40% of
  layouts complete both commands (61.7% of commands), not the clean pilot's 77%. (3) The biggest loss is visibility, not
  the classifier: in 94/256 episodes only one candidate was visible, always the positive-y object; 42 of the 45 wrong
  lifts and most failures come from these (kept 36/94 vs 122/162 with two candidates). The abstain rule cuts wrong
  lifts 45 → 3 but adds no successes; only seeing the second object (layout or looking again) adds successes. First
  check whether the generator places the other object at the edge of the head camera's view, before treating it as a
  research problem. (4) Narrow so far: two shapes, the same meshes in training and test, six colours, a fixed parser,
  rendered images only, and a blur sensitivity (710 → 582 held-out crops). One size group is weak (10201, 46×70 mm:
  6/32 layouts).
* *Recommendation:* continue this direction (it is the hierarchical option of the Steps 16–21 report) and do not
  fine-tune GR00T further for now. Order: (a) diagnose the single-candidate visibility, saving the head images; (b) add
  a pretrained open-vocabulary detector baseline on the same camera-only path early, because that is what a real robot
  would likely use, and it decides whether the 93 KB learned selector is needed; (c) closed-loop abstain and look-again
  via the waist; (d) held-out shapes, lighting, MuJoCo; (e) a few real D435 photos of the real objects as soon as
  possible to test the classifier's transfer. The CoRL framing is plausible but crowded; for our goal the practical
  value is a working language-to-target front end for v17b.

#### Step 24 · Why the selector often sees only one object (Claude, Dec 15 09:20–09:45; simulation only)

**Answer: a test-layout artefact at the edge of the head camera's view, not a classifier problem.** In the paired shape
scenes (`scripts/vla/q16/challenges.py`, used by Steps 18, 22 and 23) one candidate is placed at y = −0.35 to −0.375 m
(the robot's right) and the other at y = +0.07 to +0.095 m. The right edge of the head camera's image, at object height,
is at y ≈ −0.33 m for x = 0.31 m, −0.35 at 0.35, −0.37 at 0.40 and −0.39 at 0.44 (medians; ±3–5 cm with the start
pose). So the right-hand object sits exactly on the image edge, often also behind the robot's own right hand.

| | Step 23 (noise, matched size) | Step 22 pilot (clean) |
|---|---:|---:|
| Episodes re-rendered (same seeds, flags, decisions reproduced) | 256 (256/256 identical) | 128 (128/128 identical) |
| Objects the selector did not get as a candidate | 96, **all on the right** | 36, all on the right |
| … outside the image | 67 | 20 |
| … at the edge and behind the robot's right hand (median 24% in view) | 28 | 16 |
| … visible but rejected by the blob filter | 1 | 0 |
| Left-hand object obtained as a candidate | 256/256 | 128/128 |
| Right-hand object obtained, x 0.31–0.34 / 0.34–0.38 / 0.38–0.41 / 0.41–0.44 m | 27/62, 48/84, 43/56, 42/54 | 16/32, 22/34, 24/32, 30/30 |
| Single-candidate, **target** was the hidden one | 47 episodes: kept 0, wrong lift 42 | 18: kept 0, wrong lift 16 |
| Single-candidate, distractor was the hidden one | 47: kept 36 | 18: kept 15 |
| **Pairs where both scenes see both objects: both instructions completed** | **50/80 (62.5%)** | **40/46 (87%)** |
| Other pairs: both completed | 1/48 | 0/18 |

Reading:
1. Every wrong-object lift in a single-candidate scene happens when the *instructed* object is off-screen: the selector
   then has only the other object and takes it. The classifier itself is not the problem: with two candidates it made
   3 wrong lifts in 162 episodes (Step 23) and 3 in 92 (pilot).
2. With both objects in view the split system completes both instructions in 62.5% of noisy size-matched pairs and 87% of
   clean pairs, against Step 23's published overall 40% (51/128). Most of the gap to v7 that remains is motion and
   noise, not language.
3. v17b's training range reaches y = −0.38 m (`deploy_spec.json` `cube_y` [−0.38, 0.10]), beyond where the head camera
   reliably sees the whole object at the start pose. This also matters for the real robot: objects on the far right of
   the expert's workspace can start outside the view or behind the right hand.
4. The abstain rule (decline a lone candidate whose shape contradicts the noun) is the right signal, but the useful action
   is to *look again* (turn the waist toward the unseen side, using encoders only) rather than to give up: in every such
   case here the instructed object was present, just out of view.

**Method (for reproduction).** `scripts/vla/q24/scene_vis.py` is a copy of `q22/scene.py` with an opt-in `--dump`
(diff: the dump hook, depth on the VLA camera and `update_latest_camera_pose=True` so the stored camera pose is current;
default path unchanged). `run_vis.sh` re-renders the first 1.5 s of the exact Step 23 (10200–10203, noise, matched size)
and Step 22 (9700–9701, clean) scenes; the selector locked at frame 0 in every episode, and candidate counts and chosen
indices matched the published runs in 384/384. `analyze_vis.py` (CPU) projects each object's surface into the exact image the
selector used, tests visibility against the rendered depth, and maps colour blobs to objects. Projection self-check:
detected blob centroid vs projected centre median 2.1 px. Simulator geometry is used only in this offline analysis; the
selector and controller are unchanged. Outputs in `output/vla/q24/`: `visibility_report.md`, `visibility_rows.json`,
overlay sheets `sheet_{size,pilot}_{one_candidate,two_candidates}.png` (green/orange outline = target/other object,
yellow box = selector candidate), dumps `*_dump.npz` (~115 MB, analysis inputs).
A first run recorded a stale camera pose (Isaac Lab keeps the spawn pose unless `update_latest_camera_pose` is set);
the self-check caught it and those dumps were deleted and re-run.

**Next (not started; for the user and developer).** (a) Fix the benchmark so both candidates are fully in view (e.g. the
right slot at y ≥ −0.30 m) to measure the selector cleanly. (b) Keep an edge-of-view set on purpose for the
"look again" study: when the noun disagrees with the only candidate, or no candidate is found, turn the waist and
re-select (camera, encoders and instruction only), then compare always-act / abstain / look-again on completion, wrong
lifts and time.

#### Step 25 · Fixed layout and "look again" (Claude, Dec 15; protocol written before any test result)

**Code** (`scripts/vla/q24/`): `layout.py` (`fixed`: right candidate y −0.25…−0.225 m, plate y −0.095…−0.075 m; same random
draws, so colours, instruction order, targets and x positions equal the `edge` layout of the same seed); `look.py`
(modes none / abstain / look; trigger = a lone candidate whose shape disagrees with the noun at 0.5, or no candidate in
the initial 8-frame window; look = hold the arm, open hand, turn waist yaw to −0.35 rad at the normal rate limit, wait for the
encoder within 0.03 rad or 2 s, re-select for up to 8 frames, act only if the chosen candidate agrees with the noun, else
abstain); `scene_look.py` (copy of `scene_vis.py` with opt-in `--layout` and `--look`; defaults = Step 23).
Inputs of the new logic: selector scores (head RGB), the noun, waist encoder, own last command; turn direction and angle are
fixed calibration (Step 24: the camera misses the right end of the expert's workspace at the start pose).
**Development checks (dev seed 10490 and 10200, not used for results):** default flags reproduce Step 23 decisions
64/64 (same index, frame and candidate count; score drift median 0.0003, equal to the original-code rerun); look fired 9
times, turn ~0.85 s, the second view held both objects in 9/9, correct choice 9/9, 8 completed, nothing knocked over;
fixed layout gave two candidates in 64/64 (images checked); note the expert disturbed the other object in 18/64 fixed-layout
episodes (right object now nearer the hand and plate).
**Test** (fresh seeds 10400–10403, sensor noise, matched size, frozen v17b, learned selector unless noted, 64 envs = 32 paired
layouts per batch, 24 batches): edge_none, edge_abstain, edge_look, fixed_none, fixed_round (circularity baseline),
fixed_look. **Primary 1:** edge_look vs edge_none, both instructions kept per layout, two-sided exact paired p < 0.05 and
improvement, with wrong first lifts not higher and falls not higher. **Primary 2:** fixed_none vs fixed_round (does the learned
selector beat circularity when both objects are visible). Secondary: abstain vs none (wrong lifts vs kept), look vs
abstain, fixed_look vs fixed_none (no harm when everything is visible), turn time, strict success. No thresholds tuned on these
seeds; all episodes stay in the denominators.

**Step 25 result (10:37; 24/24 batches; report `output/vla/q25/report.md`, aggregate table verified against raw JSONs).**

| Arm (seeds 10400–10403, noise, matched size) | Both kept /128 | Both strict | Kept /256 | Strict | Wrong first lift | Abstained | Falls | Other object moved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| edge, always act | 50 | 46 | 166 | 160 | 38 | 0 | 6 | 63 |
| edge, abstain | 54 | 52 | 164 | 159 | **6** | 35 | 8 | 30 |
| edge, look again | 57 | 52 | 171 | 165 | **10** | 1 | 4 | 36 |
| fixed, learned | 65 | 39 | 182 | 135 | **3** | 0 | 2 | 92 |
| fixed, circularity | 55 | 28 | 154 | 114 | 52 | 0 | 3 | 124 |
| fixed, look again | 62 | 36 | 182 | 140 | 7 | 0 | 4 | 87 |

Pre-registered tests (both instructions kept per layout, exact paired):
* **Primary 1, look vs always act: +5.5 pp (57 vs 50), 23/16, p = 0.34. Not passed.**
* **Primary 2, learned vs circularity in full view: +7.8 pp (65 vs 55), 26/16, p = 0.16. Not passed.**
* Abstain vs act +3.1 pp (p = 0.50); look vs abstain +2.3 pp (p = 0.76); look in full view vs none −2.3 pp (p = 0.74; it never
  fired, 0/256. The difference estimates repeat variability under these conditions); fixed vs edge layout +11.7 pp (p = 0.053).

**Review update, Dec 15.** The protocol, result table and registered comparisons above are unchanged. The independent review below replaces the earlier interpretation. It corrects the wrong-lift denominator, capture timing and the size-specific range, and separates the two questions of whether a second view helps when triggered and whether the whole system improves.

<a id="step25-review"></a>

#### Step 25 independent review and Step 26 plan · 2026-12-15

**Decision for the next developer.** Keep look-again as the leading active-perception candidate in simulation. Keep always-act and abstention as frozen controls. Both registered Step 25 tests failed. No promotion, hardware use or new training follows from this review. Keep v7 with two denoising steps and controller A as the end-to-end reference. Postpone further GR00T fine-tuning until we can separate variation in the simulator, perception and control. Steps 26–30 below are proposals. No experiments were launched in this review.

**Short answer to the three review questions.** Use both a prospectively defined group of eligible requests and replicated evaluation on the full distribution. Preserve the edge layouts and test moving forward as one geometry factor. Use look-again as the candidate to beat in simulation, with abstention when the second observation is still ambiguous. The overall advantage of this policy remains uncertain.

##### What the 24 files actually show

The source is `output/vla/q25/{edge_none,edge_abstain,edge_look,fixed_none,fixed_round,fixed_look}_1040{0,1,2,3}.json`. Six conditions × four seeds × 64 episodes give 1,536 rollouts. Each condition has 128 layouts with two different instructions per layout. Within each layout family I checked matching positions, objects, plates, requested targets and instructions across methods. Layouts use the same object and instruction draws across the edge and fixed families, with deliberately different positions. See `output/vla/q25/report.md` and `output/vla/q25/queue.log`. The original protocol and result table above remain the record of the planned tests.

“Kept” means the final evaluator test passed. “Strict” additionally requires no other object's final XY displacement over 3 cm. It misses temporary disturbances. “Wrong” means a non-target was the first object lifted over the threshold. No lift is a different failure. “Both” requires the two instructions on a layout to pass. Falls and wrong lifts can overlap other metrics. All paired p-values below are two-sided exact tests on discordant outcomes. Episode-level p-values are descriptive when two instructions share a layout. The bootstrap intervals below come from the original report.

| Registered comparison | Both kept | Wins / losses for candidate | Difference, 95% layout bootstrap interval | Exact p |
|---|---:|---:|---:|---:|
| Edge look vs always-act | 57 vs 50 of 128 | 23 / 16 | +5.5 pp [−3.9, +14.8] | .337 |
| Fixed learned vs circularity | 65 vs 55 of 128 | 26 / 16 | +7.8 pp [−2.3, +18.0] | .164 |

Neither crosses the planned .05 threshold. The intervals include modest harm as well as a useful improvement. In the first comparison, wrong first lifts fell from 38 to 10 and falls from 6 to 4, satisfying the directional guardrails in this sample. That leaves the completion criterion unresolved.

**Correction to the earlier reading.** Always-act made **28** wrong first lifts on the **34** rows where look-again fired. The **29** came from indexing always-act with the **35** abstention triggers. The two rows of `report.md` use different sets. The distinction matters because a rerender can change the input to the trigger.

| Outcome on the 34 requests where look fired | Always-act | Look-again |
|---|---:|---:|
| Kept | 0 | 19 |
| Strict | 0 | 19 |
| Correct first lift | 1 | 27 |
| Wrong first lift | 28 | 1 |
| Other object displaced at end | 34 | 2 |
| Fell | 1 | 0 |
| Both instructions kept on the 34 corresponding layouts | 0 | 13 |
| Both strict on those layouts | 0 | 13 |

All 34 interventions followed a lone candidate contradicting the noun. Every second view yielded two candidates. The new decision led to one abstention. The zero-candidate branch was never exercised by these trials. Mean turning time was 0.914 s when triggered, equivalent to 0.121 s of turning per edge request averaged over all 256. That excludes waiting for frames, inference, transport and downstream changes in task duration. Median time to success among successes was 2.22 s for look vs 1.98 s for always-act. Different sets of episodes succeeded, so the median difference is a poor estimate of intervention cost.

The 19/0 result has exact p = .00000381. Each affected layout had exactly one triggered instruction. Scoring **both** commands, including the untriggered partner, gives 13/0, p = .000244. The other six successful recoveries still had a failed partner. Across the four seeds, interventions and recoveries were 9→5, 10→4, 8→4 and 7→6. This is strong exploratory evidence for the targeted behaviour. It cannot retroactively change the registered conclusion.

**Eligibility sensitivity.** I reconstructed the same threshold from the first observed candidate scores and noun in each arm, including always-act where the intervention is disabled. A singleton triggers when the requested class has score below .5. The code also allows eight initial capture opportunities before declaring no candidate. Results below always compare the same two policies, changing only which rows define the subgroup.

| Eligibility taken from | Eligible requests | Always-act kept | Look kept | Always-act wrong | Both kept, act → look |
|---|---:|---:|---:|---:|---:|
| Look run | 34 | 0 | 19 | 28 | 0 → 13 |
| Abstain run | 35 | 0 | 20 | 29 | 0 → 13 |
| Always-act run, threshold replayed | 36 | 0 | 21 | 30 | 0 → 13 |
| Look run, restricted to first capture | 32 | 0 | 18 | 26 | 0 → 12 |

Two details limit causal interpretation. First, 32 triggers occurred on capture index 0 and two on index 1. The controller can already act while waiting for an initial detection. Second, at seed 10401 env 23 and seed 10403 env 30, always-act saw one candidate while the look run saw two. In both cases the look run succeeded **without turning**. This explains the two extra successes under baseline-defined eligibility. None of these subgroup definitions constitutes a new independent trial. The clean solution is to determine eligibility once from a shared observation before allocating the intervention.

##### Why the overall test is inconclusive

| Partition defined by the look run | Always-act kept | Look kept | Wins / losses for look | Net |
|---|---:|---:|---:|---:|
| 34 triggered episodes | 0 | 19 | 19 / 0 | +19 |
| 222 other episodes | 166 | 152 | 16 / 30 | −14 |
| All 256 episodes | 166 | 171 | 35 / 30 | +5 |
| 34 layouts with one trigger, both kept | 0 | 13 | 13 / 0 | +13 |
| 94 layouts with no trigger, both kept | 50 | 44 | 10 / 16 | −6 |
| All 128 layouts, both kept | 50 | 57 | 23 / 16 | +7 |

Outcome disagreement was 46/222 (20.7%) in the untriggered rows. The direction, 16 wins vs 30 losses, deserves investigation (p = .0541). Strict outcomes there were 17/31 (p = .0595). These are exploratory checks. They do not prove an unintended policy effect. The two runs also differed in four initial candidate indices and two candidate counts. On the fixed layout, look never triggered, yet kept outcomes disagreed on 58/256 episodes, 29 wins and 29 losses. The two fixed runs each kept 182. Initial selection indices differed once. This is a useful repeatability check, although it does not identify a cause.

**GPU assignment matters.** `scripts/vla/q24/run_q25.sh` alternates a fixed six-arm order. The log shows GPU 0 always ran edge_none, edge_look and fixed_round. GPU 1 always ran edge_abstain, fixed_none and fixed_look. The first primary had both arms on GPU 0. The second compared different GPUs, as did look vs abstention. GPU assignment alone cannot explain the first primary. Possible contributors include rendering, near-threshold components, different frame histories, scheduling, simulation dynamics and numerical sensitivity after contact. The current files lack the synchronized traces needed to divide responsibility. Avoid attributing the entire loss to physics.

**Abstention is a useful control.** It kept 164/256 vs 166 always-act, with 159 vs 160 strict, 6 vs 38 wrong first lifts, 30 vs 63 displacements and 8 vs 6 falls. None of the 35 abstained rows fell or displaced the other object, but the complete policy has no safety guarantee. Look beat abstention by seven kept episodes and made four more wrong first lifts. Both policies got 52/128 both-strict layouts. A developer should report coverage, completed requests, wrong lifts per request and time spent, counting abstentions as unsuccessful requests.

##### Layout and grasp findings

**The classifier helps with target identity.** On fixed layouts the learned method made 3 wrong first lifts vs 52 for circularity and kept 182 vs 154 (51/23, p = .00152). Strict counts were 135 vs 114 (46/25, p = .0170). Both-strict results were 39 vs 28 (20/9, p = .0614). These secondary measures explain why I would retain the learned model while repeating the primary comparison with balanced GPU assignment.

**Keep the difficult scenes.** Step 24 attributed 67/96 missing candidates to the image boundary and another 28/96 to boundary plus arm occlusion. This is a real weakness of this camera/workspace combination in simulation. The fixed layout moved both the right object and the plate. It made both objects visible, improved kept counts from 166 to 182 and increased other-object displacement from 63 to 92. Strict completion fell from 160 to 135 (39/64, p = .0176).

| Requested side | Edge, other moved | Fixed, other moved | Edge → fixed strict |
|---|---:|---:|---:|
| Left, so the right object is the distractor | 18/128 | 70/128 | 88 → 50 |
| Right, so the left object is the distractor | 45/128 | 22/128 | 72 → 85 |
| Left with right object x ≥ 0.40 m | 7/39 | 23/39 | 24 → 13 |
| Right with right object x ≥ 0.40 m | 9/39 | 5/39 | 27 → 27 |

The last two rows are subsets of the first two. The problem concentrates on the right object when the robot is asked to leave it alone. Even at larger x the inward layout has many such disturbances. Test x = 0.40–0.44 m while varying lateral position and plate clearance independently. The final displacement metric cannot establish when contact happened, whether it came from the starting hand, or whether the approach or withdrawal path caused it. Record the first displacement time and maximum displacement offline before attributing the mechanism.

**There are at least two failure stages on the narrow cylinder.** For seed 10401 in fixed_none both objects had 46 mm nominal width and 70 mm height. The 46 mm is the cylinder diameter. The two commands share each of 32 physical layouts.

| Target | Correct first lift | Wrong first lift | Carried according to evaluator | Placed at least once | Kept |
|---|---:|---:|---:|---:|---:|
| Cylinder | 19 | 1 | 18 | 14 | 7 |
| Block | 28 | 0 | 28 | 26 | 21 |

Seven of the 14 cylinder placements were subsequently lost. Five of those seven had a drop flag and six had other-object displacement. These events can overlap. A correct first lift counts an object raised over 3 cm, while “carried” also requires proximity to the grasp point. Inspect grasp acquisition and retention through release and withdrawal separately. This pattern is consistent with a motion bottleneck. Each size was tied to a different seed, so the size effect still needs a crossed experiment. The six Step 25 arms give **2–5** both-kept layouts out of 32 on 10401, including circularity at 2. The learned arms give 3–5.

##### Sim-to-real audit and two timing problems

The Step 25 selector reads head RGB, the requested noun and its own scores. The turning controller uses the waist encoder and prior command. The frozen v17b controller uses its existing RGB-D estimates, encoders, IMU and command history. The fixed −0.35 rad yaw target encodes a known asymmetry in the nominal camera coverage. This is a fixed design choice that can be calibrated on a robot. It supplies no per-episode target direction. It also makes generalization to opposite-side occlusion an important test.

I found no direct use of target IDs or true object locations in the action path. Keep the distinction between **what is sensed** and **when the controller may act on it**. Two timing problems remain in `scripts/vla/q24/scene_look.py`.

1. At the capture step, `identity.initialize` and `LK.after_select` can change the phase before the command override in that same iteration. The ordinary RGB-D tracker models delayed delivery, but that delay does not govern the high-resolution trigger itself. There is also no hold in the initial INIT phase of `Look.override`. This matters when the first frame is missing.
2. On reselection, the phase can become ACT immediately, while `stream.update` still holds an older or invalid estimate. The tracked estimate corresponding to the second view may arrive later. The original turn waits for 0.03 rad encoder tolerance or a two-second timeout. A timeout should be logged separately from reaching the requested angle.

For the next implementation, associate each camera frame with a sensor timestamp, sequence number, arrival time and encoder samples. Process only delivered frames. Tag each result with the source frame, selected track and completion time. Hold the arm under the normal command limits until the relevant decision and a fresh, valid estimate for that track are available. After a turn, require a frame captured after settling and use the waist pose at exposure. Ignore stale replies. On a timeout or inconsistent evidence, abstain and log why. Check rate limits on entry, hand opening, turning, handover and exit. Give every method the same initial waiting convention, wall-clock horizon and sensor delay distribution. Use measured batch-one timing or explicitly labelled simulation sweeps until the deployment computer is available.

**Hard rule for all proposed steps.** The actor, selector, view planner, confidence gate and any learned auxiliary model may use only signals a physical robot can obtain. No simulator masks, hidden-object counts, poses, class IDs, true camera transforms, contact flags, phase labels, success signals, future observations or future delay draws. Keep task generation and ground-truth scoring in a separate evaluator. Even a “debug” visibility label must never choose a view, a retry, an action or a training crop. Use head RGB-D, text, calibrated intrinsics and extrinsics, encoder FK, IMU, local timestamps and the robot's own command and sensor history. Preserve the existing frozen exports and evaluation scripts. Update `docs/DESIGN.md` before using a changed actor interface.

##### Step 26 proposal · Reproducibility and timing before another policy change

**Objective.** Measure how often two nominally identical rollouts disagree, find the earliest observable divergence, and establish a causal camera-to-command timeline. Freeze Step 25 as a reference. This is a proposed audit, with no new jobs, reserved seeds or approved policy changes.

1. **Freeze the inputs and identify each run.** In a separate Step 26 directory record source and checkpoint hashes, exact command, runtime versions, GPU UUID, batch size, seed, row permutation, layout ID, instruction ID, repeat and timing configuration. Keep 10400–10403 as diagnostic scenes. Reserve a disjoint, previously unused seed list for later confirmation after checking the project run log. Do not select confirmatory scenes by success.
2. **Run an identical-policy control first.** A concrete starting budget is four diagnostic seeds × two layout families × two GPUs × three independent launches of the identical learned always-act policy = 48 batches of 64. Use both devices for every configuration, interleave the order, then rotate the mapping from scene ID to batch row in a separate stress check. Compare reruns on one GPU before comparing GPUs. Pair by immutable scene and instruction IDs after a permutation. Three repeats are a variance pilot. Decide the confirmation budget from measured within-layout and between-layout variation.
3. **Trace the first difference.** Log hashes or compact records of raw sensor frames and corrupted frames, exposure and delivery times, encoder and IMU streams, candidate count, boxes, probabilities, track centre, trigger, phase transitions, selected timestamp, valid/age flags, policy outputs and post-limiter commands. Preserve a small sample of full sensor traces around disagreements. Use independent random streams per scene, sensor and action sampler so a retry in one row cannot change another row's draws. Do not give the method the random seed or simulator state. Check that tracing itself does not change RNG use.
4. **Separate replay from closed-loop variation.** First replay identical recorded sensor packets and commands on both GPUs, requiring matching discrete decisions and command differences within a declared numerical tolerance. Report the first divergent frame and maximum error. Then repeat closed-loop trials with matched exogenous draws. Differences before the first command point to rendering, sensors or preprocessing. Differences on identical recorded input point to inference or controller implementation. Differences only after matching commands motivate a dynamics or contact audit. Replay alone cannot evaluate an alternative physical trajectory.
5. **Test timing and unavailable evidence explicitly.** Include a dropped first frame, missing second view, delayed and out-of-order replies, encoder timeout, stale track and a contradictory single candidate. A command based on a frame before delivery or release of the arm on a stale target fails the timing audit. Compare the historical implementation and the timestamped version on diagnostic scenes. Do not silently pool them.
6. **Create a common eligibility record.** Bring the controller to a shared initial hold. Save the actual robot-observable packet sequence through the first decision once, before choosing a branch. Apply the frozen .5 rule to that sequence, including the no-candidate window. Fix membership for all comparisons and retain every failed detection and timeout. Use the same initial observations across treatments wherever possible. If rerendering differs, report agreement and keep the original eligibility assignment for analysis. Never force a controller to act on a privileged reference label.
7. **Deliver and decide.** Produce a per-run manifest, a table of eligibility changes, agreement by processing stage and GPU, paired outcome changes, latency percentiles, protocol violations and a reproducible report. Resolve unexplained fixed-input decision changes and timing violations before promoting anything. If physical rollout variance remains high, retain repeats and report it. No requirement for bit-identical simulated physics.

**Power and endpoints.** The next study should answer two questions. Define eligible strict success per request as the mechanism endpoint. Define both-instructions strict success per layout on the natural test distribution as the system endpoint. Retain the Step 25 both-kept count as a bridge to prior work. Decide in advance whether both claims must pass or use a multiplicity adjustment for separate claims. Specify the minimum useful effect, allowable increases in wrong lifts and falls, and time budget before seeing new outcomes. Report coverage and cost over all requests. A skipped request is unsuccessful. A triggered-enriched sample can estimate recovery but cannot directly estimate task performance at natural prevalence.

For scale, with independent matched layouts the rough normal approximation for a two-sided .05 test at 80% power is `N ≈ 7.85 × discordant_fraction / effect²`, with effect expressed as a fraction. Inserting Step 25's **both-kept** observations gives about 800 layouts for look vs act (39/128 discordant, effect 7/128) and 422 for learned vs circularity (42/128 discordant, effect 10/128). These are indicative only. They are neither minimum sample sizes nor estimates for the new strict endpoint. Recalculate using the variance pilot, a scientifically meaningful target effect and the intended error control. Simulate power under clustered repeats. At the observed 34/256 trigger rate, 100 eligible requests would take roughly 753 natural requests on average. Repeated trials of one layout do not create more independent layouts. Keep both instructions and repeats together in a layout bootstrap or paired randomization analysis, account for seed blocks and report per-size and per-seed results.

##### Steps 27–30 · Research roadmap

**Step 27 · Benchmark visibility separately from grasp difficulty.** Keep the original edge and inward conditions as historical controls. Add a visible, uncluttered condition, partial occlusions on either side, and visible but crowded trials. Cross x position, lateral position, plate clearance, initial hand pose, dimensions, material and noise across independent seeds. Include the forward range above and a matched nearer control. Verify visibility from the actual delivered images. Record the first and largest distractor displacement offline, failure stage, and whether the problem began before reaching, during transport or after release. Include single-object scenes, more than two candidates, absent targets and unresolved noun ambiguity. Keep these strata in the test set. No controller receives the stratum name.

**Step 28 · Learn when and where to take another look.** My preferred CoRL question is whether a robot can decide when a new observation is worth the delay and movement risk, then preserve target identity through the reach using robot-observable information alone. The fixed turn works in a benchmark with a predictable right-hand blind spot. Generalization requires reversing that asymmetry and varying the occluder. Compare the following under equal sensing, time and actuation limits.

| Intervention | What it tests |
|---|---|
| Always act and abstain | Benefit of intervention versus avoiding a risky attempt |
| Wait for another frame with no turn | Extra time, a second detection and transient noise |
| Fixed −0.35 rad turn with fresh selection | Existing calibrated method |
| Same turn with initial identity retained and no new shape ranking | Separates the changed starting posture from new semantic evidence, using only live tracking for control |
| Random feasible turn | Value of choosing a direction |
| Adaptive view selection | Whether calibrated disagreement, border proximity, track history and encoder-based reprojection can choose a useful observation |

Use physically attainable waist motion. Preserve the full camera timeline, frame age and command rate limits. No free virtual camera, privileged view scoring or oracle target. Start with a simple rule using sensor evidence before learning a view planner. Include a text-blind control and instructions that change only one word. A strong result would improve strict completion at a comparable wrong-lift rate and time budget on unseen layouts, including the opposite side. If waiting or a fixed turn matches the adaptive method, report that plainly. A paper claim about learning the viewpoint would then be unsupported. See the related-work discussion below for existing grounding, counterfactual and active-view methods.

**Step 29 · Separate expert grasp and retention.** Use a copy of the expert. First run unambiguous single-target and matched distractor trials, pairing blocks and cylinders at the same width and height over many seeds. Compare the original grasp with the Step 19 camera-derived 8 mm lower target, checking regressions on other sizes and blocks. Keep acquisition, carried-to-plate, release, loss after first success and withdrawal separate. Review synchronized camera and encoder traces of the seven lost 10401 cylinder placements. Only then change grasp or release behaviour. Any adaptive height correction must come from observed geometry. Never switch it using generator size or object ID.

**Step 30 · Transfer tests.** Freeze the selector, controller, view policy, thresholds and scoring before testing a second simulator such as MuJoCo, changed rendering, unseen geometries, blur, latency jitter and calibration errors. Use the same calibrated observation interface and no scene labels. Distinguish zero-shot results from later tuning. Prioritize a second task and a matched sensing/control baseline before broad claims. Physical testing remains separate and supervised when hardware is available. Isaac results alone establish no real-world performance or safety guarantee.

##### Reproduce the independent counts without launching Isaac

From Denver in `~/Mohammad/pick_place`, run the following read-only check. The six totals lines follow the arm order in the code. Comparison rows print the metric, unit, sample size, reference count, candidate count, candidate-only events, reference-only events and exact p. For adverse events fewer is better. The first three groups are all rows, look-eligible rows and their complement. Pair counts for a subgroup include both instructions of each represented layout. Completely unaffected layouts are computed separately. The forward-subset lines print count, moved, kept, strict and wrong. Target 1 is left and target 0 is right in these unmirrored scenes.

<details>
<summary>Copyable Python recount of all 24 JSON files</summary>

```bash
.venv/bin/python -B - <<'PY'
from pathlib import Path
import json
from math import comb
from collections import Counter

def load(arm):
    rows = []
    for seed in range(10400, 10404):
        data = json.loads(Path(f'output/vla/q25/{arm}_{seed}.json').read_text())
        s = data['summary']
        assert s['seed'] == seed and s['noise'] and s['pair'] and s['matched_size']
        assert len(data['episodes']) == len(s['look']) == 64
        for i, (e, log) in enumerate(zip(data['episodes'], s['look'])):
            assert e['env'] == i
            first = log['first']
            scores = first['scores'] if first else []
            cyl = 'cylinder' in e['instruction'].split()
            eligible = not scores or (len(scores) == 1 and (scores[0] if cyl else 1-scores[0]) < .5)
            if s['look_mode'] != 'none':
                assert eligible == bool(log['trigger'])
            rows.append(dict(e, seed=seed, eligible=eligible, first=first, second=log['second'],
                             turn=log['turn_steps'], final=log['final'],
                             wrong=e['first_lifted'] not in (-1, e['target']),
                             hit=e['first_lifted']==e['target'],
                             strict=e['success'] and not e['other_moved']))
    return rows

def compare(a,b,ids,metric='success',pairs=False):
    units = sorted({i//2 if pairs else i for i in ids})
    def score(data,i):
        return all(data[j][metric] for j in (2*i,2*i+1)) if pairs else data[i][metric]
    x = [score(a,i) for i in units]
    y = [score(b,i) for i in units]
    w = sum(v and not u for u,v in zip(x,y))
    l = sum(u and not v for u,v in zip(x,y))
    n = w+l
    p = min(1,2*sum(comb(n,k) for k in range(min(w,l)+1))/2**n)
    print(metric, 'layouts' if pairs else 'rows', len(units), sum(x), sum(y), w, l, f'{p:.6g}')

act, stop, look, fixed, circle, full = map(load,
    ('edge_none','edge_abstain','edge_look','fixed_none','fixed_round','fixed_look'))
allrows = set(range(256))
eligible = lambda data: {i for i in allrows if data[i]['eligible']}
ids = eligible(look)
for data in (act,stop,look,fixed,circle,full):
    for i,(x,y) in enumerate(zip(act,data)):
        assert all(x[k]==y[k] for k in ('seed','env','instruction','target','target_plate','objects','plates'))
        ref = act if data is act or data is stop or data is look else fixed
        assert y['pos'] == ref[i]['pos'] == data[i^1]['pos']
        assert y['target'] != data[i^1]['target']
    print('kept strict wrong moved falls eligible',*[sum(e[k] for e in data)
          for k in ('success','strict','wrong','other_moved','fell','eligible')])
print('trigger mismatch',[(act[i]['seed'],act[i]['env']) for i in sorted(ids ^ eligible(act))])
print('trigger frames',Counter(look[i]['first']['frame'] for i in ids))
print('second counts',Counter(len(look[i]['second']['scores']) for i in ids))
print('mean turn seconds',.02*sum(look[i]['turn'] for i in ids)/len(ids))
for group in (allrows, ids, allrows-ids, eligible(act), eligible(stop)):
    for key in ('success','strict','wrong','other_moved','fell','hit'):
        compare(act,look,group,key)
    if group != allrows-ids:
        compare(act,look,group,pairs=True)
        compare(act,look,group,'strict',True)
# Complement of affected layouts must exclude BOTH rows of each affected layout.
unaffected = allrows - ids - {i^1 for i in ids}
for key in ('success','strict'):
    compare(act,look,unaffected,key,True)
    compare(circle,fixed,allrows,key,True)
    compare(circle,fixed,allrows,key)
    compare(fixed,full,allrows,key)
for data in (act,fixed):
    for forward in (False,True):
        for target in (1,0):
            sub = [e for e in data if e['target']==target and (not forward or e['pos']['o0'][0]>=.40)]
            print('forward subset', forward, 'target',target,len(sub),
                  *[sum(e[k] for e in sub) for k in ('other_moved','success','strict','wrong')])
for seed in range(10400,10404):
    for noun in ('block','cylinder'):
        sub = [e for e in fixed if e['seed']==seed and noun in e['instruction']]
        print(seed,noun,len(sub),*[sum(e[k] for e in sub)
              for k in ('hit','wrong','lifted','placed_ever','success')])
PY
```

</details>

<a id="step26"></a>

#### Step 26 · Reproducibility audit of the frozen always-act system (Claude, Dec 15 10:56–13:10; simulation only)

**Scope.** This is the measurement part of the reviewer-approved Step 26 ("measure the existing implementation first"). The timing corrections, the row-permutation stress check and per-scene RNG streams have **not** been done yet. No policy, selector or threshold changed, and no simulator information entered any decision.

**Setup.** Frozen Step 25 always-act configuration: learned selector, look none, noise, matched_size, pair/shape, hand_rate_limit, `output/deploy/v17b5400`.
- Runs: seeds 10400–10403 × layouts edge/fixed × 3 repeats on **each** GPU, so 48 batches and 3,072 episodes.
- Both GPUs ran the same job list in the same order, so GPU and configuration are not confounded.
- Per-step traces from the opt-in `scene_look.py --trace`. They record observations, policy outputs, post-limiter commands, encoders, gripper command, selector/look state and the CUDA RNG state. Per capture frame: sha1 of clean and corrupted head RGB/depth, the camera cube/plate estimates and validity, and mask pixel counts. Per selector frame: hashes of the high-resolution images. Also the raw frame-0 images. Simulator object/root positions, carried flag and grasp distance are stored for offline diagnosis only.
- Provenance (`output/vla/q26/provenance.json`): sha256 of every source file, the selector weights (`output/vla/q22/shape.pt`), policy.onnx and deploy_spec; GPU UUIDs (2× A40, driver 580.95.05); torch 2.7.0+cu128; Isaac Sim 5.1.0, Isaac Lab 2.3.2; the exact command.
- `scene_look.py` gained a second opt-in flag (`--render_det`, off in every queue run) at 11:36. Jobs that began after that ran a file with a different hash and identical default behaviour; provenance records both hashes.
- Scripts: `scripts/vla/q24/run_q26.sh`, `analyze_q26.py`, `policy_replay_q26.py`.
- Outputs: `output/vla/q26/` (report.md, rows.json, policy_replay.md, frame0_gpu_diff.png, render/), 866 MB, mostly traces.

**1. Outcomes.** Placed-and-kept per run out of 512: GPU0 357/350/355, GPU1 361/352/349. GPU totals were 1062 vs 1062 of 1536. Paired by run, env by env: 144 vs 144, p = 1. **There is no GPU effect**, so the Step 25 GPU/arm confound cannot explain its results.
- Two runs of the identical system disagree on placed-and-kept in **19.8%** of episodes on the same GPU (48 run pairs, range 9.4–29.7%) and **19.4%** across GPUs (72 pairs, 7.8–31.2%). The outcome category differs in 27%.
- Of the 512 scenes, 225 were always kept, 66 never kept and **221 (43%) mixed** across the six runs.
- Per-cell spread of the 64-episode count: SD 1.3–4.2 (seed 10401: 24–35 on edge).
- The trace does not change behaviour: untraced Step 25 runs of these two configs kept 348, against 349–361 per traced run here.
- Detectable effect for one paired comparison at this noise (exact test, α 0.05, power 0.8): about 10 pp with 256 episodes, 7 pp with 512 and 5 pp with 1024.
- Calibration: among 30 identical-policy pairs of 256-episode runs (Step 25's format), none reached p < 0.054; the smallest was p = 0.119. Step 25's untriggered look-vs-none imbalance (16 vs 30, p = .054) is therefore **not obviously replicate noise**. It stays open; the untriggered look path must be checked for code differences in the timing work.

**2. Sensor reproducibility.** **The Isaac RTX head RGB is not bit-repeatable, even on the same GPU from a bit-identical state.**
- Frame 0 head RGB was identical in 0 of 7,680 episode pairs. All 62,626 later frames rendered from a bit-identical recorded state (17 actuated joints, root and objects) also differed.
- Size: most pixels differ by ±1 grey level (about 43% of pixels), with up to 84/255 on high-contrast edges such as floor tiles and the table border. See `output/vla/q26/frame0_gpu_diff.png`.
- Frame-0 depth was identical in 7,680/7,680. Later depth frames differ in ~40% of "state-identical" frames, but that state check does not cover the legs, left arm or orientation, so depth is not proven nondeterministic.
- Consequences at frame 0: colour-mask pixel counts are equal in 75% of envs, and cube estimates are bit-equal in 78% of envs seen in both runs. They usually differ by under 3 mm. In 0.8% (65/7,680) the estimate differs by more than 5 mm or its validity flips, up to 414 mm when a different blob wins.
- Selector: 0 of 15,360 high-resolution images were identical; decisions differed in 29/7,680 (0.38%).

**3. Policy reproducibility.** **The expert is deterministic for identical input.**
- The CUDA RNG state (sensor/IMU noise draws) was identical at every step of every run.
- In the loop, 53,312 env-steps had bit-identical observations across runs; 0 had a different action.
- Offline replay of all 48 traces (1,843,200 rows per device and pass):
  - With batch 64 on either GPU, both passes, actions are bit-identical whichever GPU recorded the run.
  - On CPU, or as one large GPU batch, no row is bit-identical; the maximum difference is 1e-5.
  - A batch-1 CPU robot computer will therefore differ only at the 1e-5 level, negligible in size but, like the renderer, enough to start a chaotic divergence.

**4. Closed loop.** Every episode pair follows the same causal chain (median first time over 7,680 pairs):
1. Head RGB differs at 0.00 s.
2. The camera **objects** block of the observation is the first block to differ in 7,680/7,680, at 0.08 s. Joint/IMU blocks never differ first, except one tie.
3. Policy output: 0.08 s exact, >0.01 at 0.30 s.
4. Post-limiter command: 0.26 s exact, >1 mrad at 0.42 s.
5. Encoders/root: 0.26–0.28 s exact, >1 mrad at 0.42 s.
6. True object >5 mm at 0.94 s; camera/tracker cube estimate >5 mm at 0.96–1.02 s; gripper command >0.05 at 1.2 s; carried state differs at 1.2 s in 64% of pairs.

**Physics check.** State changed before a command difference in 19/7,680 pairs (0.25%). See the later [Step 27 follow-up](#step27) on three environments with early contact. Cross-environment coupling remains untested.

Divergence time does not predict the outcome. Pairs with different outcomes (1,500) and pairs with the same outcome (6,180) both diverge significantly at a median 0.28 s. Outcome differences come from later amplification, mostly around grasp contact.

**5. Renderer diagnostic** (2-s runs, seed 10400 edge, 64 envs; `output/vla/q26/render/`; not used in any evaluation).
- Default render: 0/64 envs stay bit-identical for 2 s, on one GPU or across GPUs; observations differ from step ~3.
- `--render_det` (anti-aliasing Off, DL denoiser off): **36/64** envs (same GPU) and **53/64** (across GPUs) stay bit-identical for the whole 2 s. Pixel differences fall to max 11–26 in 2.5–10% of pixels.
- At least one more stochastic render source remains, probably another RTX denoiser. This mode also changes image appearance (aliasing) and would need its own validation before any use.

**Answers to the reviewer's three audits.**
- (1) Sensor: no. Camera observations differ in every run, from the first frame, on the same GPU too. Depth starts identical. Detections usually agree (selector 99.6%), but the cube estimate differs slightly in most episodes.
- (2) Policy: yes. Identical observations give bit-identical commands on GPU with the deployed batch shape; other batching or CPU differs by ≤1e-5.
- (3) Closed loop. Rendered RGB differed first and camera estimates diverged early. About one episode in five changed outcome across repeats. The traces do not establish that rendering explains every subsequent difference.

**Implications.**
- Bit-identical simulated rollouts are impossible with the default renderer. Any A/B test with one run per arm has a 19.5% discordance floor. Effects below ~10 pp on 256 episodes cannot be detected, which covers Step 25's 57 vs 50 both-kept.
- Use repeats in every future comparison (≥3 per arm, analysed together), or a validated deterministic-render evaluation mode as common random numbers.
- The realistic sensor-noise model is a separate seeded source and stays either way.
- The real robot gets its own frame-to-frame noise, so the RGB variation is not a sim-to-real problem. It is only an experimental-design problem.

**Not done yet (Step 26, second half; needs go-ahead).**
- Timing corrections (reviewer items 5–6): frame timestamps and delivery, hold until a fresh valid estimate, settle before the second view, logged timeouts.
- Per-scene RNG streams and the row-permutation stress check.
- Explaining the untriggered 16-vs-30 imbalance.
- Examining the 19 physics-first divergences.

<a id="step26b"></a>

#### Step 26b · Timing corrections and matched comparison (Claude, Dec 15; protocol written before any result)

**Approved by the user** ("continue with the timing corrections"). The reviewer's items 5–6 are covered here; results go to the reviewer together with Step 26.

**Implementation.** New file `scripts/vla/q24/look_t.py`, enabled by the opt-in `scene_look.py --timing fixed`. The default `legacy` path and `look.py` are unchanged. Same trigger, 0.5 threshold, turn target and modes as Step 25. Only when evidence may be acted on changes:
1. **Delivery.** A high-resolution frame captured at step s is decided at s + L_i + 1. L_i is the env's RGB-D delivery latency (1–4 steps, the same draw as the expert's camera stream); the extra step (20 ms) covers selector computation.
2. **Shared initial hold.** Every mode, including always-act, holds the arm (own previous command, hand open) until the first decision.
3. **Fresh estimate before release.** After any (re)selection effective at step t, the arm is held until the robot's tracker accepts a cube detection whose camera capture stamp is ≥ t. Timeout 1 s: after the first view the arm is released anyway, logged as `released_stale`; after a second view the controller abstains, logged.
4. **Settle before the second view.** The waist-yaw encoder must be within 0.03 rad of the target and its velocity below 0.05 rad/s. Only frames captured after that are offered. A turn timeout (2 s) abstains and is logged as `turn_timeout`, separately from reaching the angle.
5. **Event log per env.** Lock, release, abstain and trigger, each with its step and reason. Decisions record capture step and delivery step.

Inputs: selector scores on delivered head RGB, the noun, waist encoder position and velocity, the robot's own commands, and the tracker's validity and capture stamps. No simulator state.

**Timing audit (both implementations, robot-side bookkeeping only):**
- expert-driven steps before the first decision;
- expert-driven steps while locked with no tracker detection captured since the lock;
- releases that happen without a valid estimate captured since the lock.

**Scenario tests** (`scripts/vla/q24/test_look_t.py`, CPU, scripted fake selector), all 9 pass:
- delivery delay and release only on a fresh estimate;
- dropped first frame;
- contradictory lone candidate → turn → settle → selection only on post-settle frames;
- missing second view → abstain;
- turn timeout → abstain, logged;
- stale track after the first view (logged release) and after the second view (abstain);
- an estimate captured before the lock is not accepted;
- no candidate in the window (none releases after the last window frame is delivered; look triggers; abstain abstains);
- override holds in INIT and releases in ACT.

**Dev smoke** (seed 10490, 6 s, not part of the test):
- Legacy look: 63/64 expert releases came before any estimate of the selected track.
- Fixed look: 60/63 releases on a fresh estimate; 3 logged timeouts; decisions delivered 2–5 steps after capture; initial hold median 7 steps (0.14 s).

**Matched comparison (pre-registered).**
- Edge layout, seeds 10400–10403. Frozen Step 25/26 configuration: learned selector, noise, matched_size, pair/shape, hand_rate_limit, v17b5400.
- Four arms: none-legacy, none-fixed, look-legacy and look-fixed. 3 repeats each, GPU-balanced: repeats alternate GPUs, opposite order on alternate seeds. 48 runs, 3,072 episodes, all traced.
- Outputs: `output/vla/q26b/`.
- Step 26 showed identical runs disagree on ~20% of episodes and there is no GPU effect, so all comparisons use the 3 repeats per arm. Episodes are averaged per scene; the unit is the layout (pair of instructions), with 128 layouts and a layout bootstrap (10,000 resamples) for confidence intervals.

**Endpoints.**
- **Protocol check (must pass):** fixed has 0 expert-driven steps before the first decision. Every release without a fresh estimate is a logged timeout, and no turn ends unsettled except as a logged timeout.
- **Adoption rule for each mode separately (none, look):** fixed becomes the reference implementation only if the protocol check passes and the 95% layout-bootstrap CI of the placed-and-kept difference (fixed − legacy, per request, averaged over repeats) has a lower bound above −5 pp.
- **Also reported, no claim:** both-kept per layout, wrong first lifts, falls, other object moved, time to success, and look vs none within each implementation.
- **Open Step 25 question:** with repeats, does look-legacy differ from none-legacy on requests that never triggered in any look run?
- If the adoption rule fails, report and stop.

**Results (Dec 15, queue 13:17–15:03; 48/48 runs, 0 failures; `output/vla/q26b/report.md`, analysis `scripts/vla/q24/analyze_q26b.py`).**

Timing audit (per arm, 12 runs × 64 envs):

| arm | expert-driven steps before 1st decision (mean/env) | releases without a fresh estimate | first expert step (median) |
|---|---|---|---|
| none-legacy | 0.06 (21 envs) | 747/768 | 0 |
| none-fixed | 0 | 18/768, all logged timeouts | 7 |
| look-legacy | 0.06 (21 envs) | 749/770 | 0 |
| look-fixed | 0 | 18/762, all logged timeouts | 7 |

- The protocol check passes for both fixed arms. All 107 second-view turns ended "reached"; no turn timed out. Decisions were delivered 2–5 steps after capture.
- The legacy system released the expert before any estimate of the selected track in 97% of episodes. The fixed version removes that almost entirely.

Outcomes (per request, mean of 3 repeats; 256 requests, 128 layouts; 95% layout-bootstrap CI):

| arm | kept per run | kept | both kept | wrong first lift | other moved | time to success (median) |
|---|---|---|---|---|---|---|
| none-legacy | 158/174/169 | 65.2% | 41.9% | 15.4% | 22.9% | 2.08 s |
| none-fixed | 162/161/159 | 62.8% | 37.0% | 14.5% | 25.1% | 2.24 s |
| look-legacy | 187/185/184 | 72.4% | 52.6% | 3.6% | 13.0% | 2.24 s |
| look-fixed | 190/176/184 | 71.6% | 52.6% | 2.0% | 10.9% | 2.38 s |

| comparison | kept | both kept | wrong first lift | adoption rule |
|---|---|---|---|---|
| none-fixed − none-legacy | −2.5 [−6.6, +1.7] | −4.9 [−11.2, +1.0] | −0.9 [−2.7, +0.8] | **not adopted** (lower bound −6.6 < −5) |
| look-fixed − look-legacy | −0.8 [−4.9, +3.4] | 0.0 [−7.0, +6.8] | −1.7 [−3.3, −0.4] | **adopted** (lower bound −4.9, just above −5) |
| look-legacy − none-legacy | +7.2 [+3.1, +11.2] | +10.7 [+4.2, +17.2] | −11.7 [−15.5, −8.1] | (no claim) |
| look-fixed − none-fixed | +8.9 [+5.1, +12.6] | +15.6 [+9.4, +22.1] | −12.5 [−16.1, −9.1] | (no claim) |

- Falls are 1.3–1.7% in all arms.
- Look mode triggered in 106 (legacy) and 107 (fixed) of 768 request-runs. Triggered requests kept 60 and 67 of those. Final abstains were 4 and 6.
- **Follow-up on Step 25.** Requests never triggered in any look-legacy run (n = 220): look-legacy kept 74.8% vs none-legacy 75.3%; 37 better and 44 worse, sign test p = 0.51. On the 92 fully untriggered layouts the difference is −1.8 [−5.3, +1.4]. The earlier imbalance did not replicate. It is consistent with repeat variability, but its cause is unproven.

**Reading.**
1. The timing correction does what it should (stale releases 97% → 2%, every exception logged). It does not improve outcomes: kept is 0.8–2.5 pp lower, within noise. For always-act the CI is too wide to exclude a 5 pp loss, so the pre-registered rule says not adopted. Possible causes, not tested: the 0.14 s initial hold shifts the expert's start relative to its training, and the expert may already cope with early stale estimates, so waiting adds little.
2. Looking again now helps clearly and repeatably under both implementations: +7 to +9 pp kept, +11 to +16 pp both-kept, and about 12 pp fewer wrong first lifts, with all CIs excluding zero. Step 25's primary tests failed with one run per arm. With 3 repeats and the layout bootstrap the look benefit is well resolved. It is an exploratory (no-claim) contrast here, so it needs a pre-registered confirmation on new seeds before it counts.
3. Per the protocol ("if the adoption rule fails, report and stop"): stopped. No new jobs. Legacy timing stays the reference for always-act. Look-fixed passes the rule only by 0.1 pp and is not better than look-legacy on kept, so the reviewer decides which look implementation goes forward.

<a id="step26-review"></a>

#### Reviewer's opinion on Steps 26/26b (Dec 15, ~15:45) and my check (Claude, 15:40–16:00)

The user's instruction: "if you agree just continue and put in the note". I agree; Step 27 below follows the review.

**The review, in short.**
- **Continue.** The reviewer calls this one of the more promising results so far.
- **Their recomputation with corrected timing (look vs always-act):**
  - kept 71.6 vs 62.8%; strict (kept and nothing else moved) 70.3 vs 59.8%; both kept 52.6 vs 37.0%;
  - wrong first lift 2.0 vs 14.5%; other moved 10.9 vs 25.1%.
  - On the 107 triggered request-runs, look vs always-act: kept 67 vs 2, wrong first lift 2 vs 91, other moved 10 vs 106, falls 0 vs 4.
  - 65 of the 68 extra kept come from triggered cases. These are 37 distinct requests, repeated.
- **Sim-to-real gap (most important).** `scene_look.py` passed the simulator's clean `d.joint_vel` of the waist to the settle check. The policy receives that velocity with ±0.3 rad/s noise (and the position with ±0.01 rad noise). Only 36 of the 107 recorded settle events would pass the 0.05 rad/s threshold on the policy's noisy velocity. Fix it with a causal filter on the same encoder signals plus a short sustained requirement.
- **First-view timeouts.** Remove the release without a valid target estimate (18 releases, 12 of them later succeeded). The cost must be measured.
- **Keep the corrected timing**, mainly because it is more realistic. The reviewer's exact bootstrap for look-fixed − look-legacy gives [−4.948, +3.516], so it passes −5 pp by only 0.05 pp. Keep the legacy code for historical comparisons.
- **Wording.**
  - Say the Step 25 imbalance is consistent with noise, not proven noise.
  - The 19 physics-first divergences deserve a short look before claiming rendering is the only source.
  - No claim of general active perception yet: the missing object is nearly always on the right and the robot always turns right.
- **Plan.**
  - Step 27: fix the sensor inconsistency and confirm on fresh seeds. Five systems: always-act, abstain, always look, wait without turning, conditional look. Sizes separated from seeds, 3 repeats, ≥256 layouts subject to a power calculation. Primary endpoint: both instructions kept.
  - Step 28: harder scene families (left/right hidden, occlusion, crowding, ambiguity, absent object, lighting/calibration).
  - Step 29: learn when and where to look (geometry baseline first, then a small view-selection policy).
  - Step 30: grasping in parallel, on a copy, with v17b frozen.
  - No GR00T fine-tuning now; v17b frozen; v7 stays the end-to-end baseline; no real-robot readiness claim.

**My check.**
- **Line 869 confirmed:** `LK.update(..., d.joint_vel[:, yaw_j], ...)` used the clean simulator velocity. The settle position used `q_enc`, which has the bias but not the per-step noise. Waist yaw is `obs_joint_names[0]`, so the fix reads `obs[:, 0] + default` and `obs[:, 17]`: exactly the policy's measurements, with no extra random draws. No other controller input reads simulator state (checked every `robot.data` read in the file).
- **36/107 reproduced** (`scripts/vla/q24/settle_calib_q27.py`, offline on the 26b traces).
- **The offline replay cannot validate a filter.** The recordings leave SELECT only 4–9 steps after the clean settle, so a live run is needed (dev smoke below).
- **Also measured:** the clean rule itself fired during motion. The true waist speed around its settle steps had median 0.08 and max 0.18 rad/s, because the instantaneous velocity crosses zero while oscillating.
- I did not re-derive the reviewer's other triggered-subset numbers; Step 27 reports them directly.

<a id="step27"></a>

#### Step 27 · Sensor-consistent controller, confirmation on fresh scenes (Claude, Dec 15; protocol written before any result)

**Implementation.** Opt-in `scene_look.py --timing q27`, new `scripts/vla/q24/look_q27.py`, a subclass of the 26b `LookT`. `look.py`, `look_t.py`, and the legacy and fixed paths are unchanged.
1. **Settle from the policy's own noisy encoder signals.**
   - Causal 10-step window (0.2 s): mean position, and velocity = inverse-variance fusion of the least-squares slope of the positions with the mean of the velocity samples (expected noise sd ≈ 0.028 rad/s at rest).
   - Settled when |mean − (−0.35)| < 0.03 rad and |velocity| < 0.05 rad/s for 3 consecutive steps, using only samples taken after the turn started.
   - Turn timeout 2 s → abstain, as before.
2. **First-view timeout (1 s without a fresh estimate of the selected track): abstain**, logged as `timeout_no_estimate`. The 26b release is kept behind `--stale_first release` (logged `released_stale`) to measure the cost.
3. **New modes:**
   - `always`: turn and re-select on every request, whatever the first view showed.
   - `wait`: identical to `look`, but the waist stays still for 57 steps (1.14 s) before re-selecting from the same view. 57 = the median turn time of the new controller measured in the dev smoke (52–62 p10–p90); it was set before the smoke and confirmed by it.
4. **`--size_rng`.** Matched object sizes (the same 4 sets) are drawn per layout from their own RNG (`seed + 5003`), balanced within each run (8 layouts per size set). Before this, the size set was `seed % 4`, so seed and size were fully confounded: 10401 was the 46×70 mm set. Both objects of a layout keep the same size. The spawned sizes are verified at startup (`check_variants`).

Inputs: selector scores on delivered head RGB, the noun, the noisy waist encoder position and velocity the policy receives, the robot's own commands, and the tracker's validity and capture stamps. No simulator state.

**Scenario tests** (`scripts/vla/q24/test_look_q27.py`, CPU, simulated encoder with the policy's noise model): all 9 pass, and the 26b tests still pass.
- After a ramp to the target, settled in 200/200 noise draws, never before the ramp ended; delay median 9, max 14 steps.
- A 0.15 rad/s drift through the band never settles (50/50).
- The maximum 0.015 rad bias still settles.
- First-view timeout → abstain, or release with the flag.
- `always` turns even on agreement; `look` does not.
- `wait` never ramps the waist and re-selects only on frames captured after the dwell.
- `abstain` is unchanged.

**Dev smoke** (seed 10490, 12 s, not part of the test):
- `always`: 64/64 turns reached, no timeouts; turn median 57 steps. The filtered settle comes a median of 7 (min 5) steps after the clean instantaneous rule would have fired.
- True waist speed around the settle: median 0.026, p95 0.047, max 0.056 rad/s, against median 0.08 and max 0.18 for the 26b clean rule. The new rule settles later but on a stiller waist.
- Both runs: 0 expert-driven steps before the first decision; 0 releases without a fresh estimate. Sizes 8/8/8/8.
- `wait`: 8 triggers, all ended in abstain.

**Design (pre-registered).**
- Edge layout, frozen configuration as Steps 25/26 (learned selector, noise, matched sizes now `--size_rng`, pair/shape, hand_rate_limit, v17b5400), all arms `--timing q27`.
- **Fresh seeds 10700–10707**, never used before: 8 × 32 = 256 layouts, 512 requests.
- **Six arms:** none (always-act), abstain, always (always look), wait (dwell without turning), **look** (conditional, the method), and look_rel (look with the 26b first-view release; measures the cost of change 2).
- 3 repeats each, GPU-balanced as in 26b. 144 traced runs, 9,216 episodes. `scripts/vla/q24/run_q27.sh` → `output/vla/q27/`; analysis `scripts/vla/q24/analyze_q27.py`.
- **Power** (26b data; per-layout sd of the both-kept difference ≈ 0.37): with 256 layouts the 95% CI half-width is ≈ 4.5 pp and the detectable effect at 80% power ≈ 6.5 pp. 26b's look − always-act both-kept was +15.6 pp.

**Endpoints.**
- **Protocol check (must pass, every arm):**
  - 0 expert-driven steps before the first decision.
  - 0 releases without a fresh estimate, except logged `released_stale` in look_rel.
  - Turn ends only as reached, logged turn_timeout, or dwell_done.
  - Offline settle quality reported: true waist speed around the settle from the traces.
- **Primary (H1):** both instructions kept per layout (mean of 3 repeats), look − none. Confirmed if the 95% layout-bootstrap CI lower bound is > 0 and the protocol passes.
- **Key secondary**, both-kept, Holm step-down at 5% over three two-sided bootstrap p-values:
  - H2: look − wait (viewpoint vs extra time);
  - H3: look − always (is the conditional decision needed);
  - H4: look − abstain (benefit beyond refusing).
- **Also reported, no claim:**
  - kept, strict, wrong first lift, other moved, falls, abstained, triggered, time to success;
  - look_rel − look (cost of not releasing without an estimate);
  - the triggered subset vs always-act;
  - results by size set.
- **If H1 is not confirmed:** report and stop. If H1 is confirmed, report; Steps 28–30 go to the user and reviewer first.

**Side item: the 19 Step 26 "physics before commands" pairs** (offline on the Step 26 traces, done 16:05).
- **Where they occur.** They are only 3 environments, one per scene: edge 10400 env 23, fixed 10400 env 42, fixed 10401 env 38. In each, every affected pair diverges at the same step.
- **What happens.** In all three, the hand is striking object 0 early in the episode (steps 11–22, 0.2–0.45 s): the object slides at 5–10 mm per step and lifts 5–30 mm off the table.
- **First differences**, with a bit-identical command history up to that step:
  - the robot root differs by about 1 µm, about one float32 rounding step at those world coordinates;
  - object 0 differs by 6–120 µm (0 in one case), and the difference grows to 0.2–0.35 mm within 2 steps.
- **Reading (hypothesis, not tested).** All 64 environments are solved in one GPU PhysX scene. Contact ordering and summation order depend on the whole scene's contact set, so once other environments have diverged (render-driven), a one-ULP difference can appear in an environment with identical inputs, and an active collision amplifies it. Physics is then a secondary amplifier of the render-driven divergence, not an independent random source. Settling this needs a run where only one environment's sensor input differs, which I have not done.
- **Side observation for Step 30:** early strikes on the object during the first reach exist in all three scenes.

**Results (Dec 15, queue 16:01–21:25; 144/144 runs, 0 failures; `output/vla/q27/report.md`, 2.5 GB with traces).** One interim look at 19:48 (5 of 8 seeds) was shown to the user; nothing in the protocol changed after it.

- **Protocol: PASS in all six arms.**
  - 0 expert-driven steps before the first decision.
  - 0 releases without a fresh estimate, except the 21 logged `released_stale` in look_rel.
  - All 2,027 turns and 248 stationary dwells completed. No turn timed out.
  - Settle quality (waist speed estimated by finite differences of logged positions from 1 step before to 4 after the decision): median 0.025–0.027, p95 0.044, max 0.052 rad/s; 0% above 0.1 rad/s; 0% outside the yaw tolerance.
  - Turn median 58–60 steps, against the `wait` dwell of 57.
  - First-view timeouts occurred on the same 21 request-runs (1.4%) in none, abstain, wait, look and look_rel. Only look_rel released on timeout. Always-look proceeded directly to a second view.

Outcomes (512 requests, 256 layouts, mean of 3 repeats):

| arm | both kept | kept | strict | wrong first lift | other moved | fell | abstained | time to success (median) |
|---|---|---|---|---|---|---|---|---|
| none (always-act) | 35.0% | 60.4% | 59.0% | 15.4% | 25.1% | 1.2% | 1.4% | 2.26 s |
| abstain | 35.7% | 60.4% | 58.7% | 1.5% | 7.9% | 1.3% | 17.5% | 2.24 s |
| wait (no turn) | 39.7% | 63.5% | 61.7% | 2.3% | 8.4% | 1.5% | 14.8% | 2.30 s |
| **look (conditional)** | **48.8%** | 68.9% | 67.4% | 1.5% | 8.5% | 1.3% | 3.5% | 2.42 s |
| always (look every time) | 54.3% | 71.7% | 64.6% | 1.0% | 14.1% | 0.7% | 4.0% | 3.62 s |
| look_rel (26b release) | 50.8% | 70.6% | 68.8% | 2.1% | 10.3% | 1.5% | 1.9% | 2.46 s |

Pre-registered tests (both kept, 95% layout-bootstrap CI):

| test | difference | verdict |
|---|---|---|
| H1 look − none | **+13.8 [+9.2, +18.4]** | **CONFIRMED** |
| H2 look − wait | +9.1 [+4.4, +13.8], p = 0.0002 | look better (Holm) |
| H3 look − always | −5.5 [−11.2, +0.1], p = 0.055 | no claim |
| H4 look − abstain | +13.2 [+8.5, +18.1], p < 0.0001 | look better (Holm) |

Other differences (no claim):
- **look − always:** strict +2.8 [−1.2, +6.8]; other moved −5.6 [−8.5, −2.7]; time to success 2.42 vs 3.62 s.
- **look_rel − look:** both kept +2.0 [−1.8, +5.9]; wrong first lift +0.7 [+0.1, +1.2]; other moved +1.8 [+0.1, +3.5]. The arm-level differences include repeat variability away from the timeout cases. See the [matched timeout review](#review-26-27).
- **wait − none:** +4.7 [+1.2, +8.2] on both kept. Wait abstained on 14.8% of requests. Abstention cannot count as completion. On the 246 look-triggered rows, wait kept 32 versus four for none.
- **Triggered request-runs** (n = 246, against the same request and repeat in none): kept 147 vs 4; wrong first lift 1 vs 208 including three wrong lifts followed by a fall; other moved 13 vs 240. Net extra kept, look − none: +131 overall, +143 on triggered runs and −12 on the rest.
- **Never-triggered requests** (added after the interim look, not pre-registered): 70.9 vs 71.8% kept; layouts −1.0 [−3.7, +1.8]. This is consistent with repeat variability as in Step 26b.
- **By size set** (kept, none / look / always):
  - 46×70: 41.9 / 48.2 / 42.2%;
  - 54×58: 60.9 / 70.1 / 79.7%;
  - 58×52: 69.8 / 77.9 / 80.5%;
  - 64×46: 69.0 / 79.7 / 84.6%.
  The tall, thin set stays below 50% in every arm.

**Why always-look is nominally better (offline breakdown, exploratory).**
- On the 1,290 request-runs where look did not trigger, always kept 950 against 912 (look) and 924 (none).
- The gain is mostly in motor categories: lifted-not-placed 59 vs 86, reached-not-lifted 84 vs 96, falls 7 vs 14, wrong lifts excluding falls 13 vs 21 (13 vs 22 inclusive).
- Abstains rise (31 vs 21), and other-moved is higher.
- A motor benefit is plausible and remains unproven. Possible causes, confounded here: the expert starts from a waist already rotated toward the right side of the workspace; the ~1.2 s hold; and the second view (484 of 1,536 always-runs saw one candidate first and two after the turn).
- Separating them needs "turn without re-selection" and "hold without turning" controls on all requests. Not run.

**Reading.**
1. **Confirmed on fresh scenes with a realistic controller.** Looking again improves both-kept by about 14 pp over always-act, with 20 versus 19 falls, with wrong lifts down from 15% to 1.5% and disturbances down by two thirds.
2. **Turning and reselecting outperformed a stationary recheck.** The visual, posture and displacement effects remain entangled.
3. **The trigger is not yet earning its keep on success.**
   - Always-look is nominally 5.5 pp better on both kept (p = 0.055, not a claim).
   - Median time to first success among runs reaching success was 1.2 s lower with conditional look. It disturbed fewer other objects. Strict success differences remain inconclusive.
   - A motor effect of the turned start is a hypothesis for Step 30. See the trace review below.
4. **The conservative first-view rule** had about 2 pp lower paired completion with a confidence interval spanning zero. Keep it as the reference and test a fresh retry.
5. **Still open:**
   - The direction shortcut: everything is "hidden on the right, turn right" (Step 28).
   - The tall, thin objects: grasping (Step 30).
   - Absolute both-kept is still only about 50%.

**Stopped** per the protocol (H1 confirmed → report; Steps 28–30 go to the user and reviewer first). No jobs running.

<a id="review-26-27"></a>

#### Independent review of Steps 26, 26b and 27 · 15 December 2026

**Decision. Continue the simulation research.** Keep Step 27 conditional look with the fresh-estimate requirement as the working reference. Keep always-look as the strongest completion baseline. Preserve both, the no-turn controls, v17b checkpoint 5400 and VLA v7 with two refinements. Pause GR00T fine-tuning and learned view selection until the next controls identify the failure they would address. This is a review and a proposed plan. No new experiments have been launched.

**Main result to present.** On fresh right-edge layouts, the robot completed both instructions in 48.8% of trials with a conditional second look versus 35.0% with immediate selection and 39.7% with a stationary recheck. Both comparisons passed the planned tests. The intervention changes what the camera sees, where the arm starts and sometimes where the object is. Step 27 established the value of the combined intervention on these layouts. It leaves the separate contributions of vision and motion open.

##### Evidence checked independently

- Recounted Step 26 from 48 result files. Out of 512 requests the six repeats kept 357, 350, 355, 361, 352 and 349. Within-GPU disagreement was 19.79% and cross-GPU disagreement 19.36%. Each GPU kept 1,062/1,536. Equal totals show no aggregate difference here. They cannot establish identical trajectories or rule out every GPU effect. The 19 early physics differences concentrate in three environments. Contact ordering across environments remains a hypothesis. The Step 25 imbalance did not replicate. Noise is a plausible explanation.
- Recounted Step 26b from 48 files. Across 768 request-runs per arm, always-act kept 501 with legacy timing and 482 with corrected timing. Look kept 556 and 550. The fixed-timing contrast was exploratory. The earlier narrow timing pass applies to that protocol only. Step 27 supplies the independent test of the intervention.
- Checked all 144 Step 27 result files and their traces in `output/vla/q27/`. The 14 nonempty source and model hashes in `provenance.json` matched. The metadata for the objects, plates, positions, target and instruction matched across arms and repeats. Each adjacent pair held the layout fixed and changed the target. Each size contributed 384 request-runs per arm. Three repeats of the same scenes help estimate variability. There are 256 independent layout units in the planned analysis, not 9,216 independent scenes.
- Reran both CPU scenario suites, `scripts/vla/q24/test_look_t.py` and `test_look_q27.py`. All 18 scenarios passed. The q27 path in `scene_look.py` checks the waist ordering and passes noisy observation columns 0 and 17 into `look_q27.py`. The settle filter is causal. Legacy and 26b remain historical controls. The new path uses the sensor measurements available to the policy. I found no true object position, target index or simulator segment label driving the q27 selection or action. The 20 ms compute allowance and noise model still need physical calibration.
- All arms had zero expert-driven steps before the first decision. Per-request stale releases matched the event logs. There were **2,027 completed turns** (1,536 always, 246 look, 245 look_rel) **plus 248 stationary dwells**, for 2,275 completed interventions. No turn timed out. The maximum waist speed estimate near a completed turn was 0.05185 rad/s, from finite differences of saved positions over 20 ms. This is an offline check around the decision, not a bound on instantaneous speed.

##### What passed and what remains uncertain

Each entry below is a count across three repeats. A paired success requires both requests to succeed **within the same repeat**. Strict requires final success with the other object ending at most 3 cm from its starting horizontal position. Both strict applies that requirement to both requests.

| Controller | Both kept /768 | Both strict /768 | Kept /1,536 | Strict /1,536 | Wrong first lift | Other moved | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-act | 269 | 258 | 928 | 907 | 236 | 386 | 19 |
| Abstain on conflict | 274 | 260 | 928 | 902 | 23 | 122 | 20 |
| Wait and recheck | 305 | 283 | 975 | 948 | 36 | 129 | 23 |
| Conditional look | 375 | 355 | 1,059 | 1,035 | 23 | 131 | 20 |
| Always look | 417 | 349 | 1,102 | 992 | 15 | 217 | 10 |
| Conditional with stale release | 390 | 373 | 1,084 | 1,056 | 33 | 158 | 23 |

I reproduced the four registered both-kept intervals with the original 10,000 layout resamples, generator seed 0 and metric order. The conditional advantage over always-act was **+13.8 pp [9.2, 18.4]**, over wait **+9.1 [4.4, 13.8]**, over abstain **+13.2 [8.5, 18.1]**. The first two comparisons were positive separately on all eight seeds. Conditional versus always-look was **−5.5 [−11.2, +0.1]**, p = 0.055. Neither equivalence nor superiority of conditional look follows. Always-look also recorded fewer falls. No hardware safety claim follows from these counts.

**A useful secondary result.** On both-strict completion, conditional and always-look were 355/768 (46.2%) and 349/768 (45.4%). The difference was +0.8 pp [−5.1, +6.6]. Always-look gained 42 paired completions on the ordinary metric but lost six on the strict metric. This is a reason to compare the cost of the motion alongside success. It does not justify changing the registered endpoint after seeing the results.

**Time.** The reported 2.42 s versus 3.62 s is a difference of medians among runs that reached a placement at least once, including some later losses. The populations differ. A direct cost on all requests is the mean logged duration of the turn phase, counting zero for a skipped turn. At 50 Hz it was 14,573 ticks / 1,536 × 0.02 = **0.190 s** for conditional versus 88,773 ticks / 1,536 × 0.02 = **1.156 s** for always. This excludes capture, selection and later manipulation. The wait control held for 57 ticks versus a median of 60 on conditional turns. It is an approximate time control.

**Trigger accounting.** The 246 look triggers spanned 83 distinct layout–instruction requests. In 240 trigger events the target was on the right and in six it was on the left. On those exact 246 rows, look kept 147, wait 32, always-act four and always-look 152. All 147 look successes were strict. Wrong first lifts were **one versus 208** for look versus always-act. The earlier 205 excludes three wrong lifts that also ended in falls. Use 208 for the inclusive metric in the report. The net 131 additional successes decompose into +143 on triggered rows and −12 elsewhere. Defining eligibility from always-act’s own first scores instead gives 248 rows, again 147 versus four successes. These are exploratory subgroup checks. The main test uses every layout.

**Waiting does recover some requests.** In the wait arm 83/248 second views found two candidates and 32 requests were kept. On the matched look-triggered rows, 205 wait runs abstained. Abstaining can reduce wrong lifts, but earns no completion credit. The all-request 975 versus 928 kept for wait versus always-act cannot be attributed to abstention itself. Turning and rechecking beats this wait policy. Its extra benefit may include a pose change and physical movement of the objects.

##### New trace finding · the act of looking can move an object

Holding the arm joint targets during a waist turn still moves the hand through the world. The following diagnostic uses saved positions **only for offline scoring**. It locates when displacement occurred. It cannot identify the contact link or prove what pushed the object.

| During the turn or dwell | Interventions | Either object moved >1 cm | Target moved >3 cm | Other object moved >3 cm |
|---|---:|---:|---:|---:|
| Conditional look | 246 | 65 | 32 | 0 |
| Always look | 1,536 | 303 | 99 | 105 |
| Stationary recheck | 248 | 0 | 0 | 0 |

- **Conditional look** moved the requested object over 3 cm during 32/246 turns (13.0%, 11 distinct requests). Fifteen of these still counted as strict successes because strict only checks the distractor at the end. The other 214 turns yielded **132 successes**, so the result extends well beyond the trials with a large target shift. This subset is descriptive because motion itself determines membership.
- **Always-look** moved the right-hand object over 3 cm during 204/1,536 turns. In 105 cases it was the distractor. All 105 still exceeded 3 cm at the end. Thus 105/217 final distractor displacements had already crossed the threshold while turning, before the motor expert took over. The aggregate count alone hid this.
- **Direction matters.** For left-target requests, the right distractor ended displaced in 167/768 always-look versus 68/768 conditional. For right-target requests it was 50 versus 63. This suggests testing the swept path of the hand and forearm first. The exact source of contact needs event or video inspection. A final displacement alone cannot establish contact.
- **Sensitivity check, added after results.** Require strict success and no horizontal displacement over 3 cm of either object before the expert begins. On both requests together this yields conditional **343/768**, always-look **346/768**, always-act **258/768**. Conditional versus always-act remains +11.1 pp [6.6, 15.6]. Conditional versus always-look is −0.4 [−6.0, +5.2]. Keep the original result. Register this additional metric before a new test, with continuous peak displacement and the 1 cm sensitivity reported too.

<details>
<summary>How to reproduce the additional trace counts</summary>

Use the paired JSON and `_trace.npz` files in `output/vla/q27/`, joining by arm, seed, repeat and environment row. Check `scripts/vla/q24/scene_look.py` for the order of writes. Phase is sampled before the physics update and object positions after that same update. Only slots 0 and 1 are active in these shape pairs. For each request, use the following offline calculation with the trace `z`, JSON episode `e`, corresponding look log `lg` and row `i`.

```python
xy = z["obj_w"][:, i, :2, :2]
d = np.linalg.norm(xy - xy[0], axis=2)
turn = z["phase"][:, i] == 2  # TURN includes the stationary dwell
release = next((v["step"] for v in lg["events"] if v["what"] == "release"), len(d))
target = e["target"]  # scoring only
peak_turn = d[turn].max(axis=0, initial=0)
target_shift = peak_turn[target] > .03
other_shift = peak_turn[1 - target] > .03
strict = e["success"] and not e["other_moved"]
clean_start_and_strict = strict and d[:release].max(initial=0) <= .03
```

The first trace sample is an approximation to reset. For distractors, the maximum initial difference from saved layout XY was below 0.001 mm and the final displacement classification agreed with every JSON row. Distances are relative to the first trace sample, not cumulative path length. Pair adjacent rows within a run and average over three repeats per layout. For new paired intervals above, form the 256 integer differences in counts over three repeats. Convolve their empirical probability mass function with itself to obtain the sum over 256 independent layout draws, take the 2.5% and 97.5% quantiles and divide by 768. This evaluates the same percentile layout bootstrap without Monte Carlo variability. Added analyses are exploratory. Keep the traces until these checks and the contact review are reproducible.

</details>

##### What I would do next, in order

**1. Keep the conservative rule and test one fresh recovery.** Do not release the arm on a stale target. In the 21 release exceptions (seven distinct requests), every first view had two candidates and the requested object was on the right. Stale release kept 17 with zero wrong first lifts and one disturbance. Always-look kept 17 on the same rows, also with zero wrong lifts and one disturbance. The conservative arm abstained on all 21. The aggregate ten extra wrong lifts in look_rel occurred elsewhere, so the data do not show that releasing stale caused those wrong lifts. My reason for keeping the rule is that reaching without a current track is an unnecessary transfer risk.

Test a bounded retry for a missing fresh RGB-D estimate even when the shape score looks good. First try stationary reacquisition with a new capture timestamp. If that fails and a second view is feasible, take one conservative view, reacquire the selected object with fresh depth, otherwise abstain. Never use the right-side result, object identity from the evaluator or true target location to trigger a retry. The seven cases are debugging examples. Do not treat 17/21 as the expected recovery rate of a new retry.

**2. Step 28A, separate seeing from reaching and disturbance.** I agree with both proposed controls, with one important implementation condition. A turn invalidates a fixed pixel window. To preserve identity across a turn, use calibrated RGB-D, encoder-based camera motion and sensor-side association. Verify association on replay and log lost tracks. If the first view contains no defensible target, abstain in the no-reselection control. Never feed an oracle identity into the experiment.

- Add an all-request stationary hold and recheck with a prespecified duration distribution matched to the turn, plus an all-request turn that preserves the initial choice without reranking. Retain the Step 27 policies unchanged as references. Match time budgets, observation opportunities, arm holds and freshness rules.
- Add a small matched-pose comparison. On a shared, pre-action first view with two confident candidates and a valid depth track, vary whether to turn and whether to rerank. A turn with preserved identity still changes subsequent tracking and posture. For a stronger diagnostic, compare staying turned with returning to the initial measured yaw after the same second view, aligning handoff time and requiring fresh identity tracking. Report track loss and return-path disturbance. No single contrast isolates every motor effect.
- Inspect the traces around the first 3 cm crossing. In a small instrumented simulation replay, score first contact link, movement onset, peak displacement of both objects, turn duration and expert handoff separately. Test a smaller turn or a clearance-preserving arm posture before training a new selector. Limit or decline the turn using only camera evidence, calibration and encoder kinematics. Unknown space cannot be assumed clear.
- Keep the registered both-kept endpoint for continuity. Also report both strict, pre-handoff disturbance, wrong lifts, abstentions, falls and elapsed time on every request. Freeze thresholds on development scenes. Estimate required layouts from the paired spread for the specific contrast. Step 27’s roughly 6.5 pp detectable effect makes small differences hard to resolve. Define any acceptable loss in completion before testing a time-saving claim.

**3. Step 28B, test generalization.** Build a visible and clear reference group, left and right edge occlusion, partial hand or object occlusion, crowding and an absent-target group. Vary visibility independently of reachability, size, noun, plate clearance and starting posture. Preserve the existing right-edge suite. A mirrored scene can be unreachable for the right arm, so change camera coverage or occlusion within the reachable workspace. Include always-left, always-right, a geometry-based direction choice, wait and abstain. Absent targets require a separate correct-refusal and false-action metric. Keep these out of the ordinary placement denominator.

Use fresh seeds and three balanced repeats as a starting point, randomize arm order and keep paired instructions and repeats together in the layout bootstrap. Record first-view eligibility before trajectories diverge, ideally from the same delivered image. Give each scene its own sensor random streams and check row permutation on a small subset. Only pursue learned view choice when a simple rule has an identified failure and the benchmark rewards choosing either direction. A strong research question is whether a robot can gain useful visual evidence without disturbing the workspace while preserving completion under a time budget.

**4. Step 30 in parallel, diagnosis before retraining.** Conditional look kept 185/384 on the 46 × 70 mm group. Breaking this down by noun is more informative than pooling the group.

| Conditional look, 64 layouts × 3 repeats per noun | Wrong first lift | Carried | Placed once | Kept |
|---|---:|---:|---:|---:|
| Cylinder | 7 | 123 | 86 | 63 |
| Block | 0 | 160 | 156 | 122 |

The cylinder had 69 requests without a carry, 37 carries without a placement and 23 placements lost by the end. The block lost 34 of its 156 placements. Investigate approach, closure, slip and transport on cylinders, and release and withdrawal on both shapes. Check for early displacement and tracking loss before attributing everything to grasping. Test the prior 8 mm camera-based adjustment against unchanged v17b on held-out sizes, varying grasp height separately from withdrawal. Use a copy for any training. Do not branch on true dimensions or simulator contacts. Keep the motor expert fixed in the perception comparisons.

**Stop and proceed criteria.** A repeat of the same right-turn sweep has little value. If a smaller or better-cleared turn preserves both-kept while reducing early movement, advance it to the balanced visibility test. If the advantage disappears after matching posture and time, report the posture result and prioritize motion control. If a simple direction rule matches a learned policy, keep the simpler rule. The current evidence supports a simulation result on this task, with no physical robot validation or general directional ability established.

<a id="step28a"></a>

#### Step 28A · The physical cost of looking, and controls that separate seeing from reaching (Claude, Dec 15 21:45–; protocol written before any test result)

The user's instruction on the review above: "do that". Step 28A comes first; Step 30 starts with offline diagnosis only. Steps 28B and 29 wait for the 28A results.

**Diagnosis (offline on the Step 27 traces, plus one instrumented dev replay; simulator data for scoring only).**
- **Every turn disturbance depends on the start pose.**
  - The expert starts either near its default pose (elbow ≈ 0) or in its "down" pose (elbow ≈ 1.2), 50/50.
  - In Step 27 always-look, 774 turns started with the elbow below 0.6: 39% moved an object > 1 cm during the turn, 13.6% moved the other object and 12.8% the target by > 3 cm.
  - The 762 turns with the elbow bent ≥ 0.6 moved nothing (0%).
- **On the G1, elbow 0 means the forearm points forward.** The hand then sits over the table at object height: fingers at x ≈ 0.35 m, z ≈ 0.84 m; table top ≈ 0.75 m, object tops ≤ 0.82 m.
- **The contacting link.** An instrumented dev replay (`--diag_bodies`, which records body positions; seed 10490, `always`) found the nearest robot body at all 14 movement onsets during a turn was `right_hand_middle_1_link` (5–9 cm from the object centre, at object height). The waist turn sweeps the right fingers into the right-edge object.

**First mitigation tried in dev: `down`, rejected.**
- Moving to the expert's "down" pose before turning drives the fingers into the table top on the way down. The arm stalls (elbow 1.0 instead of 1.2, shoulder pitch −0.13 instead of +0.2) and the waist then stalls at about −0.29 rad.
- 37/38 turns timed out (dev seed 10490).

**Second mitigation, used: `raise`.**
- Before turning, if the robot's own elbow command is below 0.6 rad, it lifts the shoulder pitch to −0.6 (own rate-limited commands; about 45 steps, 0.9 s), waits 10 steps, then turns.
- This lifts the hand about 0.2 m above the object tops. The expert then takes over from the raised arm.

Dev, seed 10490, `always` against `always + raise` (one run each, indicative only):
- pre-handoff disturbance > 1 cm: 13 → 3 of 64;
- other object moved: 12 → 4;
- kept: 38 → 46; both kept: 11 → 19 of 32;
- handoff median: 69 → 109 steps.

`raise_restore` (lower the arm back after the second view) brought some disturbance back (7) and kept 41, so it is not carried forward.

**Implementation.** Opt-in `scene_look.py --timing q28`, new `scripts/vla/q24/look_q28.py` (a subclass of the Step 27 controller). With no options it makes exactly the Step 27 decisions: CPU equivalence test, 60 random scenarios.
- **New modes and options:**
  - `keep`: every request; abstain without a defensible first-view target; otherwise confirm the track with a fresh estimate, turn **keeping** the first choice, and release only on a fresh estimate after settling. The 12 px window follows the track through the turn by reprojecting its last pelvis-frame RGB-D estimate with the encoder waist pose and nominal camera calibration. Association misses and lost tracks are logged.
  - `hold`: every request; hold still for a duration drawn per environment from the Step 27 always-look turn times (`output/vla/q28/hold_steps.json`: 1,536 values, median 58 steps, p10–p90 52–63; own generator), then re-select from the same view with the `wait` rule.
  - `--ret`: after the second view is confirmed, turn the waist back to the yaw measured at the trigger, then fresh estimate → hand over.
  - `--stay`: its time control; hold turned for a draw from the same distribution, then fresh estimate → hand over.
  - `--recover`: after a first-view timeout, re-select once from the same view (new capture stamps). If that also times out, take one look; otherwise abstain.
  - `--clear down|raise|raise_restore` as above.
- **Evaluation only (simulator):** per-episode peak object displacement before the expert first drives (`pre_handoff_disp`) and during observation (`observe_disp`); `--diag_bodies` for body positions.
- **Scenario tests:** `scripts/vla/q24/test_look_q28.py`, 11 pass. They cover the clearance move before the turn, keep without re-ranking, keep abstaining, a lost kept track, the hold draw, return, stay, the recovery chain, raise and restore, and equivalence with q27. The 26b and q27 suites still pass.
- **Inputs:** as Step 27 plus the robot's own previous arm command (clearance move) and its tracker's pelvis-frame estimate (reprojection). No simulator state reaches the controller.

**Design (pre-registered).**
- Fresh seeds 10800–10807 (256 layouts), same configuration as Step 27 (`--timing q28`).
- Nine arms, 3 GPU-balanced repeats each: 216 runs, traced on repeat 0 only. `scripts/vla/q24/run_q28.sh` → `output/vla/q28/`; analysis `scripts/vla/q24/analyze_q28.py`.

| arm | what it is |
|---|---|
| look, always | the Step 27 references |
| look_raise, always_raise | with the arm clearance move |
| look_raise_rec | look_raise plus recovery |
| keep | every request turns, keeping the first choice (no re-ranking) |
| hold | every request holds still for a time-matched duration and re-selects |
| always_ret | always-look, returning to the start yaw before handing over |
| always_stay | always-look, holding turned for a matched duration before handing over |

**Endpoints.**
- **P1 (primary): look_raise vs look. ADOPT `raise` if both hold:**
  - (a) pre-handoff disturbance (either object > 1 cm before the expert first drives, per request) is lower: the 95% layout-bootstrap CI upper bound is < 0;
  - (b) both-kept is non-inferior: CI lower bound > −5 pp;
  - and the protocol passes.
- **P1b:** the same rule for always_raise vs always (supporting).
- **S1–S3: decomposition**, both kept, Holm at 5% over three two-sided bootstrap p-values:
  - S1: always − keep (the value of re-ranking after the turn);
  - S2: always − hold (turning vs a time-matched stationary recheck on every request);
  - S3: always_ret − always_stay (handing over turned vs returned, time-matched).
- **R (descriptive):** look_raise_rec − look_raise, and the outcomes on the first-view timeout rows.
- **Reported for every arm:**
  - both kept / strict / clean (strict and no pre-handoff displacement > 3 cm), kept, strict;
  - wrong lifts, other moved, falls, abstentions;
  - pre-handoff > 1 cm and > 3 cm, and the mean peak in mm;
  - observation time per request (pose + turn + return + stay + restore, zero if none);
  - median handoff time;
  - keep association misses and lost tracks; tracks lost after a return.
- **Protocol (must pass):** no expert drive before the first decision; no release without a fresh estimate; turns, dwells and returns end only as reached, dwell_done or a logged timeout.

**Decision after the results.** Per the review:
- If `raise` keeps both-kept while removing early movement, it goes into the balanced visibility test (Step 28B).
- If always-look's advantage disappears once posture and time are matched, report the posture result and prioritise motion control.

**Step 30, in parallel, offline only** (`scripts/vla/q24/grasp_diag_q30.py look`; Step 27 conditional-look traces, abstained requests excluded; simulator positions for scoring only). No training before the user and reviewer have seen it.

| stage (requests) | 46×70 block | 46×70 cyl | 54×58 block | 54×58 cyl | 58×52 block | 58×52 cyl | 64×46 block | 64×46 cyl |
|---|---|---|---|---|---|---|---|---|
| n | 189 | 183 | 188 | 180 | 189 | 186 | 186 | 182 |
| reached (< 4 cm) | 177 | 159 | 174 | 168 | 178 | 163 | 162 | 163 |
| closed near, not lifted | 18 | **36** | 9 | **21** | 5 | 16 | 1 | 5 |
| carried | 160 | 123 | 172 | 150 | 178 | 150 | 172 | 161 |
| dropped in transport | 3 | **33** | 3 | **24** | 5 | 4 | 5 | 10 |
| placed | 156 | 86 | 167 | 124 | 172 | 144 | 166 | 151 |
| placed, then lost | **34** | 23 | 4 | 18 | 8 | 9 | 3 | 8 |
| … tipped on the plate | **32** | 5 | 0 | 1 | 2 | 2 | 1 | 0 |
| … off the table | 0 | **14** | 1 | **15** | 1 | 4 | 0 | 3 |
| kept | 122 | 63 | 163 | 106 | 164 | 135 | 163 | 143 |

Three distinct motor failures, none of them perception:
1. **Cylinders slip.** Tall and medium cylinders close without lifting (36, 21) and drop during transport (33, 24). Blocks of the same size rarely do (18 and 3; 9 and 3).
2. ~~**Tall blocks tip on release.** 32 of the 34 lost 46×70 block placements end tipped over on the plate.~~ **Withdrawn ([review](#step28a-review)):** the height band cannot tell tipped-on-plate from upright-on-table; re-diagnosis with orientations in Step 28A2.
3. **Placed cylinders roll off.** 14 and 15 lost cylinder placements end below the table: they tip and roll off.

The next Step 30 work: grasp height and closure on cylinders, transport speed and grip, and the place-and-release motion for tall objects, all on a copy of v17b. To be proposed after 28A.

<a id="step28a-results"></a>

**Step 28A results (Claude, Dec 16 06:05–06:40; 216/216 runs, 0 failed; `output/vla/q28/report.md`).**
- Protocol PASS in all nine arms: no drive before the first decision, no release without a fresh estimate, every turn/dwell/return ended as reached or dwell_done, 0 pose timeouts.

| arm | both kept | both clean | kept | strict | abstained | other moved | pre-handoff >1 cm | >3 cm | observe s/request | handoff median s |
|---|---|---|---|---|---|---|---|---|---|---|
| look | 53.3% | 47.7% | 72.1% | 70.0% | 2.1% | 11.0% | 5.0% | 3.8% | 0.19 | 0.14 |
| always | 53.0% | 45.3% | 71.2% | 65.8% | 2.7% | 13.7% | 17.0% | 11.3% | 1.16 | 1.40 |
| **look_raise** | **53.5%** | **50.3%** | 72.7% | 70.4% | 2.9% | 10.0% | **0.8%** | **0.2%** | 0.28 | 0.14 |
| always_raise | 49.0% | 47.1% | 68.1% | 66.1% | 4.2% | 10.2% | 1.4% | 0.4% | 1.57 | 1.52 |
| look_raise_rec | 53.6% | 50.0% | 72.2% | 69.7% | 2.5% | 11.7% | 0.8% | 0.2% | 0.28 | 0.14 |
| keep | 34.8% | 30.6% | 60.4% | 54.4% | 17.3% | 14.6% | 12.6% | 8.2% | 0.96 | 1.36 |
| hold | 33.7% | 30.1% | 59.4% | 56.5% | 21.3% | 9.1% | 1.8% | 0.4% | 1.16 | 1.38 |
| always_ret | 37.0% | 34.4% | 60.4% | 55.6% | 18.1% | 11.3% | 19.3% | 11.7% | 2.29 | 2.60 |
| always_stay | 52.5% | 45.2% | 71.2% | 66.4% | 2.9% | 13.9% | 17.0% | 11.3% | 2.29 | 2.60 |

**P1 (primary): look_raise − look → ADOPT `raise`** under the pre-registered rule.
- pre-handoff > 1 cm −4.2 pp [−6.1, −2.5] (upper < 0);
- both kept +0.3 [−4.0, +4.4] (lower > −5 pp);
- both clean +2.6 [−1.8, +6.9]; both strict +0.5; kept +0.5.
- Cost: +0.09 s observation per request. The worst pre-handoff displacement over 1,536 requests drops from 47 cm to 3.1 cm.

**P1b: always_raise − always → NOT ADOPTED.**
- pre-handoff > 1 cm −15.6 pp [−19.9, −11.7]; both kept −4.0 [−8.7, +0.7] (lower bound misses −5 pp).
- The loss sits on requests that did not need a look: kept −4.5 [−8.0, −1.0] there (split below). The likely cause, not tested: the expert then starts from the raised arm, outside its training start poses. Under conditional look that happens only on the ~16% triggered requests, so it is diluted.

**S1–S3 (Holm, both kept): all three significant.**
- S1 always − keep: +18.2 [+12.6, +23.7].
- S2 always − hold: +19.3 [+13.4, +25.0].
- S3 always_ret − always_stay: −15.5 [−21.5, −9.8] (staying turned is better).
- Time alone does nothing: always_stay − always −0.5 [−5.1, +4.2].
- Recovery adds nothing: look_raise_rec − look_raise +0.1. On the 18 first-view timeout rows it re-acquired all 18 but kept only 1.

**Exploratory split by the first view (added after the run, not pre-registered).**
- "Triggered" = the look arm found no defensible first-view target in ≥ 2 of 3 repeats: 16.2% of requests, 32% of layouts.

| comparison | kept, triggered | kept, untriggered |
|---|---|---|
| always − keep | +66.3 [+57.8, +74.7] | +0.2 [−3.0, +3.3] |
| always − hold | +52.2 [+41.8, +62.2] | +4.0 [−0.1, +8.2] |
| always_ret − always_stay | −53.8 [−63.5, −43.4] | −2.4 [−6.1, +1.1] |
| always − look | +1.2 [−4.8, +7.2] | −1.3 [−5.2, +2.7] |
| look_raise − look | +2.4 [−6.4, +11.2] | +0.2 [−2.3, +2.6] |
| always_raise − always | +4.0 [−5.2, +13.3] | −4.5 [−8.0, −1.0] |

Kept on triggered requests: look 65%, always 66%, look_raise 68%, keep 0% (abstains by design), hold 14%, always_ret 12%. On untriggered requests every arm keeps 68–74%.

**What this means.**
1. **The whole benefit of turning comes from seeing.** It sits on the requests where the first view had no defensible target, and it comes from re-selecting in the new view. On the other 84%, turning while keeping the first choice, holding still for the same time, or turning back changes nothing measurable. S1 and S2 are therefore large only because keep and hold abstain where the first view cannot decide. They confirm that a new viewpoint, not extra time or posture, produces the gain.
2. **S3 is not a clean reach-versus-posture test.**
   - After returning to the front, the reprojected track is lost on almost exactly the triggered requests: 232 lost tracks against about 249 triggered request-runs, and 4,004 of 43,078 reprojected frames missed. The object that needed the look is not defensible from the front view either.
   - Since the expert's object input is camera-derived, it has to act from the view that sees the target.
   - So S3 says "hand over from the view that found the target", which is the current design.
3. **Always-look's raw advantage from Step 27 did not replicate on fresh seeds.**
   - always − look is −0.3 [−5.6, +4.9]; in Step 27 it was +5.5 [−0.1, +11.2].
   - always costs 6× the observation time (1.16 s vs 0.19 s) and causes 3× the pre-handoff disturbance (17% vs 5%).
   - Absolute levels moved with the seeds: look 48.8 → 53.3, always 54.3 → 53.0.
   - Conditional look is the right default.
4. **The arm clearance move removes the physical cost of looking.** On look it removes it at no outcome cost (>3 cm 3.8% → 0.2%). The adopted controller is **look_raise** (`--look look --timing q28 --clear raise`).

**Two oddities, recorded and not resolved.**
- `hold` re-selecting from the **same** view contradicts the noun on 9.9% of untriggered requests (always after a turn: 2.1%). The cause is unknown. Either the stationary recheck is not as neutral a control as intended, or the turned view is genuinely easier to rank.
- The mean peak column is dominated by one deterministic layout (seed 10802 env 54, a 54×58 purple cylinder). Once nudged, it keeps rolling and leaves the table before handoff in the longer arms: 4.5 m in always_raise, 7.8 m in always_ret. It even creeps 2.8 cm in hold, which never moves the arm. Use the > 1 cm / > 3 cm rates, not the mean peak.

**Decision and stop.**
- `raise` is adopted for conditional look. P1b failed, so it is not applied to always-look.
- By the review's rule, look_raise goes into the balanced visibility test (Step 28B). Per the advance rule, nothing new was launched: outcomes did not improve (both kept unchanged), only disturbance did.
- Proposed next, awaiting go-ahead:
  - **28B:** balanced visibility on fresh seeds with look_raise against always and none. Left/right edge placement, partial occlusion by the other object, target absent (abstain correctness), and same-colour distractors, balanced per layout.
  - **Step 30:** training on a v17b copy for the three grasp failures above, which now dominate the losses (~23% of requests are lost after the selection: kept 72.7%, abstained 2.9%, wrong first lift 1.6%).

<a id="step28a-review"></a>

#### Reviewer's opinion on Step 28A (pasted by the user, Dec 16; the reviewer kept it read-only), and my verification

**Summary of the review.**
- Adopt `look_raise` as the reference controller.
  - The reviewer's own check: on all 150 requests where the conditional controller actually performed the raise, zero had a pre-handoff disturbance > 1 cm. The remaining 12 were on requests that never triggered a look.
  - Falls rose from 1.0% to 1.6%; this is inconclusive and should be monitored.
- **Disagreement:** "the whole benefit of turning comes from seeing" is premature.
  - always − hold on layouts without a trigger is +7.1 pp [+0.4, +13.6].
  - Posture, tracking quality and later visual feedback are not excluded. **I accept this and narrow the claim**: a new view is especially valuable when the first view has no defensible target. Contributions from posture or tracking are not excluded.
- **Stationary recheck.** Of 1,287 untriggered hold request-runs, 127 abstained: 117 because the second view contradicted the noun, 10 with no fresh estimate. So the contradiction rate is 9.1% (my 9.9% was the total abstention rate).
  - Of the 117: 109 had the right-hand target, 106 had two candidates in both images, and 41 already had a chosen candidate below threshold in the first image.
  - **Cause: the confidence rule differs between views** (`look_t.py` `_after`). The first view accepts the better of two candidates whatever its score. Second views require the chosen candidate to pass THRESHOLD. A stationary recheck can therefore reject what the first view accepted, with no new evidence.
  - Request: compare identical rules on both views and look for image-edge truncation.
- **Bug A:** `scene_look.py` applied the controller override for `--look none` only under timing fixed/q27, not q28. A q28 always-act baseline would skip the initial hold. No Step 28A arm used it.
- **Bug B:** `ret` stored the start yaw as the mean of a 10-sample window still holding its zero initialisation. The first decision often arrives after 2–5 samples. All 497 completed returns (repeat 0) saved it early; 99 differed from the encoder by > 0.03 rad. This limits the return-vs-stay result further.
- **28B:** expand it with:
  - scene families: fully visible, right edge, left edge (reachable by the right arm), partial occlusion, crowded, ambiguous shape/colour, target absent, camera/lighting variation;
  - two more controllers: always-turn-left, and a direction chosen from camera geometry, visible object boundaries and encoders;
  - separation of visibility from reachability.
- **Step 30:** yes, in parallel, but first validate the failure labels.
  - All 32 "tipped on the plate" tall blocks ended at about their original centre height, and 9 ended > 10 cm from the plate centre.
  - Use simulator orientation and contact offline only to separate tipping, slipping, pushing and rolling.
  - Then improve grasp acquisition, transport retention, and release/withdrawal on copies; v17b stays frozen.
- **Order:**
  1. fix the baseline and the start yaw;
  2. resolve the confidence-rule inconsistency;
  3. 28B balanced and directional;
  4. Step 30 validation and motor work in parallel;
  5. adaptive viewpoint selection;
  6. fresh-scene evaluation.
- GR00T stays paused.

**My verification (Dec 16 morning).**
- I reproduced the hold counts exactly from `output/vla/q28/hold_*.json`: 1,287 untriggered request-runs, 117 contradictions, 10 no fresh estimate, 106 with two candidates in both views.
- Confirmed in code:
  - the rule asymmetry: `look_t.py` first view checks only a lone candidate, second view checks the chosen one;
  - Bug A (`scene_look.py` override condition);
  - Bug B (`look_q28.py` `_start_turn` used `p_hat`, the full-window mean).
- **Step 30 labels: my label was wrong.**
  - With plate thickness 12 mm, a 46×70 block lying on its side on the plate has its centre at the same height as the block standing on the table (12 − 12 mm).
  - The band also caught every "back on the table" case, because it was tested before that category.
  - The "tipped on the plate" row is withdrawn; orientation is needed. The cylinder slip rows (closed without lift, dropped in transport) do not depend on that band.
- Step 28A code snapshot for reproduction: `output/vla/q28/code_step28a/`.

<a id="step28a2"></a>

#### Step 28A2 · Corrected controls: same confidence rule on both views, q28 always-act baseline (Claude, Dec 16 09:00–; protocol written before any result)

**Fixes.** All opt-in except the `ret` start yaw, which only `--ret` uses.
- `scene_look.py`: the override condition now includes q28, so `--look none` holds until the first decision, as under fixed/q27.
- `look_q28.py`:
  - `ret` returns to the mean of the waist samples actually available (`p_init`).
  - `--rule legacy|rank|abs` (default legacy = Steps 25–28A):
    - `rank`: every view uses the first-view rule (better of two accepted; a lone candidate must pass THRESHOLD).
    - `abs`: every view requires the chosen candidate to pass THRESHOLD. A first view that fails triggers the look; the reason is logged as "best candidate below threshold".
  - `--cand_meta`: logs each candidate's box, pixel count and image-border contact. It is recomputed from the same delivered image with the selector's own component rule (logging only).
- `scene_look.py --diag_quat`: object orientations in the trace (Step 30 offline scoring only).
- Tests: `test_look_q28.py` has 6 new scenarios and 17/17 pass; the 26b and q27 suites still pass. These include:
  - rank accepts a weak pair on the recheck where legacy rejects;
  - rank still checks a lone candidate;
  - abs triggers a look on a weak pair;
  - legacy is unchanged;
  - the start yaw is taken from the available samples;
  - `none` holds until the first decision.

**Design (pre-registered).**
- Fresh seeds 10900–10907, same configuration as Step 28A.
- 7 arms × 3 GPU-balanced repeats = 168 runs, all with `--cand_meta`, traced on repeat 0 (`scripts/vla/q24/run_q28a2.sh` → `output/vla/q28a2/`; analysis `scripts/vla/q24/analyze_q28a2.py`).
- Queued first: 4 Step 30 diagnostic runs (`look_raise`, Step 27 seeds 10700–10703, repeat 0, `--diag_quat --diag_bodies`) → `output/vla/q30/`.

| arm | what it is |
|---|---|
| look_raise | the adopted reference (legacy rule) |
| look_raise_abs | the same with the absolute rule on both views (more looks) |
| hold, always | Step 28A controls (legacy rule) |
| hold_rank, always_rank | the same with the first-view rule on both views |
| none | q28 always-act baseline (fixed) |

**Endpoints.** "Triggered" uses the Step 28A definition: look_raise found no defensible first-view target in ≥ 2 of 3 repeats.
- **V1 (primary):** always_rank − hold_rank, both kept. Viewpoint under one rule, time-matched; posture is still confounded with the view.
  - Also reported: kept on triggered and untriggered requests, and both kept on layouts without a trigger.
- **B1:** look_raise − none, both kept (replicates Step 27 H1 under q28). Holm over V1 and B1.
- **C1 (adoption):** look_raise_abs − look_raise. Adopt `abs` as the reference rule if the point estimate is ≥ 0, the both-kept CI lower bound is > −5 pp, and the protocol passes. Otherwise keep legacy.
- **Descriptive:**
  - always − hold;
  - the rank-vs-legacy effect within hold and within always;
  - untriggered abstention per arm (expected to vanish in hold_rank if the 9.1% is a rule artefact);
  - image-edge contact of chosen and other candidates by view and decision.
- **Protocol:** no drive before the first decision (now including none), no release without a fresh estimate, turns and dwells end as reached or dwell_done.
- **Interpretation, fixed in advance:**
  - If hold_rank's untriggered abstention drops to about always_rank's and V1 on untriggered requests is about 0, the Step 28A untriggered gap was the rule asymmetry.
  - If V1 on untriggered requests stays > 0 under one rule, the turned view (or posture) carries information beyond the trigger cases. It then goes to 28B as a reason to consider direction-choosing controllers on every request.

<a id="step28a2-results"></a>

**Step 28A2 results (Claude, Dec 16 15:55–16:10; 168/168 runs, 0 failed; `output/vla/q28a2/report.md`).**
- Protocol PASS in all seven arms. This includes `none` under q28: 0 drives before the first decision, so the baseline fix works.
- **Logging bug (mine):** my Step 30 edit at ~13:30 moved the per-episode displacement logging of `scene_look.py` under the wrong `if`. The 60 runs started afterwards (from seed 10904 repeat 2 on) lack `pre_handoff_disp` / `observe_disp`.
  - Controller behaviour and all outcome fields are unaffected; only these two evaluation fields are missing.
  - It is fixed; the block again matches the Step 28A snapshot apart from the intended `rule` field.
  - The disturbance and "clean" columns below come from the 108 runs that recorded them (NaN-aware means).
  - The pre-registered endpoints use both kept and are complete.

| arm | both kept | both strict | both clean* | kept | kept, triggered | kept, untriggered | abstained | wrong first lift | other moved | fell | pre-handoff >1 cm* | >3 cm* | observe s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look_raise | 53.0% | 49.5% | 48.8% | 72.3% | 66.7% | 73.6% | 3.5% | 1.9% | 9.6% | 1.7% | 0.8% | 0.0% | 0.33 |
| **look_raise_abs** | **55.3%** | 51.7% | 49.0% | 73.2% | 69.1% | 74.2% | 3.3% | 1.6% | 10.2% | 0.7% | 1.0% | 0.3% | 0.49 |
| hold | 33.1% | 31.4% | 30.4% | 58.0% | 13.1% | 68.1% | 22.5% | 0.7% | 8.3% | 1.1% | 1.6% | 0.5% | 1.16 |
| hold_rank | 39.6% | 37.4% | 35.9% | 62.2% | 19.5% | 71.8% | 16.8% | 1.8% | 9.6% | 0.6% | 1.6% | 0.5% | 1.16 |
| always | 48.7% | 41.9% | 41.5% | 69.1% | 57.4% | 71.7% | 3.0% | 1.6% | 16.6% | 0.7% | 17.2% | 12.2% | 1.15 |
| always_rank | 49.0% | 42.8% | 43.2% | 69.6% | 59.6% | 71.9% | 0.0% | 2.4% | 16.7% | 1.0% | 15.9% | 10.9% | 1.15 |
| none | 34.1% | 31.0% | 31.5% | 59.4% | 3.2% | 72.0% | 1.8% | 16.8% | 27.5% | 1.1% | 0.6% | 0.0% | 0.00 |

(*) from the 108 runs with displacement fields. "Triggered" = look_raise found no defensible first-view target in ≥ 2 of 3 repeats: 18.4% of requests.

**Pre-registered endpoints.**
- **V1 (primary), always_rank − hold_rank, both kept: +9.4 pp [+3.5, +15.2], Holm-significant.** The whole effect is on triggered requests:
  - kept, triggered: +40.1 [+30.1, +50.0];
  - kept, untriggered: **+0.1 [−3.7, +3.9]**;
  - both kept on layouts without a trigger: **−1.6 [−8.3, +5.3]**.
- **B1, look_raise − none, both kept: +18.9 pp [+14.2, +23.6], Holm-significant.** This replicates Step 27 H1 (+13.8) on fresh seeds under q28: kept on triggered requests 66.7% vs 3.2%. Untriggered +1.6 [−0.7, +3.9].
- **C1, look_raise_abs − look_raise: both kept +2.3 [−1.7, +6.2] → ADOPT `abs`** (point ≥ 0, lower bound > −5 pp, protocol PASS).
  - More looks: triggered 27.4% vs 18.2%; observation 0.49 vs 0.33 s per request.
  - Both clean +0.2; wrong first lift −0.3; abstained −0.2; falls 0.7 vs 1.7 (not tested).

**What this settles (the review's points 2 and 3).**
1. **The results support rule asymmetry as one explanation of the Step 28A untriggered gap.** See the [direct interaction check](#review-28a2-v19).
   - Under one rule on both views, turning adds nothing measurable on requests whose first view was defensible (+0.1 kept, −1.6 both kept on trigger-free layouts).
   - The reviewer's +7.1 on trigger-free layouts (28A, always − hold) reappears here only under the legacy rule: always − hold +3.6 kept untriggered, with abstention −7.4.
   - **The claim stays narrow but now has a control:** a new view helps when the first view has no defensible target. With one rule, there is no detectable benefit otherwise. Posture is still confounded with the view on triggered requests.
2. **Stationary recheck under rank:** untriggered abstention 9.1% → 3.8%; always_rank 0.0%.
   - **Corrected after replaying the recorded decisions.** In 186 of 204 second-view noun rejections a single candidate was present in each view and agreement was below 0.5 both times. The earlier threshold-flip interpretation was incorrect. [Counts and method](#review-28a2-v19).
3. **Image edge:**
   - 14.6% of chosen first-view candidates touch the image border; after the turn, 3.6–3.7%. The turn moves the right-edge objects off the border.
   - Under hold, rejected second views touch the edge only slightly more often than accepted ones (20.9% vs 17.9%), so truncation is not the main driver of the recheck rejections.
4. **always vs look:** look_raise − always +4.3 [−1.4, +10.0] (descriptive). always moves the other object far more often (16.6% vs 9.6%) and has pre-handoff disturbance 17% vs 0.8%.

**Decision.**
- The reference controller becomes **look_raise_abs** (`--look look --timing q28 --clear raise --rule abs`). v17b stays frozen.
- The Step 28A causal claim is narrowed as above.
- No further controller refinement (diminishing returns; review). Step 30 Phase 2 training (V19a/b) runs now; 28B is prepared alongside.

<a id="step30-orient"></a>

**Step 30 re-diagnosis with orientations (Dec 16 09:50; `scripts/vla/q24/grasp_diag_q30b.py`).**
- **Data:** 4 runs `output/vla/q30/diag30_107{00..03}_r0`: look_raise on the Step 27 seeds, `--diag_quat --diag_bodies`, 241 non-abstained requests, 184 kept, 57 lost. Simulator state was used for offline scoring only.
- **Labels:**
  - The first failure stage comes from the target's tilt (quaternion; tipped > 45°, early tip > 30°), lift, gripper and grasp-point distance.
  - The final state is plate/table × upright/tipped, or off the table.
  - Release = the step after the grasp point was last within 5 cm. The trace's `carried` flag is latched, so it cannot mark the release.
  - Plate positions are start positions.

| first failure stage | 46×70 block | 46×70 cyl | 54×58 block | 54×58 cyl | 58×52 block | 58×52 cyl | 64×46 block | 64×46 cyl | all |
|---|---|---|---|---|---|---|---|---|---|
| n | 29 | 32 | 30 | 30 | 31 | 30 | 31 | 28 | 241 |
| robot fell | 0 | 1 | 0 | 1 | 1 | 0 | 2 | 0 | 5 |
| wrong object lifted | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 3 |
| not reached | 2 | 0 | 0 | 1 | 0 | 1 | 0 | 3 | 7 |
| tipped before handoff (look turn) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| **tipped before lift** (then not lifted / lifted) | 0 | **13** | 1 | **8** | 0 | 0 | 3 | 1 | **26** |
| closed, no lift: pushed | 2 | 2 | 0 | 1 | 0 | 1 | 0 | 1 | 7 |
| closed, no lift: slipped | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dropped in transport | 1 | 2 | 0 | 0 | 1 | 0 | 0 | 1 | 5 |
| placed, lost: tipped at release | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| placed, lost: pushed while withdrawing | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| kept | 21 | 13 | 28 | 19 | 28 | 28 | 26 | 21 | 184 |

**What changes.**
1. **The dominant motor loss is knocking the target over during grasp acquisition.**
   - It accounts for 26 of 57 lost requests, 13 of 19 on tall cylinders and 8 of 11 on 54×58 cylinders.
   - 30 of the 32 early-tip events start while the gripper is closing.
   - The grasp point is typically 5–10 cm from the object centre when the tilt passes 30° (median ≈ 7 cm). The hand closes too early or too far off, and the fingers topple tall, round objects.
   - Of those lifted after toppling, 11 of 18 end off the table.
2. **Pure slip barely happens.** No "closed, no lift" case shows slipping without a push or tip, and only 5 are dropped in transport.
   - The Step 27 height-only rows for "closed near, not lifted" and "dropped in transport" largely counted these toppled objects.
   - The "cylinders slip" finding is withdrawn as stated: it is toppling during closure.
3. **Release problems are small:** 2 tipped at release and 2 pushed while withdrawing (all tall). No tall block "tipped on the plate" in the sense claimed before.
4. "Closed, no lift: pushed": 6 of 7 end upright on the plate region. The expert slides the object over without lifting it, which does not count as a placement.
5. **No target tipped during the look turn under look_raise**, consistent with Step 28A.

**Step 30 priority (proposal):** grasp acquisition on tall and round objects comes first.
- Close only when the grasp point is near: finger-encoder feedback and a camera-derived height/width estimate (both robot-available).
- Approach height and lateral alignment for tall cylinders.
- Transport retention and release are secondary.
- On a v17b copy only; v17b stays frozen.

<a id="review-priorities"></a>

#### Reviewer's opinion on priorities after the orientation diagnosis (pasted by the user, Dec 16 ~13:00; read-only), the user's instruction, and decisions

**User (Dec 16):** "for now don't talk about real robot because it is not connected to this pc, just focus on other thing". Real-robot and real-camera work is therefore out of scope until the user says otherwise. Transfer risk is addressed in simulation only: calibration, lighting, materials, rendering and sensor noise.

**Review, short.**
- **Effort:** Steps 26–28A2 were necessary. 28A (disturbance 5.0% → 0.8% at equal completion) is real progress, not polishing. Further controller refinement now has diminishing returns.
- **Grasping is the top priority.** On the 4 diagnostic runs: 128 layouts, 67 both kept. In 21 of the 26 early-tip failures the partner request succeeded, so recovering them would give 88/128 = 68.8% (a ceiling on this sample, not a prediction).
- **Do not hard-gate closure yet.**
  - Objects tilted > 30° before the lift in 60 requests, and 28 still succeeded (> 45°: 48 and 18; > 60°: 47 and 17).
  - In 25 of the 26 early-tip failures the gripper command was rising when the tilt first passed 5°; by 30°, only in 10.
  - Test delayed closure, slower closure, lower grasp, lateral alignment, adaptive closure from encoders, then RL fine-tuning on a copy.
- **Perception is not "nearly solved".** Separate semantic perception (which object) from geometric perception (where and how to grasp). Geometric errors can appear as motor failures.
- **Allocation:** Step 30 60%, sensor transfer and geometric perception 25%, Step 28B prepared alongside 15%. Viewpoint-policy training waits for motor gains. v17b, `look_raise` and VLA v7 stay frozen as references.
- **Standing rule (adopted, replaces my "judge purely by both kept"):** every experiment addresses a measured failure, a credible transfer risk or a scientific uncertainty that affects the next decision. Before running it, define its primary metric, baseline, expected benefit and stopping criterion.
- **Promoting a manipulation policy requires all of:**
  - better both kept on fresh matched layouts;
  - no unacceptable regression in strict, falls or disturbance;
  - no privileged information;
  - the gain survives changes in sensor noise and physical conditions.

**My verification.** On the same 4 runs: both kept 67/128; tilt-before-lift > 30° / 45° / 60°: 60/28, 48/18, 47/17 episodes/successful (identical). My own early-tip count, without the stage hierarchy, is 31 failures, of which 25 had a successful partner; consistent with the reviewer's 26/21.

**Decisions.**
- Step 30 Phase 1: controlled wrapper experiments on the frozen expert, below.
- Geometric perception, in simulation: `--diag_quat` now also records the robot root orientation, so the per-step camera estimate error in the pelvis frame can be computed offline. It will be analysed against grasp outcome from the Phase 1 traces.
- 28B design is prepared alongside, without the real-camera items.

<a id="step30-p1"></a>

#### Step 30 Phase 1 · Grasp-acquisition wrappers on the frozen expert (Claude, Dec 16; protocol written before any result)

**Hypotheses from the orientation diagnosis.** Tall/round targets topple while the gripper closes. Either closure starts too early or too fast, or the grasp is too high or off-centre.

**Wrappers.** Opt-in `scene_look.py` flags; the default path is unchanged; the expert stays v17b `model_5400`; robot-side only.
- `--grip_slow S`: the closing rate limit of the expert's own gripper command is scaled by S (opening unchanged).
- `--grip_gate D`: the gripper command may not increase while the grasp point is farther than D from the camera's object estimate. The grasp point comes from encoder readings through the MJCF FK chain to the same `right_grasp` site as the metric (`output/vla/q30/right_grasp_chain.json`, `g1pp.safety.ChainFK`). The estimate is the expert's own pelvis-frame input. This is the hard rule the reviewer cautioned about, tested as a screen, not adopted a priori.
- `--aim_dz Z`: the camera object height given to the expert is lowered by Z when valid (aim lower).

**Design.**
- Fresh seeds 11000–11007, `look_raise` configuration as Step 28A2, 3 GPU-balanced repeats.
- Arms:
  - base;
  - slow50 (`--grip_slow 0.5`);
  - slow25 (`--grip_slow 0.25`);
  - gate5 (`--grip_gate 0.05`);
  - aim10 (`--aim_dz 0.01`).
- 120 runs; traces with orientations on repeat 0. Starts after 28A2 ends.
- **Primary metric:** both kept vs base (layout bootstrap, B = 10000), Holm over the four wrappers.
- **Mechanism metric** (repeat 0, orientation): early-tip rate, i.e. target tilt > 30° before the first lift on non-abstained requests.
- **Also reported:** strict, kept, falls, pre-handoff disturbance, other-moved, time to success.
- **Expected benefit:** if a wrapper halves early tipping without new failures, both kept +5 to +8 pp (from the 21-of-26 partner analysis).
- **Stopping and decision:**
  - A wrapper is a **candidate** for Phase 2 if its both-kept point estimate is ≥ +3 pp, its CI lower bound is > −3 pp, its early-tip rate is lower, and falls and strict do not regress by > 2 pp.
  - Candidates are not promoted; they inform the fine-tuning of a v17b copy (Phase 2), which must meet the promotion criteria above.
  - If no wrapper is a candidate, record it and move to the lateral alignment / approach analysis before any training.

<a id="step30-p1-dev"></a>

**Step 30 Phase 1, dev evidence and cancellation (Dec 16 14:10; before launch).**
- Dev seed 10491, one run each, look_raise, `--diag_quat`, `output/vla/q30/dev/`. The robot-side distance (encoder FK − camera estimate) agrees with the metric: median −5 mm, p10–p90 −2.3 to +2.0 cm, within 15 cm.

| arm | kept /64 | both /32 | reached | early tip (> 30° before lift) /60 | robot fell |
|---|---|---|---|---|---|
| base | 44 | 15 | 53 | 18 | 0 |
| aim10 | 39 | 13 | 54 | 18 | 0 |
| slow50 | 36 | 11 | 54 | 17 | 1 |
| gate5 | 24 | 5 | 44 | **27** | **11** |
| gate + slow + aim | 16 | 2 | 36 | 33 | 5 |

- **Wrappers on the frozen expert do not touch the mechanism.**
  - None lowers early tipping, and every one costs kept requests.
  - The closure gate is harmful: more tipping, falls, fewer reaches.
  - The expert is closed-loop, and overriding its gripper or its object input moves it off its training distribution, as the reviewer cautioned.
- **The 120-run screen is cancelled before launch.** Under the standing rule it would not inform the next decision: the mechanism metric is unchanged on dev, and the gate is clearly harmful. This is one dev seed, so the "no effect" rows are indicative only. No wrapper is carried forward.
- **Contact geometry at tip onset** (diag30 runs, body positions, tall cylinders h ≥ 58 mm; offline only):
  - The nearest hand link at the first 5° of tilt sits high on the object: median +0.67 half-heights above the centre in lost requests (n = 22; IQR −0.10 to +1.05).
  - At closure onset in clean kept grasps it sits at +0.20 (n = 23; IQR −0.03 to +0.66).
  - The leading link in failures is the middle fingertip (`right_hand_middle_1_link`, 14 of 22).
  - So the fingers strike the upper part of the cylinder and topple it. This is cause (c) of the v17 notes ("the policy's cube approach knocks cylinders over"), now measured.
- **This is an old, known v17 problem:** "Cylinders do not improve … tipped / knocked and roll off the table". Four causes were suspected, not separated:
  - (a) the training pusher shoving tall cylinders;
  - (b) no rolling resistance in MuJoCo;
  - (c) the cube approach;
  - (d) off-table termination, so no recovery practice.

<a id="step30-p2"></a>

**Step 30 Phase 2 proposal: fine-tune a copy of v17b for tall/round objects (to be specified in full before launch, after 28A2).**
- **Candidate changes in the training task** (MuJoCo / mjlab, opt-in config; the actor inputs are unchanged):
  - a reward penalty on target tilt before lift (privileged in the reward only);
  - a shaping term for first-contact height near the object's centre of mass on tall objects (reward only);
  - no pusher on standing cylinders (a training artefact);
  - rolling resistance on cylinders;
  - a higher share of tall cylinders.
- **Primary metric:** both kept on fresh matched Isaac layouts against v17b + look_raise.
- **Mechanism metric:** early tipping on tall cylinders.
- **Expected benefit:** up to +16 pp both kept on the diagnostic sample (ceiling); realistically +5 to +10.
- **Stopping:** abandon if after ~1,000 iterations MuJoCo standing-cylinder success has not improved by > 5 points over v17b with blocks not worse.
- **Promotion:** the reviewer's four criteria.

**Phase 2 specification (Dec 16 14:05; written before any training result).**
- **Code** (opt-in; default tasks unchanged):
  - `mdp/rewards.py` `topple`: |tilt − spawn tilt| / 45°, clamped to 1, while not carried; weight −2 per step.
  - `mdp/rewards.py` `contact_high`: while the index/middle fingers touch an object that stood at spawn, the higher distal link's height above the object centre in half-heights beyond 0.3, capped at 1, while not carried; weight −1.
  - `make_env_cfg(topple=, topple_contact=, p_cylinder=)`.
  - Tasks `G1-Dex3-PickPlace-Cam-V19a` (both terms, 50% cylinders) and `-V19b` (topple only, 50% cylinders; ablation).
  - Both are rewards only; the actor inputs and the 63-dim contract are unchanged.
  - Smoke test: 64 envs, 2 iterations, both terms active; the smoke run was deleted.
- **Training:**
  - Resume from v17b `model_5400`, read-only via `--agent.resume`; checksum `737718909fc3d37d` verified before and after the smoke test.
  - 4096 envs, 800 iterations, seed 1, one GPU each, in parallel (`tmux pp_v19`). It starts after 28A2 ends and its analysis has run.
- **Evaluation, same session, paired with v17b 5400:**
  1. MuJoCo `check_v17.py` (v17 world, level 4, 3 × 128): success by block / standing / lying cylinder, falls, dropped off the table.
  2. `check_pusher` level 4 and level 0 (3 × 128) for regressions.
  3. Only if (1) and (2) pass: export, then the Isaac edge benchmark with look_raise on fresh seeds 11000–11007, 3 repeats, against v17b. Primary both kept; mechanism early tipping (`--diag_quat`, repeat 0); also strict, falls, disturbance.
- **Stop or continue:**
  - MuJoCo standing-cylinder success must rise > 5 points with blocks not worse by > 3 and falls not up by > 2. Otherwise the arm stops at 800 iterations and is recorded as negative.
  - Promotion only under the reviewer's four criteria, including a noise/physics robustness check: Isaac `--noise` plus a lighting variation.

<a id="review-28a2-v19"></a>

#### Independent review of Step 28A2 and Step 30 handoff · Dec 16, 2026, Berlin

**Decision.** Continue the two V19 runs already in progress. I started one follow-up queue at 16:23 in Denver tmux `pp_v19_eval`. It owns the entire MuJoCo screen for both candidates and the baseline. **When the training watcher fires, read this queue's log before doing anything else. Do not start a second evaluation.** At review time the queue was waiting for training. No V19 performance result is available yet. Keep v17b, VLA v7 and the earlier frozen references intact. No hardware work.

##### What the control establishes

I reread all 168 raw JSON files in `output/vla/q28a2/` using a separate read-only script, `scripts/vla/q24/audit_q28a2.py`. I checked object specifications, plate specifications, locations, target and instruction across arms and repeats, the paired target swap, the first-drive check and the fresh-release check. There are 256 layouts, two requests per layout and three repeats. A pair counts when both requests succeed in the same repeat. The 768 pair outcomes per arm are repeated observations on 256 layouts. Treating them as 768 independent layouts would exaggerate precision.

| Comparison | Both kept, tested vs control | Difference | Original 95% interval | Decision |
|---|---|---|---|---|
| V1, always_rank vs hold_rank | 376 vs 304 of 768 | +9.38 pp | +3.5 to +15.2 | Accept the turn advantage under the common rank rule on this distribution |
| B1, look_raise vs none | 407 vs 262 of 768 | +18.88 pp | +14.2 to +23.6 | Replication of the conditional controller result |
| C1, look_raise_abs vs look_raise | 425 vs 407 of 768 | +2.34 pp | −1.7 to +6.2 | Passes the registered adoption rule. Superiority remains uncertain |

- V1 and B1 passed the original Holm procedure. The script also computes separate 10,000-draw layout intervals with RNG seed 0 restarted for each comparison. V1, B1 and C1 give [+3.52, +15.23], [+14.06, +23.57] and [−1.69, +6.51] pp. Small differences from the original sequential RNG draws are expected. The original analysis governs the decisions.
- The common subgroup is defined by a first-view trigger in at least two of the three **legacy look_raise** repeats. It covers 94 of 512 requests, or 282 repeated outcomes. Under V1, turning kept 168/282 against 55/282, a gain of 113. On the other requests it kept 901/1,254 against 900/1,254, a gain of one. These are request counts. The paired endpoint gained 72 pairs. The subgroup describes a typical first view for that request, rather than a guarantee that every render in each arm agreed.
- I accept the following paper wording. **On these right-edge layouts, turning and reselecting improved completion relative to a time-matched stationary recheck under one confidence rule. The observed benefit was concentrated in requests whose initial view usually lacked a defensible target.** There is no detectable benefit on the rest. The confidence interval still permits a small effect. Turning changes posture, occlusion and visual evidence together. The experiment cannot assign all of the gain to vision alone.
- I also tested the proposed explanation directly. For untriggered requests, subtract the rank turn effect from the legacy turn effect, i.e. (always − hold) − (always_rank − hold_rank). The estimated difference is **+3.51 pp [−0.24, +7.20]** with both instructions and all repeats resampled together by layout. This exploratory interval includes zero. A rule mismatch is plausible. The evidence falls short of proving it caused the entire earlier gap. The earlier +7.1 on trigger-free *pairs* and this interaction on *requests* are different estimands.
- I accept `look_raise_abs` as a working reference. The prespecified rule asked for a nonnegative estimate, lower bound above −5 pp and protocol pass. C1 met all three. It spent 0.487 vs 0.327 seconds observing per request and triggered 421 vs 280 times out of 1,536. That is **141 extra looks for 18 additional observed pair completions** in aggregate. The uncertainty includes a loss. Report time alongside success and keep the legacy control available. The B1 estimate belongs to legacy `look_raise`. It cannot be cited as the measured effect of `abs` alone.
- Always turning carries costs. The other object moved in 257/1,536 requests under always_rank vs 147/1,536 under hold_rank. This is a whole-episode outcome. The separate pre-handoff measure is incomplete. I confirmed 10 missing runs each in always_rank and none, and 8 each in the other five arms. Keep all 168 for complete endpoints. For disturbance and clean endpoints, label the 108 available runs and avoid generalizing to the missing later seeds. No missing value was imputed and no archived output was edited.

##### Correction that changes the next diagnostic

The previous explanation of the 186 stationary rejections was backwards. I used the instruction noun to convert the chosen candidate's recorded cylinder score to agreement (score for cylinder, 1 − score for block). The threshold is 0.5. The recorded event is `second view contradicts noun`. Rank accepts either two candidates or a passing lone candidate.

| hold_rank second-view noun rejections | Count | First view | Second view |
|---|---|---|---|
| One candidate in both images | 186 | All below 0.5, median 0.00158, maximum 0.35124 | All below 0.5, median 0.00052, maximum 0.40560 |
| Two candidates then one | 9 | Chosen agreement below 0.5 | Below 0.5 |
| Two candidates then one | 9 | Chosen agreement at least 0.5 | Below 0.5 |

All 186 lone/lone rejections are in the **triggered** group. There were zero downward crossings among those 186. Only nine of the 204 had a passing score first, and even there the candidate set changed. Identity across views is unproven. Of the 48 **untriggered** hold_rank abstentions, 18 lost the two-candidate choice and 30 lacked a fresh estimate after the second view. Across the whole arm there were 258 abstentions, of which 204 were noun rejections. Lowering the threshold or averaging scores is a poor first response. For the residual 30, inspect frame delivery, mask support and track validity before reconsidering the timing rule. Preserve the fresh-estimate requirement.

##### Step 30 judgement before seeing the training outcomes

The closure gate reduced kept from 44 to 24 of 64 with 11 falls in the dev comparison. I would retire it. The finger-height observation is useful evidence of a possible mechanism. It compares different instants (first 5° of tilt in failures vs closure onset in clean successes), and the nearest link origin is a proxy for physical contact. Compare the same approach landmark in both groups before claiming causation. The earlier 21 recoverable partner pairs give a ceiling on those diagnostic layouts. I would make no +5 to +10 pp forecast.

- Both training logs show a resume from `2026-12-11_21-42-35_v17b_real/model_5400.pt`. The two saved environment configurations specify 50% cylinders vs the default 35%. V19a has both terms and V19b has only topple. Both logs show nonzero contributions from the configured terms. At 16:24 the logs showed 5568/6200 and 5560/6200. Training is owned by `pp_v19` via `scripts/vla/q24/run_v19.sh`. The reported ETA is approximate.
- **No objection to finishing the two bounded experiments.** In `mdp/rewards.py`, topple penalizes absolute tilt change from the first episode steps, saturating around 45°, while `carried` is false. It can penalize a pusher-induced change, a useful rotation of a lying object or an eventual recovery. In `mdp/common.py`, carried latches once the contact-based grasp lifts more than 3 cm. An object held still without a useful grasp can look good on tilt. Track grasp, lift, drops, falls and success together.
- V19a's contact_high uses the higher of two distal link origins when the finger group reports contact. The higher link need not be the link in contact. The normalization uses current support half-height, which varies with tilt in the realism world. The standing-at-spawn test includes upright blocks. A decrease in this penalty alone cannot demonstrate lower actual contact. The specific comparison A vs B measures the incremental effect of this proxy in one training seed with topple present. Either vs v17b bundles added optimization, cylinder sampling and reward changes. A causal reward claim would need matched continued training with the same sampling and neither penalty, followed by replication.
- **Sensor boundary.** I checked the task registrations, observation groups, reward code and the 63-wide actor input in each available checkpoint. Joint encoders, IMU-derived signals, own previous command and camera-derived estimates remain the actor inputs. The selector uses the instruction and delivered camera observations. True poses, contacts, shape flags, target labels and tilt are confined to the existing simulation-side training rewards/critic and separate offline scoring as applicable. They must never select a grasp, set a threshold, trigger a look, gate closure or correct a command at execution. The work here adds no observation, actor, reward or environment change.

##### Additional work completed while training · Is the camera aim point already high?

I ran `scripts/vla/q24/audit_q30_geometry.py` on `output/vla/q30/dev/base.json` and its saved trace, seed 10491, unmodified v17b. This is a descriptive check on one dev batch. The older four diag30 traces lack `root_q`, so I excluded them instead of assuming a fixed pelvis frame.

- At first approach within 10, 8 or 6 cm after drive begins and before a 3 cm lift, require the target to have stayed below 5° tilt and the actor's target estimate to be valid. This landmark uses simulator geometry **offline only**. Trace poses are post-step, observations are pre-step. Compare `obs[t+1, 50:53]` to the target centre minus root position at t, rotated into the pelvis with inverse root quaternion. This measures the delivered estimate including delay. The tracker age field is time since update, not full sensor latency. Early tip means >30° before first lift, whether the request succeeded or failed.

| Landmark | No early tip, n | Later early tip, n | Median signed z offset, no tip / tip | Median horizontal error, no tip / tip |
|---|---|---|---|---|
| 10 cm | 35 | 14 | +14.9 / +16.2 mm | 13.7 / 13.6 mm |
| 8 cm | 32 | 11 | +14.8 / +18.2 mm | 13.5 / 14.9 mm |
| 6 cm | 27 | 8 | +15.8 / +13.2 mm | 13.0 / 14.6 mm |

At 8 cm, 4 never drove, 4 lacked a crossing, 11 had already tilted and 2 lacked a valid estimate. Among the 43 included, 7/11 later-tipping and 30/32 other requests succeeded. For cylinders at least 58 mm tall at 10 cm, the z offsets were +16.45 mm without tipping (6) and +16.54 mm with tipping (7). The samples overlap across landmarks and the nearest landmark excludes many early failures. These are selected subsets. They do not establish equivalence.

**Interpretation.** The actor sees a trimmed centroid of visible RGB-D pixels (`masked_centroid_optical`), so an offset from the geometric centre is expected. Both groups have a substantial positive z offset. Its difference changes sign at 6 cm. There is little support here for blindly subtracting a fixed 15 mm. The existing aim10 dev result also lost kept requests. Next compare the change in estimated centre as fingers occlude the target, at matched distance and size, and test whether a change in the *delivered* estimate precedes a change in the command. A useful candidate on a future training copy would estimate the table plane and object extent from visible depth, keep uncertainty when depth support disappears and train with those sensor-derived features. No true dimensions, simulator masks, known table height or true grasp point may enter that path. First test whether the signal predicts the failure on held-out traces.

##### Live queue, decision boundary and verification

- `scripts/vla/q24/eval_v19.py --queue` waits for the existing launcher to finish. Its shell `wait` and `V19_DONE` alone cannot certify two good models. The queue checks both final `model_6199.pt` files (iterations 5400 through 6199), iteration metadata, finite actor tensors and input width. It checks v17b SHA-256 `737718909fc3d37d5e692c1290c9e46c9c325271a063c12e33e7cd3bddfe1ef0`. Run directories under `logs/rsl_rl/g1_pick_place/` are `2026-12-16_15-55-23_v19a_topple_contact` and `2026-12-16_15-56-53_v19b_topple`. No intermediate checkpoint substitution.
- Order is v17 realism world level 4, then pusher level 4, then level 0. Each world has three seeds (1–3), three checkpoints and 128 environments per job. **27 jobs, 3,456 simulated episodes**, including a new baseline. A seed stays on the same GPU across models within each world. The first model rotates by seed. The first two seeds run concurrently, the third follows. The queue checks GPU occupancy before launching each job. Matching seed and shape do not guarantee identical physics.
- The original `scripts/dev/check_v17.py` and `scripts/dev/check_pusher.py` run unchanged. The v17 evaluator emits success-ever and shape counts. The wrapper saves per-environment shape, grasp, success, fall and drop flags only after the rollout and checks shape masks across policies. The pusher checks also report success at end. Both evaluators remove the separate robot velocity disturbance event. The task's object pusher is configured separately. These single-object diagnostics cannot establish paired Isaac success.
- **Gate unchanged.** Pool success counts over actual denominators per shape, then compare to the new v17b. Require standing-cylinder gain **>5 pp**, block change **≥−3 pp**, fall change **≤+2 pp** using unrounded fractions. A failure stops that candidate at 800 updates. The previous nine archived baseline files were used to test the parser only. They are never substituted for new data. As an illustration of sensitivity, the archived standing denominator was 122, where seven extra successes cross five points. This is a screening threshold, not a significance test.
- On completion inspect `output/dev/v19/screen/report.md`, the per-job JSONs, `*.rows.json`, logs and `sha256.json`. Check L4 and L0 success-ever **and** success-at-end, falls and grasp-to-lift losses. The existing plan gives no numerical pusher veto. Leave this review explicit. **The queue stops here.** No automatic export, Isaac launch, deletion or promotion. If both candidates fail, record the negative and retain v17b. If tilt falls while grasp or lift falls too, investigate avoidance before any new reward. If A and B behave alike, prefer the simpler B for follow-up subject to the gates.
- For eligible candidates, respect the written Phase 2 comparison on fresh Isaac seeds 11000–11007, three repeats, identical `look_raise` on candidate and v17b, with `--diag_quat` on repeat 0. Explicitly lock the original legacy rule for this registered test. Run a separate matched `look_raise_abs` check before changing the current system reference. Never compare a legacy baseline to an abs candidate. Report both kept first, then strict, falls, pre-handoff disturbance completeness, early tips, recoveries and partner successes. Check noise, lighting and a physical perturbation separately before promotion. Preserve the registered four promotion criteria above.
- For the paper, keep 28B as a falsification test. Balance which side is hidden, size and crowding independently of seed, include cases with both objects clearly visible, and compare fixed right, fixed left, stationary recheck and an image-evidence direction rule at matched observation budgets. A particularly informative control is a **turn-away** of comparable duration and magnitude where the scene permits it. Compare the added visibility, paired completion and disturbance. If only a fixed right turn on these right-edge scenes helps, restrict the claim to this layout. No 28B job launched here.

**Reproduction on Denver** from `~/Mohammad/pick_place`. These commands inspect or verify only.

```bash
tmux list-sessions
tail -n 12 output/dev/v19/screen/queue.log
.venv/bin/python -B scripts/vla/q24/audit_q28a2.py
.venv/bin/python -B scripts/vla/q24/audit_q30_geometry.py
.venv/bin/python -B scripts/vla/q24/eval_v19.py --check
```

The live preflight passed at 16:23. I also tested the two evaluator entry points with GPUs hidden and `--help`, and exercised all 27 job slots, report generation and a no-relaunch restart in a temporary directory with simulated subprocess results. This validates orchestration only. The actual GPU screen remains pending. If the session ends with `FAILED`, read the traceback and job log first. After resolving the cause and confirming no active evaluation session, restart the same command `.venv/bin/python -B -u scripts/vla/q24/eval_v19.py --queue` from the same directory in tmux, appending to `output/dev/v19/screen/queue.log`. A process lock, source and model manifest and checksummed completion markers protect against accidental duplicate work and mixing results. A changed manifest requires review before reuse.

<a id="step30-p2-results"></a>

**Step 30 Phase 2 results: V19a / V19b MuJoCo screen (Dec 16 18:10–18:23).**
- Training ended 18:10 (both at `model_6199`).
- The reviewer's queue `pp_v19_eval` ran the 27-job screen (`output/dev/v19/screen/report.md`; seeds 1–3 × 128 envs per world; a fresh v17b baseline in the same session).
- Pre-registered gate: standing cylinders > +5 pp, blocks ≥ −3 pp, falls ≤ +2 pp (v17 world).

| v17 world (384 each) | v17b | V19a (topple + contact) | V19b (topple only) |
|---|---|---|---|
| success | 50.0% | 49.0% (−1.0) | 51.0% (+1.0) |
| standing cylinder (n = 122) | 31.1% | 35.2% (+4.1) | **38.5% (+7.4)** |
| lying cylinder (n = 30) | 16.7% | 23.3% (+6.7) | 26.7% (+10.0) |
| block (n = 232) | 64.2% | 59.5% (**−4.7**) | 60.8% (**−3.5**) |
| dropped off the table | 24.5% | 19.0% (−5.5) | 18.8% (−5.7) |
| fell | 2.1% | 2.1% | 1.8% |

| pusher worlds | v17b | V19a | V19b |
|---|---|---|---|
| L4 success / at end | 81.5 / 76.8% | 78.6 / 72.7% (−2.9 / −4.2) | 78.6 / 74.0% (−2.9 / −2.9) |
| L4 fell | 3.6% | 1.8% | 1.6% |
| L0 success / at end | 79.7 / 73.7% | 77.1 / 70.3% (−2.6 / −3.4) | 75.3 / 70.1% (−4.4 / −3.6) |
| L0 fell | 0.8% | 2.6% | 1.8% |

**Verdict under the pre-registered gate: both STOP at 800 iterations.**
- V19a fails on both standing cylinders (+4.1) and blocks (−4.7).
- V19b passes standing cylinders (+7.4) but fails blocks (−3.45, just past −3).
- No export, no Isaac test, no promotion.

**Reading.**
1. **The measured improvement is fewer off-table events, primarily on standing cylinders.** The [independent Phase 3 audit](#step30-p3) separates this observation from the proposed tipping mechanism.
   - Objects dropped off the table −5.5 / −5.7 pp; standing cylinders +4 / +7; lying +7 / +10.
   - The added contact-height term (V19a) does not help beyond the tipping penalty alone; if anything it does less.
2. **It costs blocks and the pusher tasks (−2.6 to −4.7 pp).**
   - Two changes are confounded: the reward terms, and the cylinder share raised from 35% to 50% (fewer block episodes).
   - From this screen I cannot tell which causes the block loss.
3. **Uncertainty is large for the shape subgroups.** A standing-cylinder SE of about ±4 pp per arm (n = 122) means +7.4 is roughly 1.3 SE of the difference. The block drop (n = 232, SE ≈ ±3 pp) is similarly uncertain. Treat the pattern as a trade-off, not a precise effect.
4. **Net: not a realistic overall improvement.** By the advance rule, I stop here and launch nothing further.

**Options for the next decision (for the reviewer and the user):**
- (a) V19b's tipping penalty with the original 35% cylinder share, which isolates whether the block cost comes from the mix;
- (b) a shape-balanced sampler or curriculum that keeps block exposure while adding tall-cylinder episodes;
- (c) a grasp-approach change for tall objects (aim the contact below the centre of mass) rather than a penalty;
- (d) accept that MuJoCo cylinders differ physically from Isaac (no rolling resistance, the v17 suspicion (b)) and measure V19b in Isaac before deciding. This breaks the pre-registered gate, so it needs explicit agreement.

<a id="step30-p3"></a>

#### Step 30 Phase 3 · Restoring block exposure and controlling for continued training

**Decision recorded before launch, Dec 16, 18:44 Berlin.** User asks to continue, preserve working policies and document the work. Choose option (a) plus an equal-compute control. Keep the two V19a/b stop decisions. Neither will be trained further, exported or sent to Isaac. The next question is whether the standing-cylinder gain can survive restoration of the original shape mix without losing block competence. A second question is how much of any change comes from 800 more PPO updates alone.

| Arm | Start, read only | Cylinder probability at startup | Additional shaping | Updates | Role |
|---|---|---|---|---|---|
| v17b | model_5400 | Original world | None | 0 | Frozen comparison |
| V19b | Same | 50% | topple −2 | 800 already done | Historical mix comparison only |
| V19c | Same | 35% | topple −2 | 800 | Proposed candidate on GPU 0 |
| V19d | Same | 35% | None | 800 | Matched continuation on GPU 1 |

- Keep 4,096 environments, seed 1, same optimizer resume, PPO, observations and body safety. No contact_high. `scripts/vla/q24/train_v19cd.py --check` passed on Denver at 18:43. Removing only the run name and the additional reward makes the two serialized training configurations identical. No changes to registered tasks or shared code. Both start independently at frozen v17b. Use final model_6199 only.
- Compare C against v17b for the candidate decision, D against v17b for ordinary continuation, and C against D for the additional penalty at 35%. Compare C to archived B on shared seeds as a mix diagnostic. Each training recipe has one realization. Different GPUs and training variability limit attribution. The missing 50% no-penalty cell prevents a full interaction estimate.
- **Locked screen** follows the previous protocol. Three policies (v17b, C, D) × seeds 1–3 × 128 environments × v17world L4, pusher L4 and pusher L0. Require standing-cylinder success-ever gain >5 pp, blocks ≥−3 pp, falls ≤+2 pp vs the newly evaluated v17b on the realism world. Pool actual counts by shape before applying unrounded cutoffs. Report each arm separately. Inspect both success-ever and success-at-end, lift and falls for L4 and L0. No automatic export or promotion. D is an attribution control. A positive D needs its own review.
- **Independent precision check fixed in advance.** Add seeds 19301–19306 in the v17 realism world only, same three policies × 128 environments. Keep this table separate for estimating whether directions repeat on other layouts. No pooling with the screen, rescue of a failed gate, or tuning on these seeds. All 45 jobs form one MuJoCo evaluation, then stop. Review survival of the gain, regressions and physical robustness before any eligible Isaac work. No new hardware task.

##### Independent audit of Phase 2 and why the new controls matter

I checked the saved hash manifest and all 27 completed result bundles against their completion markers. The JSONs match the reported gate and all v17-world shape masks agree by seed and row. The following counts are offline diagnostics from `scripts/vla/q24/audit_v19.py`. They compare the same evaluation seed and environment index. Matching initial shape and index cannot ensure identical noise or contacts throughout a rollout. The paired p values are exploratory, two-sided exact binomial tests of the discordant outcomes, with no multiplicity correction. They quantify evaluation uncertainty only. One training run per recipe cannot identify variance over training seeds.

| V19b relative to v17b | Baseline → V19b | V19b only / baseline only | Difference | Paired p |
|---|---|---|---|---|
| Standing cylinder success-ever | 38 → 47 of 122 | 23 / 14 | +7.38 pp | 0.188 |
| Lying cylinder success-ever | 5 → 8 of 30 | 5 / 2 | +10.00 pp | 0.453 |
| Block success-ever | 149 → 141 of 232 | 33 / 41 | −3.45 pp | 0.416 |
| Standing cylinder off table | 66 → 48 of 122 | 13 / 31 | −14.75 pp | 0.0096 |
| Standing cylinder grasp-ever | 110 → 109 of 122 | 7 / 8 | −0.82 pp | 1.000 |

**The strongest observation is containment.** Eighteen of the net 22 fewer off-table events are standing cylinders. V19b recorded one fewer standing-cylinder grasp (7 gained, 8 lost). Its total success-ever rose by only four, 192 → 196 of 384. Forty trials dropped only under v17b and 18 dropped only under V19b. Of the 40 baseline-only drops, 15 became new successes, 15 remained unsuccessful, 7 had already succeeded under both policies and 3 had succeeded only under v17b. A trial can register success and drop later. Neither this table nor the reward curve directly measures early tipping. The data support fewer off-table events. They do not prove the penalty caused a better approach or lift. A vs B gives no convincing evidence to keep contact_high for this next test. It does not settle whether a more accurate contact objective could help.

**Look at the transition into lift.** In the separate moving-block L4 test, grasp-ever was 370 → 368, lift-ever 336 → 323 and success-at-end 295 → 284. Static L0 had 367 → 369 grasps, 329 → 322 lifts and 283 → 269 successes at end. In the mutually exclusive failure breakdown, the reached-but-not-lifted category rose from 31 to 41 under L4 and 33 to 42 under L0. This suggests checking what the hand does after acquiring the object. Tipping avoidance could reward cautious behavior, ordinary continued training could shift the policy, or sampling could have changed the block skills. A drop metric alone would miss this trade-off.

**Keep the gate.** With 149/232 baseline block successes, a candidate needed at least 143 under the −3 pp limit. V19b had 141. One additional success would still fail. The point estimate is a screening decision with substantial uncertainty. Do not waive it, round the difference before applying it, or move B to Isaac through a second test. The next comparison uses the newly measured baseline and actual denominators. No numerical pusher veto was registered in Phase 2, so the pusher results remain an explicit regression review before export.

**Why C and D.** The 35% vs 50% value is a startup probability per environment (`mdp/events.py:object_shapes`), not a guaranteed proportion of completed episodes. Different episode durations can change realized exposure. Configuration comparison of the saved YAMLs confirms B → C changes only `p_cylinder` in the environment. C → D removes exactly the −2 topple term. The agent settings agree apart from run names. No optimizer, actor, curriculum or contact rule was added. This is a more informative use of two free GPUs than another penalty sweep. It still cannot separate training stochasticity from a modest effect.

- If C passes and D is similar on both seed sets, give continued training credit and do not claim a unique reward benefit.
- If C passes, D trails and the block loss shrinks relative to historical B, the original mix plus topple merits a fresh test. Check whether the lift losses also disappear. A mix explanation remains provisional.
- If C loses lift or block success relative to D even at the original mix, move away from broad pre-carry penalties. Investigate the sequence from the first reliable depth estimate to finger closure and initial lift. Compare camera estimate drift, estimate age, encoder-derived relative motion and commanded closure at the same approach landmark. A candidate for a subsequent copy is learning to continue a stable grasp using finger motion and command history under occlusion. First establish a predictive signal on held-out traces. Avoid reintroducing the failed hard closure gate.
- If both fail, record a negative, retain v17b and stop these continuations. If either passes, review L4, L0, strictness, drop and fall patterns, then decide on an eligible fresh paired Isaac comparison. The end goal remains both instructions kept with low disturbance. There is no automatic transition to Isaac.

##### Launch, verification and handoff

At 18:42 both A40s were idle and no project session was running. I started two independent tmux sessions on Denver at 18:44:27. Both resumed the read-only `2026-12-11_21-42-35_v17b_real/model_5400.pt` with SHA-256 `737718909fc3d37d5e692c1290c9e46c9c325271a063c12e33e7cd3bddfe1ef0`. The hash was unchanged after launch. No existing policy, training dataset, simulator environment implementation or archived evaluation was edited.

| Session | Physical GPU | Console and output |
|---|---|---|
| `pp_v19c` | 0 | `output/dev/v19cd/v19c.log` and `logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35/` |
| `pp_v19d` | 1 | `output/dev/v19cd/v19d.log` and `logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19d_control35/` |
| `pp_v19cd_eval` | Waits for both, then 0 and 1 | `output/dev/v19cd/queue.log`, then `output/dev/v19cd/screen/report.md` and the underlying JSONs |

The launch command inside each training session is `CUDA_VISIBLE_DEVICES=<physical GPU> .venv/bin/python -B -u scripts/vla/q24/train_v19cd.py <v19c or v19d>` from `~/Mohammad/pick_place`. Each session redirects to its own console log and writes the shell exit code to the corresponding `.exit` file. Both logs say local cuda:0 because only one GPU is visible to each process. The saved training settings use seed 1 and 32 steps per environment per update. At 18:47 C and D had reached iterations 5416 and 5415. C logged a nonzero topple reward. The early ETA was around 21:00 Berlin for training, followed by evaluation. This is a progress snapshot only.

**The evaluation is already queued.** The command is `.venv/bin/python -B -u scripts/vla/q24/eval_v19cd.py --queue`. Preflight passed at 18:46:08 with the baseline and both initial 63-input actors. It checks trainer exit status and completion markers, validates the final checkpoint iteration and finite actor tensors and checks hashes of the source files, saved configs and models. Keep those files unchanged through evaluation. It reuses the Phase 2 scoring code in a separate directory. A seed stays on the same GPU across models, with rotating model order. Both GPUs are checked for occupancy. The 27 original-protocol jobs cover 3,456 episodes and 18 independent-layout jobs add 2,304, for 5,760 total. The report lists C, D, v17b, paired C-only/D-only successes and unrounded gate decisions. Historical B remains in `output/dev/v19/screen/report.md` for context. The new report is written only at the end.

I tested 45 mocked job slots with archived result schemas, both GPUs' assignments, all four report tables, the two cutoff decisions and a restart without rerunning completed jobs in a temporary directory. These tests are orchestration checks. **C and D have no measured final results at this writing.** If the queue logs FAILED, check both training exit files, the traceback, checkpoints and per-job logs. Do not create a second active session or bypass a changed manifest. After the cause is resolved an evaluation restart can reuse validated completion markers. No recurring watcher was created.

**Sensor boundary.** The existing actor contract stays at 63 inputs with camera-derived estimates, encoders, IMU-derived signals and own action history. No true shape, pose, tilt, contact, simulator ID or environment seed can change an action or a runtime decision. The existing reward and critic use training-only state. Simulator measurements in the reports are offline scores. V19c retains the existing training-only tilt reward. V19d omits it. There is no new runtime input or change to `docs/DESIGN.md`.

**18:49 verification.** The two training sessions were active at 5425 and 5424 of 6200, each using about 10 GB of GPU memory. The third session was waiting for both trainers as planned. Budget roughly another 20–30 minutes after training for the 45 jobs using Phase 2 throughput, subject to GPU availability.

**Read-only verification commands on Denver** from the project directory

```bash
tmux list-sessions
nvidia-smi
tail -n 50 output/dev/v19cd/v19c.log
tail -n 50 output/dev/v19cd/v19d.log
tail -n 15 output/dev/v19cd/queue.log
.venv/bin/python -B scripts/vla/q24/audit_v19.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/vla/q24/train_v19cd.py --check
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/vla/q24/check_q28b_fov.py
```

<a id="step30-p3-results"></a>

#### Step 30 Phase 3 results · V19c passes the shape screen, V19d control is worse (Claude, Dec 16 ~21:30)

The queue finished at 21:18:59 (`SCREEN_DONE`): 45/45 jobs, 5,760 episodes. Full tables are in `output/dev/v19cd/screen/report.md`. Nothing was exported and nothing ran in Isaac. All GPUs are idle and no `pp_*` session is left.

**Locked gate** (v17 world, seeds 1–3, 384 episodes per policy; unrounded differences against the v17b measured in the same queue):

| Metric | v17b | V19c (topple, 35%) | V19d (no topple, 35%) | C − base | D − base | Gate |
|---|---|---|---|---|---|---|
| Standing cylinder success | 39/122 | 47/122 | 36/122 | **+6.56** | −2.46 | > +5 |
| Block success | 146/232 | 159/232 | 134/232 | **+5.60** | −5.17 | ≥ −3 |
| Falls | 10 | 6 | 1 | **−1.04** | −2.34 | ≤ +2 |
| All success | 49.48% | 55.47% | 47.14% | +5.99 | −2.34 | — |
| Off the table | 23.70% | 20.05% | 23.96% | −3.65 | +0.26 | — |
| Lying cylinder (n = 30) | 5 | 7 | 11 | +6.67 | +20.0 | — |

Result: **V19c PASS (shape screen only). V19d STOP.** Paired by environment against D, C has 53/28 C-only/D-only block successes and 26/15 standing-cylinder ones. Lying cylinders go the other way (2/6), but n = 30.

**Pusher review** (seeds 1–3, 384 episodes each; no numerical veto was registered):

| | v17b | V19c | V19d |
|---|---|---|---|
| L4 success / at end | 79.43 / 73.18 | 81.25 / 76.04 (+1.82 / +2.86) | 74.74 / 70.83 |
| L4 lifted / falls | 86.72 / 2.08 | 87.24 / 0.78 | 82.55 / 1.30 |
| L0 success / at end | 80.73 / 73.44 | 77.60 / 72.92 (−3.12 / −0.52) | 75.78 / 72.14 |
| L0 lifted / falls | 87.24 / 2.08 | 86.20 / 1.56 | 82.03 / 1.30 |

**Independent seeds 19301–19306** (diagnostic only, 768 episodes per policy): C − base is +4.56 on all success, +4.24 on blocks and +6.73 on standing cylinders (96 vs 81 of 223). Falls are +0.78 (22 vs 16 of 768); this is the only adverse direction. D − base is −0.39, −1.01 and −1.79. The direction of every gate metric repeats on new layouts.

**Interpretation (one training run per recipe, so training noise is not separated from the effect):**
- The V19b block loss came from the 50% cylinder mix, not from the topple term. At 35% the same term improves blocks.
- Plain continued training (D) is flat or worse on almost everything, especially lift (−4 to −5 pp on both pushers). So C's gain is not explained by 800 more updates. In the decision rule above, this is the "C passes, D trails" case.
- The one regression is static pusher L0 success-ever (−3.1 pp, 12 of 384); at end it is only −0.5, with the same grasp rate (+0.3) and lift −1.0. Most of the difference is episodes that succeed earlier and then lose the object. It needs a check, but it is not a stop signal.
- Remaining items to check before any Isaac work: L0 on more seeds, and the fall rate on independent seeds (+0.8 pp).

**Sensor boundary unchanged.** V19c is the same 63-input actor. The topple term uses simulator tilt only in the training reward. No change to `docs/DESIGN.md`.

**Not launched (waiting for review):** export of `v19c_topple35/model_6199` to a new deploy folder (v17b stays frozen), then the registered Isaac comparison against v17b. That comparison uses fresh seeds 11000–11007 × 3 repeats with the look_raise controller locked for both policies, plus a matched look_raise_abs check. The V19a/b run directories can be deleted after review. V19d is a negative control: keep its report and delete its checkpoints once the review is done.

<a id="step30-p4"></a>

#### Step 30 Phase 4 · Isaac comparison of V19c against v17b (Claude, Dec 17; protocol written before any result)

**Why.** The reviewer approved this on Dec 17 after checking all 45 MuJoCo results and their checksums. Their exploratory paired tests on seeds 19301–19306: V19c vs v17b 138 wins / 103 losses, p = 0.028; V19c vs V19d 153 / 115, p = 0.024. The open question is whether the MuJoCo gain transfers to Isaac and raises both kept (55.3% with look_raise_abs in 28A2). They flagged three things to watch:
- static objects: not lifted rose 31 → 39 and not released 10 → 17;
- lying cylinders: V19c 18% vs V19d 32% on the independent seeds, a possible "no rotation" side effect;
- the mix explanation for V19b is supported but not proven (one training run per recipe).

**Export.** `output/deploy/v19c6199/`: policy.onnx, deploy_spec.json, model_6199.pt (SHA `b46b977e…`), README, SHA256SUMS. Every runtime field of the deploy spec matches v17b5400's. Only the checkpoint path and two documentation-only fields differ (`train_camera_model` camera extras and `training_world`, which the newer export script records for realism runs; no runtime reads them, checked by grep). No safety_cfg (not calibrated; scene_look does not use it). `output/deploy/v17b5400` is unchanged (SHA256SUMS re-checked).

**Design.** `scripts/vla/q24/run_q30i.sh` writes into `output/vla/q30i/`. The analysis is `scripts/vla/q24/analyze_q30i.py`, tested on renamed 28A2 files before launch.
- Same configuration as 28A2: edge layout, `--noise`, learned selection, timing q28, `--size_rng`, `--cand_meta`, 64 environments. Fresh seeds 11000–11007, never used before. 3 repeats.
- Arms: policy {v17b, V19c} × rule {look_raise legacy (registered primary), look_raise_abs (matched check)}. 96 runs.
- Repeat 0 records traces with `--diag_quat --diag_bodies` (logging only).
- Each (seed, repeat) cell runs all four arms on one GPU, alternating by seed and repeat. The arm order rotates with the seed.
- Then MuJoCo static pusher L0 on seeds 4–9 × 128 for v17b and V19c (12 jobs), the reviewer's static-object check.

**Decision rules (fixed now).** Unit: layout (instruction pair), repeats averaged first, layout bootstrap, B = 10000.
- **P, primary:** V19c − v17b both kept under legacy look_raise. BETTER if the 95% CI lower bound > 0. POSITIVE (not significant) if the point > 0. Otherwise NOT BETTER.
- **Guards (legacy arms):**
  - both strict CI lower bound > −5 pp;
  - falls difference ≤ +2 pp;
  - pre-handoff disturbance > 1 cm difference ≤ +2 pp;
  - protocol checks pass: no drive before the first decision, no stale release, correct rule and policy folder.
- **A, matched abs check:** same metrics, descriptive. The sign must not reverse before V19c can replace v17b inside the look_raise_abs system.
- **M, mechanism (repeat 0, descriptive):** early tip (> 30° before first lift) by object, lifted given reached, placed then lost, partner kept.
- **L0:** the seed 1–3 drop counts as replicated if success-ever ≤ −3 pp and at end ≤ −2 pp on seeds 4–9.
- **Promotion** still needs the reviewer's four criteria. That includes separate noise, lighting and physical perturbation checks, which are not part of this run. No automatic promotion. v17b stays the reference until review.

**Expected effect.** MuJoCo gained about +5 pp overall, mostly on blocks and standing cylinders. In Isaac, at most part of that should show up in both kept, perhaps +2 to +4 pp. That is near the CI half-width of about 4 pp seen in 28A2, so POSITIVE-but-not-significant is a realistic outcome.

**Sensor boundary.** Same 63-input actor and same controller. Simulator state is used only for scoring and offline diagnosis. No change to `docs/DESIGN.md`.

<a id="step30-p4-results"></a>

#### Step 30 Phase 4 results · V19c did not improve Isaac both-kept success reliably. v17b stays the expert (Claude, Dec 17 ~11:00)

The queue ran 07:12–10:48: 96 Isaac runs and 12 MuJoCo L0 jobs, none failed, all four arms passed the protocol checks. Report: `output/vla/q30i/report.md`. Extra paired tipping test: `scripts/vla/q24/tipcheck_q30i.py` (offline, simulator state for scoring only). These seeds are harder than 28A2's: v17b with look_raise kept both in 47.7% here vs 53.0% there.

**Registered verdict: NOT ELIGIBLE. V19c is not promoted.**

| | v17b | V19c | V19c − v17b [95% CI] |
|---|---|---|---|
| P: both kept, legacy look_raise | 47.7% | 48.0% | **+0.4 [−4.2, +4.9]**, POSITIVE (not significant), p = 0.86 |
| Both strict, legacy | 44.1% | 43.8% | −0.4 [**−5.1**, +4.3]: guard violated (barely) |
| Falls, legacy | 1.6% | 2.3% | +0.7 [−0.5, +1.8]: guard ok |
| Pre-handoff disturbance > 1 cm | 0.6% | 0.6% | 0.0: guard ok |
| A: both kept, look_raise_abs | 49.7% | 49.1% | −0.7 [−5.3, +4.2]: the sign reverses |
| Falls, abs | 1.5% | 3.1% | +1.6 [+0.3, +2.8] |

Paired layouts (both kept, repeats averaged): legacy 69 better / 123 equal / 64 worse; abs 65 / 116 / 75.

**Mechanism (repeat-0 traces, 496 matched legacy requests and 491 matched abs requests).** The [independent review](#step30-p4-review) adds a terminal-frame sensitivity check and separates losses with and without falls.
- **The penalty does transfer as behaviour.** Early tipping (> 30° before the first lift) drops from 27.5% to 23.7% (legacy) and from 27.2% to 21.6% (abs). Paired, v17b-only vs V19c-only tips: 71/53 (p = 0.13) and 72/44 (p = 0.012). For objects up to 52 mm it is 30/16 (p = 0.054) and 36/13 (p = 0.0014). Small and medium blocks and cylinders tip about half as often.
- **The dominant failure does not change.** The tall 70 mm cylinders tip early in about 60% of requests under both policies (59.0 / 62.3 / 61.7 / 60.7%), and the 58 mm cylinders in about 31–37%.
- **Early tipping is associated with worse retention.** v17b legacy kept 43.1% with an early tip vs 84.2% without.
- **Repeat-0 observations.** Kept without an early tip falls from 84.2% to 79.7% (legacy) and from 84.6% to 82.3% (abs). Placed then lost rises from 5.4% to 8.0% and from 7.9% to 9.1%. Lifted given reached is 93.7% → 91.3% (legacy) but 92.9% → 93.8% (abs). The all-repeat decomposition below corrects the earlier attribution to release failure.

**Static L0 check (MuJoCo, seeds 4–9, 768 each):** success-ever +0.65, at end −0.13, lifted +1.0, falls −0.4. The seed 1–3 drop does not replicate. "Not released" is again higher (+1.2 pp, 2.7% vs 1.6%).

**Reading.**
- The MuJoCo gain did not produce a reliable improvement on the paired Isaac benchmark. The tests also differ in scene, sensors, intervention and outcome definition. Tall cylinders are the largest individual failure group. The all-repeat analysis below finds more late falls with V19c.
- By the standing rule this is a negative result. No further V19 continuation, no robustness checks, no promotion. v17b `model_5400` and `look_raise_abs` stay the reference system.
- `output/deploy/v19c6199` is kept as the record of a tested, rejected candidate.

**Open question, still untested.** Does MuJoCo show the same roughly 60% tall-cylinder early-tip rate on comparable scenes? The MuJoCo screen scored success and drops. The matched diagnostic proposed below is needed to interpret a difference in tipping.

**Cleanup recommendation after review.** Retain comparison artifacts for reproducibility. See the retention assessment below.

<a id="step30-p4-review"></a>

#### Independent review of Step 30 Phase 4 · Dec 17, 2026

**Decision.** Keep v17b 5400 with `look_raise_abs`. V19c 6199 stays a rejected comparison policy. No further V19 training, no promotion, no new GPU experiments and no deletion in this review. The evidence supports a change in tipping frequency for some objects. It does not show a reliable increase in completing both instructions. The most consequential correction is that **late falls account for the entire net increase in placed-then-lost counts in both comparisons**. This changes which diagnostic to run.

##### Checks against the saved data

- I checked 108 DONE lines, zero FAILED lines, all 22 provenance hashes, and both export SHA256SUMS files. I read all 96 Isaac JSONs, 32 repeat-0 traces and 12 L0 JSONs. Initial object and plate data, layout positions, instruction and target matched across arms and repeats. I checked the adjacent instruction swap, export, rule, learned selector, noise, hand rate limit, 64 environments, q28 timing, raised arm, fresh releases and no early drive. I reproduced `output/vla/q30i/report.md` exactly by rerunning the analysis with its file write intercepted in memory. The archived report was not overwritten. I separately recomputed the counts, paired layout differences and trace labels.
- The paired unit is 256 layouts, with three repeats of two requests. There are 768 layout-repeat outcomes and 1,536 request outcomes per arm. The registered comparison is legacy. Both kept changed from 366 to 369 of 768 (+0.39 pp, registered interval −4.2 to +4.9). Both strict went from 339 to 336 (−0.39 pp, lower bound about −5.08 pp). The primary already fails to establish an improvement. The narrow miss on the guard does not decide the result by itself.
- Under the current abs controller both kept went from 382 to 377 and both strict from 357 to 338. Falls increased from 23 to 47 of 1,536. The absolute increase of 1.56 pp is descriptive under the protocol and concerning. It was present on seven of eight seed totals. The reference score on these layouts is **49.7%**. The earlier **55.3%** belongs to the 28A2 layouts. Comparing different seeds does not measure a policy regression.
- L0 seeds 4–9 give 595 → 600 successes ever and 563 → 562 successes at end out of 768. The registered L0 regression did not replicate. The final failure label `not_released` went from 12 to 21. This MuJoCo label and the Isaac loss after a recorded successful release describe different events.

##### What actually happened after placement

The table uses **all repeats**, including abstentions in the denominator. The two loss columns are mutually exclusive. In `scene_look.py`, `placed_ever` requires a prior carry, the target resting in the plate region and within 4 cm of its centre, hand distance >8 cm and object speed <0.05 m/s. A subsequent fall ends eligibility for final success even if the object stays in place. These are simulated events for evaluation only.

| Arm | Ever successful | Kept at end | Ever successful, then lost with a fall | Lost without a fall | Fall-associated losses with partner kept |
|---|---|---|---|---|---|
| v17b legacy | 1,156 | 1,054 | 8 | 94 | 7 |
| V19c legacy | 1,174 | 1,054 | 33 | 87 | 22 |
| v17b abs | 1,156 | 1,071 | 11 | 74 | 8 |
| V19c abs | 1,183 | 1,075 | 41 | 67 | 33 |

- Legacy total losses after success rise by 18, composed of **25 more with a fall and 7 fewer without**. Abs total losses rise by 23, composed of **30 more with a fall and 7 fewer without**. Under abs, V19c reached success 27 more times and finished successfully only four more times. The pair endpoint still lost five. The fall-associated losses with a successful partner matter especially for that endpoint.
- An exploratory paired bootstrap of the joint event “ever successful, lost and fell”, keeping both requests and all three repeats together within each layout (10,000 resamples, seed 0), gives legacy +1.63 pp [+0.78, +2.54] and abs +1.95 [+0.98, +2.99]. The corresponding differences for losses without a fall are −0.46 [−2.02, +1.11] and −0.46 [−1.82, +0.91]. These are additional diagnostics on the same data. The registered outcomes and decision rules are unchanged.
- Under abs, falls without any prior success actually decrease from 12 to 6. With legacy they decrease from 17 to 2. Aggregating early and late falls hides this reversal. A claim that V19c simply has a worse release is unsupported by this decomposition.
- In repeat 0 I aligned the first success timestamp to its post-step sample and measured through the last live frame, which includes the terminating event. In **15/15 V19c abs placement-loss cases with a fall** the target moved at most 1 cm horizontally from its first-success position throughout that interval. Median time to the fall was **6.36 s**, range 4.20–9.48 s. In V19c legacy this was 10/11 and median 5.66 s. None of these traced cases had a drop termination. The corresponding v17b counts were only 2/4 and 2/3. This shows a late balance failure after a successful placement. Target XY alone cannot establish that orientation, plate position and every other success condition remained valid throughout. It also cannot identify the cause of the fall.
- For reproducibility, run the following read-only check on Denver in the project root using `.venv/bin/python -B`. The output columns are ever, kept, lost with fall, lost without fall, lost with fall and partner kept, then trace count, median seconds and count within 1 cm.

```python
from pathlib import Path
import json
import numpy as np

root = Path("output/vla/q30i")
for arm in ("v17b_lr", "v19c_lr", "v17b_lra", "v19c_lra"):
    counts = np.zeros(5, dtype=int)
    trace = []
    for seed in range(11000, 11008):
        for r in range(3):
            f = root / f"{arm}_{seed}_r{r}"
            ep = json.loads(f.with_suffix(".json").read_text())["episodes"]
            if r == 0:
                with np.load(str(f) + "_trace.npz") as z:
                    alive, xyz = z["alive"], z["obj_w"]
            for i, e in enumerate(ep):
                lost = e["placed_ever"] and not e["success"]
                after = lost and e["fell"]
                counts += [e["placed_ever"], e["success"], after,
                           lost and not e["fell"], after and ep[i ^ 1]["success"]]
                if r == 0 and after:
                    start = round(e["t_success"] / .02) - 1
                    end = np.flatnonzero(alive[:, i])[-1]
                    assert start < end and not e["dropped"]
                    xy = xyz[start:end+1, i, e["target"], :2]
                    trace.append([.02 * (end - start), np.linalg.norm(xy - xy[0], axis=1).max()])
    dt, shift = np.array(trace).T
    print(arm, counts, len(dt), np.median(dt), sum(shift <= .01))
```

##### What the tipping analysis can support

- The reported paired discordances reproduce on the original definition. Legacy has 71 baseline-only and 53 candidate-only tips in **496** common non-abstained requests (exact two-sided p = 0.1265). Abs has 72 and 44 in **491** (p = 0.0118). Restricting to 46 and 52 mm heights gives 30/16 and 36/13 respectively. The p = 0.0118 refers to **all heights under abs**. The ≤52 mm abs result is p = 0.0014. These request-level tests are descriptive. A separate layout bootstrap over the paired tip-rate difference gives about −10.2 to −1.4 pp for abs and −8.1 to +0.8 for legacy.
- **Small measurement issue.** `analyze_q30i.py:mech` scans all 600 trace samples, including samples after `alive` goes false. I repeated the >30° before first 3 cm lift calculation with the alive mask. Counts change from 137/118 to 137/116 (legacy) and 134/107 to 133/106 (abs), in v17b/V19c order. The matched abs discordance stays 72/44. Legacy becomes 72/52. For future mechanism diagnostics truncate at first termination, retain the terminal sample and apply the same mask to reach and lift. No change to the original report or primary score.
- A 70 mm tall cylinder in Isaac is also **46 mm in diameter**. Height, width and aspect ratio are coupled by `_SIZES`. Under abs, these cylinders tipped early in 37/60 and 37/61 traced requests. On the common subset, 9 tipped only under each policy. That supports a persistent difficulty. It does not establish that height alone causes it. The associated keep rates after vs without tipping are also affected by size, difficulty and policy. Comparing the no-tip subsets conditions on an outcome that the intervention changes.
- The tall cylinder is the **largest single failing group**, accounting for **141/465 (30.3%)** of all v17b abs failed requests and 133/461 (28.9%) for V19c abs. Saying it causes most failed requests overstates its share. For v17b abs it is kept only 51/192 times. Of its 141 failures, 92 had a successful partner. Fixing every one of those with all other behavior unchanged would add at most 92/768 = 12.0 pp on these layouts. That is a ceiling. On repeat 0 alone, 23 of the 34 failed v17b abs tall-cylinder requests with an early tip had a successful partner.
- For the 92 partner-kept failures, the following ordered attribution gives 2 placed then fell, 18 placed then lost without a fall, 4 other falls, 8 abstentions, 5 wrong first lifts, 20 lifted but never placed, 30 reached without lifting, and 5 remaining. This includes all repeats. The first matching category wins. Tipping can overlap several stages. It is not an extra additive category.

##### Recommended next move · Two diagnostic questions before additional training

**1. Diagnose the late falls first for V19c.** Use the existing traces and both frozen policies. Align command and encoder trajectories to the first successful placement for offline diagnosis. Inspect the first two seconds after placement and the last two seconds before loss separately. Compare the same instruction and layout where the other arm stayed upright. Check pelvis tilt and translation for scoring, and compare the available IMU, waist and arm encoders, last commands, gripper reopening, detection age and re-approach. Separate a sustained lean from oscillation, repeated motion toward a stationary object and external disturbance. The 12-second episode must still run in full. Ending at first success would conceal the failure.

If the traces indicate a reproducible instability, the first intervention to test is a smooth return to a stable posture after withdrawal on **both** frozen experts. Trigger only from a persistent sequence of robot-observable evidence such as open-finger encoders, hand withdrawal from encoder FK, stable camera target near the plate when visible and IMU/waist motion. Require actual delivered observations. No simulator success flag, true object or plate state, contacts, hidden target index, true tilt, episode termination or known time of success may control the transition. First replay the proposed trigger offline and count premature transitions during a grasp, missed detections and false activations on unsuccessful approaches. Reject a trigger that interrupts manipulation. A live simulation comparison must use identical horizons, fresh layouts, both kept, strict, total falls and the joint rate of success followed by a fall. The joint rate alone can improve by placing fewer objects. Keep the existing guardrails. No intervention was implemented here.

**2. Diagnose tall-cylinder acquisition for the reference system.** I support the proposed MuJoCo measurement with a change in design. Start with **both v17b and V19c**, and score matched upright 46 mm diameter × 70 mm cylinders, with a second size such as 54 × 58 mm as a control. Separate height and diameter in a small crossed geometry test if feasible. Include a block control. Use one stationary target and one plate with no object push, induced slip or external shove in either simulator for the first comparison. Match nominal mass, object dimensions, table and plate, starting pose, reach distance, side, command rate, hand limits, observed noise and camera delivery settings. Document the remaining differences. Include a single-target Isaac control before comparing with the original crowded edge scenes. The latter also add a selector, waist motion, distractors and occlusion.

- The original MuJoCo v17world draws dimensions continuously, includes lying cylinders, pushes and carry slips, and reports success-ever. Isaac evaluates two instructed objects at fixed sizes with a final success check. The grasp and release tests also differ. A single marginal tip rate in the stock MuJoCo world cannot isolate a friction or solver problem.
- Prespecify the same offline early-tip definition in both engines, at first >30° of tilt before a 3 cm centre rise while alive. Score upright spawns separately. Also report angle change at 5°, first touch relative to object height, hand approach and closure timing, lift, displacement, success-ever and final success. Keep failed reaches in the denominators and report touch-conditioned diagnostics separately. Evaluate the original controllers before tuning any physics.
- If the estimates or commanded trajectories diverge **before contact**, examine the sensor, placement distribution and handoff. If they agree until contact and tipping diverges, test contact geometry, timing, friction and compliance one factor at a time. If both engines fail similarly on the same geometry, prioritize grasp acquisition directly. If only crowded scenes fail, investigate the approach and occlusion. These are falsifiable branches. No engine is treated as ground truth for physical transfer.

**Checkpoint retention.** Keep the final V19a, V19b and V19d checkpoints, configuration files and reports for now. All training checkpoints in those three directories together occupy about 75 MiB. The final checkpoints are hashed in earlier screen manifests and V19d is the matched continuation control. If quota pressure returns, intermediate saves are lower priority than final checkpoints. Verify a restorable copy and its hash before removing a final comparison model. No files were deleted. No running sessions or GPU evaluations were started by this review.


<a id="step31a"></a>

#### Step 31A · Why the robot falls after a successful placement (Claude, Dec 17; offline diagnosis, then a MuJoCo probe)

Done after the reviewer's [Phase 4 review](#step30-p4-review). Scripts: `scripts/vla/q24/fall_diag_q31a.py` (time-aligned posture tables), `scripts/vla/q24/fall_posture_q31a.py` (posture vs fall across all placed episodes). Both are offline; simulator state is used for scoring only. Data: the 32 repeat-0 q30i traces. Body centroid = unweighted mean of the 44 body positions, relative to the midpoint of the two ankle roll links, in the pelvis heading frame. It is a rough proxy for the centre of mass, not the mass-weighted COM.

**What happens (V19c abs, 15 late falls vs 356 kept, median 6.0 s from placement to fall):**
- **The robot falls backward.** At the end the pelvis is 31 cm behind the feet midpoint, tilt 30°.
- **The policy commands the posture.** Encoders track the commands closely. After placing, it raises the arm far up and back (shoulder pitch from −0.3 to −2.4…−2.8 rad, elbow to −1.1) and leans the waist back (pitch −0.4 to −0.5 rad). Kept episodes settle at about −0.19 rad waist pitch with the wrist 9 cm in front of the pelvis; in late falls the wrist ends 3 cm behind it in the last 2 s.
- **The body centroid moves from about +9 cm in front of the feet to −5…−9 cm behind them.** Tilt then grows slowly: about 1.4° at placement, 6.7° on average in the last 2 s, then the fall.
- **Little foot motion was recorded beforehand** (about 0.3 cm in the last 2 s). The camera estimate was usually valid. The backward motion is clear in the posture proxy. See the [independent review](#step31a-review) on intermittent tracking and the distinction between this proxy and the true support margin.

**Posture predicts the falls** (lowest centroid after placement, excluding the last 0.5 s of a fall):

| arm | placed | late falls | episodes < −4 cm (fell) | < −6 cm (fell) | median lowest centroid kept / fell |
|---|---|---|---|---|---|
| v17b legacy | 390 | 3 | 45 (3) | 11 (3) | −0.1 / −8.7 cm |
| V19c legacy | 389 | 11 | 84 (11) | 23 (11) | −1.6 / −8.4 cm |
| v17b abs | 395 | 4 | 41 (2) | 16 (2) | −0.6 / −1.5 cm |
| V19c abs | 401 | 15 | 79 (15) | 25 (15) | −1.5 / −8.2 cm |

- Every V19c late fall had a lowest centroid below −4 cm. About half of the episodes that went below −6 cm fell (48% legacy, 60% abs).
- V19c spends about twice as many episodes in the backward posture. Its waist leans further back (median lowest pitch command −0.30 vs −0.25 rad) and its shoulder goes higher (−2.30 vs −2.18 rad).
- Two of v17b's abs late falls are a different type. They are tall cylinders, the wrist is still forward and the grasp point is 2 cm from the object (re-grasping), with the fall 2–3 s after placement.

**Hypotheses this leaves:**
1. V19c's after-placement pose is shifted backward in both simulators, but MuJoCo tolerates it (a balance-margin gap: foot contact geometry, heel, leg PD), or
2. the backward pose appears only in Isaac.

V19c falls less than v17b in MuJoCo (1.6 vs 2.6% in the screen), so one of the two must hold. **The MuJoCo probe** `scripts/dev/post_place_mj.py` records the same quantities on the same 44 bodies. Setup: v17 world, static (pusher level 0), no slip, 4 seeds × 256 per policy, tmux `pp_q31a`, output `output/dev/q31a/`. A smoke test (32 environments) gave V19c a median lowest centroid of +0.4 cm in MuJoCo, against −1.5 cm in Isaac.

**MuJoCo probe result** (`scripts/dev/post_place_mj.py`, summary `scripts/dev/post_place_mj_summary.py`; v17 world static, no slip, 4 seeds × 256 per policy):

| policy | placed | late falls | median lowest centroid | < 0 cm | < −2 cm | < −4 cm | < −6 cm (fell) |
|---|---|---|---|---|---|---|---|
| v17b | 560 | 1 | +0.85 cm | 31.6% | 7.9% | 2.3% | 0.2% (1) |
| V19c | 611 | 9 | −0.08 cm | 52.2% | 16.9% | 3.3% | 1.5% (8) |
| V19d (no topple) | 518 | 5 | +0.15 cm | 46.7% | 12.2% | 2.7% | 1.4% (3) |

- **Both continuations shift the after-placement posture backward in MuJoCo too**, and both have more late falls than v17b (9 and 5 vs 1). Continued training is a plausible contributor. The existing reward includes a pelvis-tilt penalty. There is no explicit support-margin term. The relative contribution of each training change remains uncertain.
- **The lean occurs more often in the tested Isaac scenes.** V19c falls in 8 of 9 MuJoCo episodes below −6 cm. In Isaac abs, 19.7% of V19c placements went below −4 cm vs 3.3% in MuJoCo. The setups differ in more than engine. The original MuJoCo screen reported falls overall and did not separate post-placement falls.

**Offline replay of a robot-side task-done trigger** (`scripts/vla/q24/done_trigger.py`, replay `scripts/vla/q24/rest_trigger_q31a.py`, unit tests `test_done_trigger.py`, 4/4 pass). It fires when all three conditions hold for 0.5 s: the camera saw the object carried (estimate rose > 4 cm); fresh camera estimates put it on the plate (xy < 5 cm, z −2…+10 cm); and the encoder-FK grasp site is > 10 cm from the object estimate. On the q30i repeat-0 traces:

| arm | successful | fired | missed | latency p50 / p90 | before true success | fired, never successful (object truly off the plate) | late falls fired before posture onset (lead p50) |
|---|---|---|---|---|---|---|---|
| v17b legacy | 390 | 378 | 12 | 0.56 / 1.59 s | 9 | 38 (20) | 3 of 3 (2.8 s) |
| V19c legacy | 389 | 378 | 11 | 0.56 / 1.02 s | 3 | 43 (22) | 11 of 11 (2.9 s) |
| v17b abs | 395 | 380 | 15 | 0.56 / 1.37 s | 5 | 38 (24) | 3 of 4 (2.4 s) |
| V19c abs | 401 | 388 | 13 | 0.56 / 0.92 s | 6 | 38 (19) | 14 of 15 (2.8 s) |

- **Original q30i replay.** For the 23 firings before true success, the hand was already 12–41 cm away and did not come back within 5 cm before success on those unmodified trajectories. Replay alone cannot measure the effect of applying the hold.
- Firings in never-successful episodes cannot cost a success the baseline had.
- The recorded body centroid at firing had median +8 cm and never went below −2 cm at that instant. Waist pitch command was about −0.04 rad. These observations motivated the live hold test. Disturbance tolerance remains to be measured.

**Intervention implemented (opt-in, default path unchanged).** `scene_look.py --done_hold`: after the trigger fires, the arm, waist and hand commands it fired on are held for the rest of the episode. The policy is still queried, and its output is ignored. The full 12 s horizon is kept. Smoke run (V19c, seed 10491, 64 environments): fired in 49 of 52 successful placements (median 0.54 s after true success), 4 times in never-successful episodes, 0 falls, commands unchanged after firing (max change exactly 0). `docs/DESIGN.md` has a new row for this controller component; its inputs are the existing actor observation plus fixed FK calibration.

<a id="step31a-live"></a>

##### Step 31A live test (protocol written before any result)

- **Design.** `scripts/vla/q24/run_q31a.sh` writes into `output/vla/q31a/`; analysis `scripts/vla/q24/analyze_q31a.py`, dry-run on renamed Phase 4 files. Configuration as Phase 4 with the reference look_raise_abs controller, fresh seeds 11100–11107 (never used), 3 repeats, 64 environments. Arms: {v17b, V19c} × {no hold, hold}, 96 runs. Traces on repeat 0 with `--diag_quat --diag_bodies`. GPU balancing as Phase 4.
- **H1, primary (reference system):** v17b + hold − v17b, both kept. ADOPT the hold if the point ≥ 0, the CI lower bound > −5 pp (the C1 rule), total falls do not rise (point ≤ 0) and the protocol checks pass. Expected gain small (v17b loses only about 0.7% of requests to late falls); the main purpose is to show the hold costs nothing.
- **H2, secondary:** V19c + hold − V19c, both kept. Descriptive.
- **H3, decision-relevant:** V19c + hold − v17b + hold, both kept. V19c becomes eligible again for the robustness checks only if the CI lower bound > 0 and the Phase 4 guards hold (both strict lower > −5 pp, falls ≤ +2 pp, pre-handoff > 1 cm ≤ +2 pp). Otherwise V19c stays rejected.
- **M, all repeats:** placed ever, kept, placed then lost with and without a fall, falls with and without a prior success, trigger firings (placed and never placed), latency.
- **No training.** No change to the actor or its inputs. No promotion from this run alone: an adopted hold still needs the noise, lighting and perturbation checks with the full system.

<a id="step31a-results"></a>

##### Step 31A live test results · hold ADOPTED; V19c still not better (Claude, Dec 17 ~15:35)

The queue ran 11:54–15:26: 96 runs, none failed, all four arms passed the protocol checks. Report: `output/vla/q31a/report.md`. Seeds 11100–11107 are easier than Phase 4's: v17b without the hold kept both in 53.6% here vs 49.7% there.

| arm (look_raise_abs) | both kept | both strict | kept | fell | placed ever | kept at end | placed, then lost with a fall | placed, then lost without a fall |
|---|---|---|---|---|---|---|---|---|
| v17b | 53.6% | 51.4% | 73.2% | 1.0% | 1223 | 1125 | 10 | 88 |
| **v17b + hold** | **55.2%** | 53.4% | 73.2% | **0.4%** | 1195 | 1125 | **1** | 69 |
| V19c | 52.9% | 49.2% | 70.8% | 3.0% | 1212 | 1087 | 41 | 84 |
| V19c + hold | 55.5% | 51.2% | 73.0% | 0.4% | 1200 | 1122 | **0** | 78 |

- **H1 (primary): ADOPT the hold.** v17b + hold − v17b both kept **+1.6 [−2.3, +5.3]** pp, both strict +2.0 [−2.1, +6.0], falls **−0.6 [−1.2, −0.1]**. Paired layouts 66 better / 53 worse. All four adoption conditions met. New reference system: v17b `model_5400` + look_raise_abs + `--done_hold`.
- **H2:** V19c + hold − V19c both kept +2.6 [−0.9, +6.1], kept +2.3 [−0.1, +4.7], falls −2.6 [−3.8, −1.5]. The hold removes all 41 of V19c's late falls.
- **H3: V19c stays rejected.** V19c + hold − v17b + hold both kept **+0.3 [−4.6, +4.9]**. The both-strict guard is violated (lower bound −7.2 pp). Neither superiority nor equivalence is established.
- **Raw trigger records.** The logs contain firings for 1147 of 1195 (v17b) and 1166 of 1200 (V19c) placements, a median 0.56 s after true success, plus 119 and 129 requests that never became a true success. The [review below](#step31a-review) identifies post-termination firings and cases without target lift.
- **Cost check.** Placed-ever drops by 28 (v17b) and 12 (V19c) with the hold. Kept-at-end is equal or higher (1125 = 1125, 1087 → 1122). Lost without a fall also drops (88 → 69 for v17b). Which specific recoveries the hold prevented remains open.
- **Sensor boundary:** the hold uses the actor observation (camera estimates, encoders through fixed FK calibration) and the robot's own commands. It is in `docs/DESIGN.md`. No actor change and no training.
- **Not done yet (promotion criteria):** noise, lighting and physical-perturbation checks of the full system with the hold. Step 31B (tall-cylinder acquisition across simulators) is next per the reviewer's plan.

<a id="step31a-review"></a>

##### Independent review of Step 31A · Dec 17, 2026

**Decision.** Adopt the hold for the simulation reference under the rule written before the runs. Keep v17b 5400 + `look_raise_abs` + `--done_hold`. V19c remains a rejected comparison policy. The strongest claim is that holding the robot's commands after a sensor-based completion estimate reduced late falls in these trials while preserving the observed v17b request success count. A gain in task success, zero cost, perfect completion detection and robustness to new conditions remain unproven.

**Order of work.** Run a bounded test of the hold under sensor, lighting and physical changes first. Then run the matched 31B tall-cylinder acquisition study with fixed references. Prepare 31B in parallel if useful. Keep the work simulation-only. This is a review and a proposed plan. No new rollout, training, policy change, threshold change or deletion was made.

###### What I checked

I reproduced `output/vla/q31a/report.md` exactly with the report write intercepted in memory. All 96 jobs completed. All nonempty provenance hashes matched. I checked the raw JSONs independently, including 64 requests per run, same objects, positions, plates and instructions across arms and repeats, the adjacent instruction swap, correct exports, learned selection, raised arm, abs rule, q28 timing, noise, hand rate limit, hold parameters, no early drive and no stale release. I reran the four synthetic trigger tests, replayed the actual trigger on all 32 repeat-0 q31a traces and separately checked the original q30i replay and the MuJoCo probe summary.

| Comparison | Both kept, out of 768 pair outcomes | Both strict | Total falls, out of 1,536 requests | Placement lost with a fall |
|---|---|---|---|---|
| v17b, no hold → hold | 412 → 424 | 395 → 410 | 15 → 6 | 10 → 1 |
| V19c, no hold → hold | 406 → 426 | 378 → 393 | 46 → 6 | 41 → 0 |
| Held v17b → held V19c | 424 → 426 | 410 → 393 | 6 → 6 | 1 → 0 |

- The paired experimental unit is the layout. There are 256 layouts, two requests each and three repeated rollouts. H1 passes all four conditions. Both kept improved by 1.56 pp with a registered 95% interval of −2.3 to +5.3 pp, the fall point estimate decreased, and protocol checks passed. The interval excludes a loss as large as the prespecified 5 pp margin. It includes a smaller loss. H1 was an adoption rule and did not require a statistically significant gain.
- Under v17b, kept requests were **1,125/1,536 in both arms**. Out of 768 pair outcomes, the numbers with zero, one and two successes changed from **55 / 301 / 412** to **67 / 277 / 424**. The increase of 12 double successes came with 12 more double failures. Pair completion and single-request reliability answer different questions. Neither distribution dominates on every measure.
- V19c is a useful stress case. It gained 35 kept requests with the hold and recorded no late falls. It still fell six times without a prior placement. H3 compared two held policies. Its +0.26 pp estimate has a lower bound below zero, and the strict lower bound of −7.2 pp misses the −5 pp guard. There is no reason to switch. A failed guard does not establish that the policies are equal or that the true strict loss exceeds five points.
- With v17b the fall reduction is concentrated after placement. Falls without prior placement were 5 → 5. The late-fall count was lower on seven seed totals and unchanged on one. As a sensitivity check, sum the change in fall counts for each layout across both instructions and three repeats. Total falls decreased by one on 14 layouts and increased by one on 5. Late falls decreased by one on 10 and increased by one on 1. Exact two-sided sign tests on these non-tied layouts give p = 0.0636 and 0.0117 respectively. These are exploratory checks for sparse events. They do not replace the registered bootstrap or change the decision.
- For v17b, placements ever were 1,223 → 1,195 and subsequent losses 98 → 70. This explains the arithmetic of equal final success. It does **not** identify which outcomes the hold caused. At the same seed, repeat and request index, 138 placed only without the hold and 110 only with it. Of the 138, **116 were kept in the no-hold run**. Thus “the policy usually lost those placements again anyway” is unsupported. My paired layout bootstrap for success-ever is −1.82 pp [−4.04, +0.39], 10,000 resamples, RNG seed 0. The independent physical rollouts can diverge before any hold. Missing corrective nudges are a hypothesis.

###### Trigger audit and a logging issue

`done_trigger.py` reads actor observation indices 0–16 and 50–59, fixed joint defaults and an encoder FK chain. A single valid rise above 40 mm relative to the **first valid object estimate in the pelvis frame** permanently arms the detector. It then requires 25 consecutive policy ticks with valid object and plate estimates younger than 0.30 s, estimated horizontal separation <50 mm, object-minus-plate z between −20 and +100 mm, and FK grasp-site distance >100 mm from the object. These are 25 control updates, not necessarily 25 independent images. Tracker age is elapsed time since accepting a detection. The rise is a proxy for carry. It cannot certify that the correct target was lifted.

The live controller latches the current arm and waist targets and gripper command. It continues querying the actor and simulating the entire 12 s. It does not freeze physics. It reads no simulator success flag, true object pose, contact state, target label, termination mask or time of success. All uses of those quantities in this review are retrospective scoring. I replayed `DoneTrigger.update` on CPU from the recorded 63-value observations with the deployment defaults and recovered every logged firing step, including non-firings, for both held arms on repeat 0. The maximum change in any recorded command after a firing was exactly zero.

**Scoring correction.** Environments continue stepping after a fall or drop has ended scoring. `scene_look.py` logs the raw `done_step` and `analyze_q31a.py` counts every nonnegative value. Unlike the earlier offline replay, it does not exclude trigger firings after scoring ended. Of 416 v17b and 436 V19c repeat-0 firings, 5 and 3 occurred after termination, all following a drop. One per arm had already recorded a placement. That leaves **411 and 433 live firings**, including **36 and 45** in never-successful requests. These corrections apply only to repeat 0, the only repeat with full traces. The registered outcomes and adoption result are unaffected. In future record the first termination tick separately and use it to censor trigger diagnostics offline. Never feed an alive flag into the hold controller.

| All repeats | v17b hold | V19c hold |
|---|---|---|
| Raw trigger records | 1,266 | 1,295 |
| Trigger recorded, never scored a placement | 119 | 129 |
| Of those, neither a fall nor a drop ended scoring | 104 | 122 |
| Of those still live, target never met the evaluator's carry/lift criterion | 79 | 90 |
| Of those still live, first lifted object was wrong | 21 | 24 |

The last two rows overlap. The evaluator's lift criterion is a target rise >3 cm with the grasp point within 6 cm. It differs from the trigger's camera-only rise test. The gap cannot be explained solely by an object narrowly missing the plate centre. Some firings may still be useful, for example when the alternative is a late fall, but **a hold is a command decision, not a declaration of task success**. A latch that never releases also cannot recover from an error by itself.

- As a diagnostic on repeat 0, I transformed the camera estimate seen at the firing tick to the world frame using the preceding post-step pelvis pose. Among the 36 live v17b firings with no successful placement, 10 estimates were within 5 cm of the other object and over 8 cm from the requested object. The corresponding V19c count was 11/45. None of the live firings in kept trials met that condition (0/364 and 0/372). This is evidence to inspect identity and tracking. It cannot distinguish an initial wrong choice from a later switch, or prove that holding caused failure.
- The one remaining late fall with v17b hold was `v17b_h_11107_r0`, environment 59, a 46 × 70 mm green cylinder. First placement occurred at 4.10 s. The hold never fired. Valid estimated z rose from 51.91 mm to a maximum of 91.18 mm, a **39.27 mm rise**. The arming criterion was missed by 0.73 mm. Do not tune a threshold to this one example. The premature-firing cases pull in the opposite direction.
- Replaying the same detector without applying it to repeat-0 **no-hold** trajectories found 7 live v17b and 10 V19c firings before eventual first placement. In one case per policy the hand subsequently came within 5 cm of the target before first success. A need for correction is plausible. This replay cannot predict the outcome after a hypothetical command change.
- I also tested a simple filter offline at the original firing time. Requiring at least three distinct accepted object updates above the 4 cm rise would still allow 28/36 never-successful v17b no-hold replay firings and would exclude 9/365 firings in eventually kept trials. This is a retrospective count, with no simulation of later firing. There is insufficient evidence to change the live rule. If revisiting it, start with continuous target identity and consistent object motion relative to the plate rather than another height threshold.

Reproduce the live counts from Denver's project root with `.venv/bin/python -B`. Only the scoring code below uses the alive mask.

```python
import json
from pathlib import Path
import numpy as np
from collections import Counter

root = Path("output/vla/q31a")
for arm in ("v17b_h", "v19c_h"):
    c = Counter()
    for seed in range(11100, 11108):
        for r in range(3):
            f = root / f"{arm}_{seed}_r{r}"
            episodes = json.loads(f.with_suffix(".json").read_text())["episodes"]
            if r == 0:
                with np.load(str(f) + "_trace.npz") as z:
                    alive, cmd = z["alive"], z["cmd"]
            for i, e in enumerate(episodes):
                step = e["done_step"]
                if step < 0:
                    continue
                c["logged"] += 1
                if not e["placed_ever"]:
                    c["never"] += 1
                    if not e["fell"] and not e["dropped"]:
                        c["never_live_to_end"] += 1
                        c["also_no_lift"] += int(not e["lifted"])
                        c["wrong_first"] += int(e["first_lifted"] not in (-1, e["target"]))
                if r == 0:
                    assert (cmd[step:, i] == cmd[step, i]).all()
                    if not alive[step, i]:
                        c["after_end"] += 1
                        continue
                    c["live"] += 1
                    c["live_never"] += int(not e["placed_ever"])
    print(arm, c)
```

###### Corrections to the Phase 4 replay and balance diagnosis

- For the original q30i repeat-0 traces, the table sums to **31/33** late falls with firing before the −4 cm centroid crossing (3/3, 11/11, 3/4, 14/15). The circulated 28/29 does not match these files. The script tests the first crossing up to the final live sample. The separate posture table excludes the last 0.5 s. A firing before the −4 cm crossing need not precede the very start of leaning.
- For V19c abs, all 15 late falls showed a pre-fall centroid below −4 cm. The object estimate was valid on average for 96.7% of the ticks from placement through that first crossing, with 10/15 traces continuously valid during the interval and 13/15 valid at the crossing. Thus sustained visible tracking is common, while intermittent camera loss still occurs. The 44-body unweighted mean relative to ankle-link midpoints is a posture proxy. It cannot certify a true centre-of-mass support margin or establish that a pose is safe under perturbation.
- The MuJoCo summary reproduces 1/560, 9/611 and 5/518 late falls among placements for v17b, V19c and V19d. Both continued runs shifted backward. That makes extra PPO updates a plausible contributor. A single training realization per condition cannot establish the fraction caused by continued training. The static MuJoCo probe and crowded Isaac task also differ in scene and controller. A difference between them cannot be attributed entirely to the physics engine.
- The saved V19c config and `src/g1pp/tasks/pick_place/env_cfg.py` already contain a continuous **pelvis_tilt** penalty of −30, joint and action regularization and a termination penalty. The missing objective is a direct support-margin or post-withdrawal posture term. If future training resumes, first quantify the current reward components during the drift. A balance-margin experiment would need a mass-weighted centre of mass and plausible support contacts for training-only scoring, plus matched controls over multiple training seeds. Do not use the unweighted centroid as a real-time stability signal. No simulator state belongs in the actor or hold.

###### Next experiment proposal for review, not yet registered or launched

1. **Run the focused robustness comparison first.** The new reference changes when the robot stops responding to sensor updates. A fragile latch could conceal a failed grasp or prevent recovery. Keep v17b and the current abs controller fixed, compare hold on/off, same layout draws and instructions, 12 s horizon, balanced GPU and arm order. Use fresher seeds than 11100–11107. Existing 31A already used `--noise`. Test a different camera delay/dropout profile, changed lighting and one physical change such as arm tracking lag or object friction separately. Log actual settings and confirm that they affect the **expert** observation path. A VLA-only image option would not exercise this controller.
2. **Measure benefits and costs together.** Retain both kept as primary, both strict, total and late falls, loss without a fall, ever placed, wrong first lift and disturbance. Add live firing without target lift, live firing before expert drive, firing followed by no placement, time to firing, and recovery after a plausible temporary tracking error. Use every repeat's termination timestamp. Pair at the layout level, stratify tall cylinders in advance and report counts for rare falls. Freeze the conditions and margins before testing. I suggest reusing H1's −5 pp lower-bound margin, with the existing strict and fall safeguards, and reporting every stress separately. A sparse zero-fall condition alone cannot demonstrate robustness. Stop for diagnosis if the hold repeatedly locks the wrong track, sacrifices recovery or breaches a guard. Do not average a regression away across stresses.
3. **Proceed to 31B without another PPO sweep.** With the adopted hold, the 46 × 70 mm cylinder is kept in only 72/192 v17b requests. Of its 120 failures, 76 have a successful partner. Even the theoretical ceiling from repairing those requests alone is 76/768 = 9.9 pp on these layouts. No-hold v17b kept 81/192. The observed nine-request difference merits a prespecified check, especially given the trigger behavior. It is not proof of harm. Use matched single-object, static, upright 46 × 70 and 54 × 58 mm cylinders plus a block control in both engines, with v17b and V19c. Cross diameter and height if resources permit. Keep scoring pre-lift tilt with the alive mask. Report initial camera estimate, approach, first contact, closure, lift, carry and placement separately. Verify whether the hold ever fires before actual acquisition using offline labels only. Compare the same hold setting within each engine comparison. Preserve the previous [matched diagnostic design](#step30-p4-review).
4. **Longer term.** The hold is currently a terminal behavior for one instruction in a fixed simulation episode. Any sequential-task extension needs a robot-observable reset or recovery protocol and a separate evaluation of holding under disturbance. It must not depend on simulator success, object truth, contact labels or the episode horizon.

<a id="step31a2"></a>

#### Step 31A2 · Robustness of the task-done hold (Claude, Dec 17, launched 16:39; protocol written before any result)

Requested after the reviewer's [31A review](#step31a-review): first the robustness of the adopted hold, then 31B. The user asked to run this, report, and then wait.

**Stress flags.** New opt-in `scene_look.py` flags (default path unchanged). Each acts on the expert's own observation or physics path, and random draws come from their own generator (seed + 7101), so scene draws are identical across arms:
- `--cam_lat_extra K`: K policy steps added to the expert RGB-D delivery latency (spec range 1–4 → 4–7 steps).
- `--cam_drop P`: each captured expert frame lost with probability P.
- `--occlude S`: one window of S seconds per episode (start uniform 2–10 s) in which the object detection is invalid; the plate is still seen.
- `--arm_kp_scale S`: arm and waist stiffness × S (damping × √S) in simulation only; the policy and spec are unchanged.
- Lighting uses the existing `--light` (dome intensity; default 500).

Every stressed or hold run now records `term_step` (first fall or drop) and the actual stress settings. Firings after termination are censored offline, as the reviewer asked. The hold never reads it.

**Smoke test** (all flags together, seed 10491, 64 environments):
- In the occlusion window the expert's object estimate was valid 1% of the time, against 87% just before.
- The latency range was recorded as 4–7 steps.
- The hold fired 48 times, with 0 falls.

**Design.** `scripts/vla/q24/run_q31a2.sh` writes into `output/vla/q31a2/`; analysis `scripts/vla/q24/analyze_q31a2.py`, dry-run on relabelled 31A files.
- Reference system v17b + look_raise_abs, `--noise` in every arm, fresh seeds 11200–11207 (never used), 2 repeats.
- Arms: stress {cam: latency +3 and frame drop 0.2; light: 250; phys: arm kp × 0.7; occl: 1.0 s} × hold {off, on}. 128 runs.
- Traces on repeat 0 (`--diag_quat --diag_bodies`). Each (seed, repeat) cell runs on one GPU with the arm order rotated.

**Decision rule per stress, hold − no hold.** PASS if all four hold:
- both kept CI lower bound > −5 pp;
- both strict CI lower bound > −5 pp;
- falls difference point ≤ +2 pp;
- the protocol checks pass (no early drive, no stale release, abs rule, v17b, hold as configured, recorded stress settings match).

The hold counts as robust only if every stress passes; no averaging across stresses. Stop for diagnosis if live wrong-track holds or holds before any expert drive recur.

**Reported alongside (descriptive):**
- placed ever, kept, placed then lost with and without a fall, falls without a prior placement;
- live firings, live firings in never-placed requests and those whose target was never lifted;
- firings before the first expert drive, latency, placed without a live firing;
- wrong-track holds (repeat 0, camera estimate at firing within 5 cm of a non-target object and over 8 cm from the target);
- tall-cylinder kept counts;
- occlusion windows before vs after the first true success.

No training, no threshold change, no promotion.

<a id="step31a2-results"></a>

##### Step 31A2 results · the hold passes all four stresses (Claude, Dec 17 ~21:35)

The queue ran 16:39–21:27: 128 runs, none failed, all eight arms passed the protocol checks. Report: `output/vla/q31a2/report.md`.

| stress (hold − no hold) | both kept | both strict | falls | kept | verdict |
|---|---|---|---|---|---|
| camera: latency +3 steps, 20% frame drop | 47.3 → 50.0%: +2.7 [−1.8, +7.2] | +2.0 [−2.5, +6.4] | −0.6 [−1.2, −0.1] | +1.4 | PASS |
| light 250 | 54.7 → 56.1%: +1.4 [−3.1, +5.9] | +0.4 [−4.1, +4.9] | −0.7 [−1.4, −0.1] | +2.3 | PASS |
| arm kp × 0.7 | 44.1 → 48.0%: +3.9 [+0.0, +7.8] | +4.1 [+0.2, +8.2] | −1.6 [−2.6, −0.5] | +2.6 [+0.2, +5.1] | PASS |
| occlusion 1 s | 50.2 → 53.1%: +2.9 [−2.0, +7.8] | +2.7 [−2.0, +7.6] | +0.1 [−0.2, +0.5] | +2.2 | PASS |

- **Late falls** after placement went from 6 → 0, 6 → 0, 17 → 0 and 1 → 0. The arm and waist tracking condition had the largest observed reduction.
- **All four both-kept estimates favour the hold.** The paired layout counts were 57/45, 54/48, 48/35 and 57/46. Each interval includes zero, including the exact zero lower endpoint for softer tracking.
- **No hold fired before the first expert drive** in any stress.
- **Wrong-track holds recur at a low rate.** On repeat 0, 5, 4, 9 and 7 live firings had the camera estimate near another object and far from the target. Of these 25 requests, 24 never placed and one placed then lost the object. None finished successfully. The registered stop for diagnosis applies independently of the four PASS verdicts. See the [Dec 18 correction and diagnosis](#step31a2-review).
- **Live firings in never-placed requests:** 45, 61, 80 and 50. Of those, the target was never lifted in 24, 49, 66 and 35.
- **Camera stress delays and misses more holds.** Latency p90 is 1.96 s (others 1.3–1.6 s), and 59 placements had no live firing (others 19–46). Placed then lost without a fall rose 72 → 85 there. It fell or stayed flat under the other stresses.
- **Occlusion before the first success** (or never placed) yielded 74/322 kept without the hold vs 80/314 with it. These groups depend on eventual outcomes and overlap on only 225 requests. Recovery remains unresolved.
- **Tall cylinder (46 × 70 mm) kept** went from 44 → 45, 50 → 49, 36 → 39 and 50 → 53 of 128. These differences are small. Equivalence has not been established.

**Reading, corrected Dec 18.** Under each stress the hold passed the registered performance margins and there were fewer observed late falls. This experiment compared hold off vs on within each stress. It did not include a matched unstressed condition. The [independent review](#step31a2-review) documents the corrected mismatch count and offline diagnosis. Nothing launched after this run.

<a id="step31a2-review"></a>

##### Independent review of Step 31A2 · Dec 18, 2026

**Decision.** Keep frozen v17b 5400 + `look_raise_abs` + `--done_hold` as the simulation reference. All four registered comparisons pass. The separate instruction to stop for diagnosis was also triggered. I examined the existing records and replayed the detector offline. No new rollouts, training, changes to the controller, threshold tuning, promotion or deletion. The diagnosis and proposed next decision are below.

**Claim I would present.** On matched noisy edge layouts under four separately applied stresses, the hold met the registered performance margins in each condition. Across the four conditions there were 30 observed falls after placement without the hold and none with it. Other falls remained. Evidence for a general increase in task completion is weaker. We did not measure equal performance between stressed and unstressed environments, combinations of stresses or physical hardware.

###### Verification and statistical interpretation

I checked 128 completed runs, zero failure entries, all 20 recorded file hashes, the frozen export checksums, 128 result JSONs and 64 repeat-0 traces. I reproduced `output/vla/q31a2/report.md` exactly in memory without writing the report. I independently checked both-kept and strict counts, target swaps, instruction and scene identity across arms and repeats, noise, latency range, hold parameters, pre-drive, terminal censoring and stale-release checks. The recorded live rule is `done_step >= 0` and either no termination or a firing strictly before `term_step`. Termination times agreed with the trace alive masks. In every held repeat-0 trace, applying the original detector to the recorded 63-value observations on CPU reproduced all logged firing indices including non-firings. The recorded command vector was constant from each firing onward.

The design used **256 layouts**, each with two instructions and two repeats in each arm. Each arm has 512 pair outcomes and 1,024 request outcomes. There are 8,192 simulated requests, with shared layouts across stresses. Both-kept and strict use the same repeat for both instructions and average repeats before resampling layouts. Counts across stresses describe these runs. They are not independent samples of new scenes.

| Within-stress comparison, no hold → hold | Both kept /512 | Both strict /512 | Falls /1,024 | Falls after placement | Both-kept bootstrap p |
|---|---|---|---|---|---|
| Camera | 242 → 256 | 220 → 230 | 7 → 1 | 6 → 0 | 0.2372 |
| Light | 280 → 287 | 274 → 276 | 11 → 4 | 6 → 0 | 0.5834 |
| Arm and waist tracking | 226 → 246 | 212 → 233 | 21 → 5 | 17 → 0 | 0.0580 |
| Detection gap | 257 → 272 | 244 → 258 | 1 → 2 | 1 → 0 | 0.2508 |

- **Important precision correction.** The unrounded lower endpoint for both kept with softer tracking is exactly **0.00000 pp**. The interval is [0, +7.8125] pp and the estimate is +3.90625 pp. Zero is included. The strict metric has a lower endpoint of +0.1953125 pp (nominal p = 0.0484, one of multiple comparisons). No both-kept interval excludes zero. The test required both lower bounds above −5 pp, a falls point difference ≤ +2 pp and protocol pass. All four passed without a superiority claim. The narrowest strict margin was the light condition, with lower bound −4.10 pp.
- Total falls summed to **40 → 12**. Falls without prior placement summed to **10 → 12**. The observed benefit concerns the phase after reaching success. Holding cannot be claimed to prevent early falls. The 30 baseline late-fall records span 19 distinct seed/request indices. No observed late falls in the hold arms does not imply zero future risk.
- No matched arm used the usual noisy configuration without an extra stress on these seeds. Each comparison estimates the effect of **enabling the hold under that stress**. Earlier 31A used different layouts and three repeats. Avoid statements about an unchanged absolute success rate or about a particular stress causing the largest loss. In `run_q31a2.sh` each stress pair shares a GPU and the pair order rotates, but the within-pair order is always off then on. Reverse or randomize it in future paired tests.

###### What the stresses actually tested

- The camera condition adds three 20 ms policy ticks, so the configured delivery range is 80–140 ms. The 20% additional frame drop applies on top of existing noise. Mean recorded frame availability was 77.63% on repeat 0 versus 97.01% in the other arms. This checks that the extra drops reached the expert path. The intervention bundles latency and dropout. Their individual effects are unresolved.
- Lighting changes the simulated dome intensity from 500 to 250. It does not cover all illumination or exposure changes. The physical condition scales arm **and waist** stiffness to 0.7 and damping to √0.7, approximately 0.837. It does not isolate stiffness or test changes to object friction or mass.
- The one-second gap makes the expert's **object detection invalid** while plate detection remains available. It does not render a physical occluder, remove the plate or necessarily mask the selector's image. I checked that object detections were indeed suppressed during the gap. This is a useful tracking test, with a narrower interpretation than obstructing the entire camera.
- The previous 74/322 vs 80/314 comparison groups requests by the first success of the policy being evaluated. Only **225** request-repeat indices are in both “before success or never” groups. The groups include requests that never placed. With the hold on, 671 of 1,024 requests had a live firing before the scheduled gap, 64 requests had already terminated at gap start and 4 satisfied both. Using the logged times, only **293/1,024** were still live and not already held at gap start. The timing subgroup cannot establish recovery after a difficult interruption.
- As a check independent of outcome, the common subset with the gap scheduled from 2 to under 4 s had **184/260 vs 189/260** kept, difference +1.92 pp [−3.57, +7.61] in a separate exploratory layout bootstrap (20,000 draws, RNG seed 42). Even here 94/260 hold runs had already latched. If recovery is the research question, schedule a gap from a shared, robot-observable event such as the first sustained finger closure after expert handover. Score all assigned requests and record actual exposure. Never schedule it from a simulator success flag or true contact.

###### The wrong-object diagnosis required by the rule

**The original wording “all were never placed” is incorrect.** The trace table itself was correct. There were **25 mismatches among 1,651 live hold firings (1.51%)** on repeat 0. None finished successfully. **24** never placed. One placed successfully and subsequently lost the placement. This is `phys_h_11202_r0`, environment 26, requested blue cylinder. First successful placement was at 4.40 s. The hold fired at step 476 (9.52 s), over five seconds later. The recorded first lift was the requested object. The initial and final associations differ.

I used the registered distance test at the first expert drive and again at firing. “Other” means the estimate was <5 cm from the other object and >8 cm from the instructed target. For a positive “target” classification I reversed the test. I used the most recent pre-action pelvis and object positions at both instants because the observation precedes physics in `scene_look.py`. The original analysis uses pelvis at t−1 but objects at t. The aligned calculation preserves the same per-stress counts. Distances use simulator poses **only for offline scoring**. With latency, a spatial mismatch can include stale estimates and object motion. These labels do not establish which exact detector or tracker operation failed.

| Hold condition, repeat 0 | Live firings | Mismatch at hold | Already near the other object at first drive | Initially near requested target | Other object lifted first |
|---|---|---|---|---|---|
| Camera | 401 | 5 | 4 | 1 | 4 |
| Light | 432 | 4 | 3 | 1 | 3 |
| Softer tracking | 404 | 9 | 7 | 2 | 7 |
| Detection gap | 414 | 7 | 4 | 3 | 6 |
| Total | 1,651 | 25 | 18 | 7 | 20 |

- The 18 early mismatches are concentrated in eight distinct request indices across conditions. All 18 lifted the wrong object first. In 14/18 the requested object was on the right, but **14/18 already had two candidates** in the decision view. Only three of the 18 used a second view. A strategy limited to lone detections would miss many of these failures. Inspect selection and track handover first.
- The other seven were initially near the correct target. All seven requested cylinders. Only two lifted the wrong object first. Investigate track continuity through finger occlusion, motion and reacquisition separately. The median chosen noun-agreement score in these seven was about 0.997, similar to 0.996 among live held successes. Raising the initial confidence threshold alone has little evidential support here.
- All 25 disturbed the other object under the benchmark's movement criterion. A decision at the end cannot undo the initial wrong lift. For matched no-hold stress runs I replayed the detector offline without changing any action. Of **1,631** live would-be firings, **26** met the same wrong-object test. None went on to a first successful placement or finished successfully. The two sets of flagged trajectories need not coincide. This supports investigating upstream errors and gives little evidence that unlatching by itself would help those cases. It cannot prove the hold never prevents recovery.
- Across **both** repeats, there were 3,252 live firings, including 236 requests without any successful placement, of which 174 never satisfied the target-lift scoring criterion. This larger group includes many failure types. Only the spatial check above estimates identity mismatches. The trigger estimates completion and must never serve as ground truth for task success.
- Under camera stress there were **59/803** placements without a live firing. Of these, **40** were lost and **19** kept. Of 744 placements with a live firing, 45 were lost. Only one of the 59 had less than half a second from first success to episode end or termination. An unstable placement may itself prevent confirmation. These counts do not estimate how many losses forcing an earlier hold would rescue. The reported 1.96 s is a **90th percentile among successful placements with a live firing**. It excludes the 59 misses. Do not lower the threshold from this result alone.

**Reproduction of the association split.** On Denver, from the project root, run this read-only snippet using `.venv/bin/python -B`. It expects the recorded two-object 31A2 scenes and the original traces. No simulated label is used at runtime.

```python
from collections import Counter
import json
from pathlib import Path
import numpy as np

def association(tick, i, target, obs, pelvis, quat, objects):
    assert tick > 0
    j = tick - 1
    v = obs[tick, i, 50:53].astype(float)
    q = quat[j, i]
    u = q[1:]
    est = pelvis[j, i] + v + 2 * np.cross(u, q[0] * v + np.cross(u, v))
    d = np.linalg.norm(objects[j, i, :2] - est, axis=1)
    if d[target] > .08 and d[1-target] < .05:
        return "other"
    if d[target] < .05 and d[1-target] > .08:
        return "target"
    return "ambiguous"

counts = Counter()
for f in sorted(Path("output/vla/q31a2").glob("*_h_112*_r0.json")):
    run = json.loads(f.read_text())
    first = run["summary"]["timing_audit"]["first_drive"]
    with np.load(f.with_name(f.stem + "_trace.npz")) as trace:
        arrays = [trace[k] for k in ("obs", "root_w", "root_q", "obj_w")]
    for i, e in enumerate(run["episodes"]):
        t, end = e["done_step"], e["term_step"]
        if t < 0 or 0 <= end <= t:
            continue
        counts["live"] += 1
        args = (i, e["target"], *arrays)
        if association(t, *args) != "other":
            continue
        counts["first " + association(first[i], *args)] += 1
        counts["other lifted first"] += e["first_lifted"] not in (-1, e["target"])
        counts["partner kept"] += run["episodes"][i ^ 1]["success"]
        counts["ever"] += e["placed_ever"]
        counts["kept"] += e["success"]
print(counts)
```

###### Research and feasibility decision

**Keep the reference controller fixed while testing the feasibility of earlier intervention.** The strongest measured system result here is the reduction in late failures with the existing controller. The most useful next decision is whether a sensor-based intervention during acquisition has enough opportunity and appears early enough to improve paired completion. No novelty or publication claim follows from the robustness test.

- Among the 25 wrong-object hold cases, 18 had a kept partner. Even repairing every one of those 18, with the partner unchanged, gives at most **18/1,024 = 1.76 pp** on repeat 0 across those four stress cells. This ceiling applies only to this narrow subset of perception errors.
- On the same repeat-0 held outcomes, **114** failed 46 × 70 mm cylinder requests had a kept partner (23 camera, 30 light, 35 physical, 26 detection gap). Their corresponding ceiling is **11.13 pp**. These sets can overlap. Both ceilings describe the same 256 layouts repeated under four conditions. They bound possible gains under perfect repairs. Actual gains could be much smaller. Across both repeats the hold kept 45, 49, 39 and 53 of 128 tall cylinders respectively. These small point differences from no hold do not establish equivalence.
- **Proposed feasibility question before another training run.** Can the system detect a risky grasp early enough, using only delivered camera observations, finger and arm encoders, IMU and command history, for an available action to improve paired completion? Separate the questions of predictability, available reaction time and whether changing the action actually helps. The tall, narrow cylinder is a useful test case. Height and width should vary independently.
- **First use existing traces.** Among all assigned tall-object trials, count failed attempts with a kept partner that were correctly tracked at handover. Classify their first loss stage and time. Test whether camera motion relative to the plate, estimated support from visible pixels, FK alignment and finger position versus command separate risky and successful trials *before* disturbance. Compare to size alone and a constant rule. Split by complete layout or seed, keeping repeats, instructions and all stress variants together. Verify that apparent warning time survives sensor and command delay. Simulator labels may establish evaluation timelines offline only. A signal seen only after the object tips cannot support prevention. A useful first decision is to pick a minimum worthwhile gain before analysis. For example, a +3 pp target requires at least 31 repairable pairs per 1,024 without losing any already successful pairs. Of the 114 opportunities above, more than a quarter would have to be recoverable. If fewer than 31 have a correctly tracked target, a relevant acquisition failure and enough warning time, this specific intervention cannot reach that target on these recorded layouts. This is a proposed feasibility screen. It has not been registered or evaluated on fresh scenes.
- **Then use a small matched 31B probe if authorized.** Freeze v17b and the hold, compare static single-object conditions across both engines at 46 × 70 and 54 × 58 mm with a block control, and separate diameter from height. Compare pre-contact motion, true first contact and tilt offline, then lift and retention. Keep real-sensor-only control throughout. Use matched command timing and live scoring windows. If a cue survives, test a prespecified action against the unchanged policy and a nonadaptive alternative on fresh scenes. If the cue arrives too late or no intervention beats the fixed alternative, stop that hypothesis before training. Avoid choosing an intervention from privileged state.
- **Integrity for the next run.** Keep a same-seed nominal arm if making a stress-versus-nominal claim, counterbalance within-pair execution order, save a common capture timestamp and track identity history, keep termination censoring, and preserve the full episode horizon. The existing camera stress jointly perturbs dropout and latency. Separate those two only if the answer changes the controller decision.

**Review scope.** Read-only analysis and CPU replay of existing data. The shared note is the only file edited. No new simulation job, controller edit, export, checkpoint cleanup or promotion was performed.


<a id="step31b-next"></a>

##### Step 31B · What to do next and how to decide · Dec 18, 2026

**Recommendation.** Finish one focused diagnostic before committing to a new policy. Can the G1 tell from its delivered camera observations, encoders and command history that a grasp is going wrong **while there is still time to change it**? First establish how often this could matter. Then use the [matched two-engine study](#step30-p4-review) to locate the first divergence. This adds a decision rule to the existing proposal. It is an exploratory plan, with no new simulation or training started.

###### How much could a grasp correction actually fix?

I re-counted the saved `output/vla/q31a2/*_h_112*_r{0,1}.json` results (64 files). Each repeat has 1,024 pair outcomes over four stresses, including 256 requests for a 46 mm diameter × 70 mm cylinder. The same 256 layouts recur under the four stresses. These are repeated observations. The two instructions in a pair are separate episodes on the same layout.

| Result for the tall cylinder | Repeat 0 | Repeat 1 |
|---|---:|---:|
| Kept, irrespective of partner | 94 | 92 |
| Failed and partner also failed | 48 | 52 |
| Failed with partner kept | **114** | **112** |
| ↳ Placed then lost | 18 | 21 |
| ↳ Fall without placement | 0 | 2 |
| ↳ Expert never drove | 10 | 11 |
| ↳ Wrong object lifted first | 4 | 4 |
| ↳ Target lifted but never placed | 29 | 34 |
| ↳ Reached without a scored lift | **43** | **34** |
| ↳ Remaining requests without a reach | 10 | 6 |

**Reproduction.** Use the cylinder target with stored radius and height `[0.023, 0.070]` in metres. Verify that adjacent episodes share a pair ID and swap target. For a failed request with a successful partner (`episodes[i ^ 1].success`), assign the first matching row in the indented order using `placed_ever`, `fell`, `summary.timing_audit.first_drive[i] < 0`, `first_lifted >= 0 and first_lifted != target`, `lifted`, `reached`, then the remainder. In `scripts/vla/q24/scene_look.py`, reach means the grasp site came within 4 cm of the target centre. Scored lift requires a rise above 3 cm with the grasp site within 6 cm. Proximity does not establish finger contact. These are outcome categories, not diagnoses of tipping.

The earlier 114 is the maximum number of pairs that could be rescued on repeat 0 by fixing **all** tall-cylinder failures with partners unchanged. A correction confined to the reached-without-lift row can add at most 43/1,024 and 34/1,024 on these repeats. Together that is **77/2,048 = 3.76 percentage points**. For the [illustrative +3 pp goal](#step31a2-review), this narrow fix would have to rescue at least **62 of 77** with no regressions. That is a demanding target. A poor initial grasp could also lead to later losses, so inspect the 63 lifted-but-never-placed cases separately. Do not count them as preventable without evidence.

###### Proposed order and stopping decision

1. **Start with the existing repeat-0 traces.** Reconstruct the approach, first sign of disturbance, finger closure, lift, carry and release. Separate incorrect tracking at handover from a correctly targeted unstable grasp. Inspect successful trials too, since an unnecessary correction can spoil them. Use the recorded observation delivery times and compare against a simple camera-size rule. Check how early a warning would have to arrive after accounting for command and actuator lag. Report unknown delays as a sensitivity range. Never align a runtime decision to the true onset of a tip. Keep all repeats and stress variants of each layout together when testing a predictor.
2. **Run a small matched single-object 31B diagnostic only after the protocol is fixed.** Use frozen v17b as primary and V19c as a diagnostic comparison. Hold settings stay identical. Cross diameter 46/54 mm with height 58/70 mm and include a block control. Compare the same static layouts, visible targets, timing and scoring in MuJoCo and Isaac. The primary diagnostic is the fraction tipping more than 30° before a 3 cm rise, through the last live sample, on all assigned trials. Also score misses, lift and final retention. Record discrepancies before contact separately from those during closure. Use real-robot signals for every control decision. True poses, tilt and contact are offline evaluation only.
3. **Decide before spending training compute.** If the observations or approach already diverge before contact, examine perception and handover first. If motion agrees until first touch, isolate contact geometry and timing. If failures mostly disappear on isolated objects, return to occlusion and crowding. If fewer than 31 repeat-0 pairs per 1,024 could plausibly benefit in time, drop the +3 pp hypothesis for that intervention on this sample. Passing that count only justifies a small action test. It does not show the correction works. Require a live comparison against both unchanged v17b and a fixed correction on fresh layouts, with paired completion, strict success, falls and elapsed time.
4. **Keep the research direction independent of any potential employment.** Follow with the [balanced active-perception test](#review-28b-yaw). At the same initial waist angle, can the image predict when another view will improve task completion more than a stationary recheck or a fixed turn at comparable time cost? This tests the strongest existing result against the right-edge layout shortcut. If a fixed turn performs equally well, narrow the claim accordingly. Industrial inspection is a possible future application. No company data, hardware or job offer is required for these tests.

**Current decision.** Preserve v17b 5400 + `look_raise_abs` + `--done_hold`. No additional PPO or GR00T training, new controller, deployment or checkpoint cleanup is part of this recommendation. The new counts above are a read-only breakdown of completed runs. The feasibility threshold is proposed and has not been registered as a promotion rule.

<a id="step31b1"></a>

#### Step 31B.1 · Can a failing tall-cylinder grasp be seen coming? (Claude, Dec 18; offline, CPU only)

Following the [Step 31B plan](#step31b-next), item 1. Script `scripts/vla/q24/feas_q31b.py` (about 25 s on CPU), output
`output/vla/q31b1/report.md`, `rows.json` and `summary.json`. Data: the 64 repeat-0 traces of 31A2 (4 stresses × hold
on/off × 8 seeds × 64 envs). Nothing was simulated or trained.

**Rule check.** Predictors use only robot signals: the actor observation (encoders, camera object estimate with
validity and age), the robot's own commands (arm and hand targets, grip command), encoder FK of the grasp site
(the same MJCF chain as the done trigger), and the camera mask pixel count. Decision instants are robot-known: the
onset of the robot's own closure command (grip command above −0.9), and 0.3 s before and after it. Simulator poses
are used **offline only** for labels and timelines: reach, first disturbance (>1 cm or >5°), tip (>30° before a
3 cm rise), lift, and correct track at handover (the reviewer's association test).

**1. Counts reproduce.** Hold arm, failed tall cylinder with partner kept: 114. This includes 43 reached-not-lifted,
the same as the [reviewer's table](#step31b-next).

**2. Timeline.** Cohort: tall-cylinder requests (both arms) that drove, were correctly tracked at handover, reached
(grasp site < 4 cm) and had a closure command. That is 436 requests: 316 lifted and 120 not lifted. Times are relative
to the closure-command onset, as medians.

| event | not lifted | lifted |
|---|---|---|
| grasp site < 4 cm | +1.04 s | +0.71 s |
| first disturbance | +0.78 s | +0.18 s |
| tip > 30° before a 3 cm rise | 104/120 at +1.36 s (reach +0.45 s) | 174/316 at +0.78 s (reach +0.28 s) |
| scored lift | – | +1.16 s |

- **Touching before arrival is normal.** In 73/120 failures and 242/316 successes the object is first disturbed shortly
  before the grasp site arrives (median −0.06 s and −0.10 s). Only 7/120 failures were disturbed before the closure
  command at all.
- **Tipping usually starts after the hand arrives.** Tip > 30° came before reach in only 18/104 of the failures that
  tipped. It also occurs in 174/316 successful lifts: the thin cylinder often rotates in the hand and is still carried.
  Tilt is therefore not a failure signature by itself.
- **The decisive part is contact and closure,** not the approach seen by the camera.
- **Softer arm tracking (phys) raises the acquisition failure rate:** 41/103 vs 25–27/108–115 under the other
  stresses. This points at hand–object contact precision.

**3. Predictability** (label: not lifted; logistic regression, 5-fold CV grouped by layout so all stresses, arms and
both instructions of a layout stay in one fold; 1,000-layout bootstrap):

| decision instant | n (not lifted) | out-of-fold AUC | best single features (AUC) |
|---|---|---|---|
| closure onset − 0.3 s | 277 (68) | **0.56 [0.47, 0.66]** | camera estimate z 0.60, estimate drift 0.58 |
| closure onset | 436 (120) | **0.65 [0.55, 0.73]** | camera estimate z 0.64, site−estimate z 0.36 |
| closure onset + 0.3 s | 436 (120) | 0.61 [0.50, 0.71] | site−estimate z 0.38, estimate z 0.61 |

Features: site−estimate offset (x, y, z, xy), estimate drift over 0.5 s, validity fraction, age, grasp-site speed,
mask pixels, hand tracking error (encoder vs command), grip command, estimate z. The only consistent signal is
**height**. A higher camera-estimated object centre, and a grasp site low relative to it, go with failure. This fits a
pinch too high or too low on a 70 mm cylinder (compare the Step 19 lower-pinch +5.8 pp on the expert). It is weak:
0.3 s before closure the interval includes chance.

**4. Feasibility count.** Candidates are the 43 hold-arm reached-not-lifted tall-cylinder failures with partner kept
(42 of them in the cohort). A candidate is *catchable* if its out-of-fold score passes a threshold set on lifted
requests AND its first disturbance comes at least the reaction budget after the decision instant.

| decision | lifted flagged (possible damage) | catchable at 0.1 / 0.2 / 0.3 s budget |
|---|---|---|
| closure onset − 0.3 s | 5% / 10% / 20% | 1 / 2 / 3 at any budget |
| closure onset | 5% (16/316) | 4 / 4 / 4 |
| closure onset | 10% (32/316) | 10 / 8 / 8 |
| closure onset | 20% (63/316) | 17 / 14 / 14 |

**Decision under the reviewer's rule.** The bar was ≥ 31 of 1,024 repairable in time, with zero regressions. The best
setting catches 14–17 while flagging 63 successful lifts that an intervention could spoil. **The early-warning
grasp-correction hypothesis stops on this sample.** No 31B.3 action test follows from it.

**Limits.**
- Hand-crafted features at three instants. A learned sequence model could do better, but the timeline says the
  failure is decided in contact, where the camera sees little.
- The labels use the 4 cm reach and 3 cm lift definitions.
- One repeat, edge layouts, Isaac only.

**What this leaves:**
1. **The matched two-engine probe (31B.2)** is still the right test of *where* the failure comes from: perception,
   geometry or contact physics. This screen says the evidence will be in the contact phase, so record true first
   contact and finger closure offline.
2. **A non-adaptive fix** (grasp height from the camera-estimated object top, as in Step 19's lower pinch) needs no
   predictor. It is the cheaper next lever if the reviewer agrees, tested against unchanged v17b on fresh layouts.
3. **Research direction:** the "when to intervene" question has no usable signal for grasp acquisition here. Its
   support remains the perception side: look again (+13.8 and +18.9 pp) and the done hold.

**Correction v2 (Dec 18, after the independent review of 31B.1; output overwritten in `output/vla/q31b1/`).** The review
found three faults in v1. The first two were addressed in v2. The remaining mask timing problem is addressed in [v3](#step31b3-results).
- **Wrong decision instant.** v1 took the first grip command above −0.9 as "closure". The hand often closes during the
  approach and reopens: here 251/436 requests reopened before the first disturbance, 81/120 of the failures. v2 uses a
  robot-known grasp instant: a valid estimate, the grip command rising above −0.9, and the FK grasp site within 10 cm
  of the estimate. A second instant, `near20`, is the site within 20 cm.
- **Tip count included tilts after lift.** v2 counts only tilts strictly before the first 3 cm rise: 134/316 lifted
  (v1 174), 104/120 not lifted.
- **Mask pixels ignored delivery delay.** v2 attempted to use now minus estimate age. This recovers acceptance time, which is later than capture. Treat v2 as a historical comparison only.

Corrected results:
- **Timeline** (relative to the v2 grasp instant, medians). First disturbance +0.12 s (failures) vs +0.10 s (lifted).
  Grasp site < 4 cm +0.16 / +0.18 s. Tip +0.64 / +0.37 s. 9/120 failures were disturbed before the instant.
- **AUC:** near20 0.63 [0.53, 0.72], grasp instant 0.67 [0.57, 0.76], +0.2 s 0.65 [0.56, 0.72]. The best single cue
  is still the camera-estimated height (0.65–0.67).
- **Upper bound with a perfect predictor** at the grasp instant (42 hold-arm reached-not-lifted, partner kept, in the
  cohort): warning ≥ 100 ms 33/42, ≥ 200 ms **4/42**, ≥ 300 ms 1/42. This is the same as the review.
- **Catchable with the real predictor:** grasp instant 5–11/43 at 100 ms and 1–2/43 at 200–300 ms (5–20% of lifts
  flagged). near20: 3–12/43.

**Conclusion (unchanged, stronger reason).** A reactive correction would have to act within about 0.1 s of a
robot-known grasp instant, or start earlier in the approach where the signal is weaker. The early-warning predictor
stops. Next is Step 31B.2, the matched MuJoCo/Isaac contact diagnostic with frozen policies. There is no new PPO or
GR00T training. The lower-pinch evidence conflicts: Step 19 gave +5.8 pp on 44 × 80 mm cylinders, and Step 30 gave
44 → 39/64 at −10 mm. So no fixed-height test comes before 31B.2.

<a id="step31b2"></a>

#### Step 31B.2 · Matched MuJoCo / Isaac grasp-contact diagnostic: protocol (Claude, Dec 18; registered before the full runs)

**Question.** What happens physically at the first hand–object contact when a frozen policy grasps a tall cylinder, is
it the same in both engines, and does it differ for shorter cylinders and blocks? Offline measurement only: no PPO or
GR00T training, no new actor input, no change to the frozen policies or to the default code paths.

**Design.**
- Policies: v17b `model_5400` (primary; Isaac `output/deploy/v17b5400`) and V19c `model_6199` (diagnostic; Isaac
  `output/deploy/v19c6199`).
- Scene: one static upright object, one plate, nominal physics, no pushes, no startup/interval randomisation, nominal
  colours (red object, blue plate, brown table) in both engines, observation noise off, camera latency fixed at 2 steps,
  frame period 2, no motor delay, arm speed scale 0.75, nominal grasp rate.
- Objects (diameter or side × height, mm): cylinders 46×70 (tall), 54×58 (short), crossed 46×58 and 54×70;
  upright blocks 46×46×70 and 54×54×58.
- Start states: MuJoCo `scripts/vla/q24/mj_grasp_q31b.py` (seed 1, 128 envs per object) saves them, and Isaac starts
  from the same file (`run_policy.py --init_from`). Every case is run twice in MuJoCo (replicate). For v17b it is also
  run twice in Isaac. Neither engine is bitwise repeatable (MuJoCo Warp: dev replicate flipped 9/32 lift outcomes
  with identical trajectories up to 0.5 s before contact; Isaac: Step 26). So the same-engine replicate is the noise
  floor for every per-env cross-engine comparison.
- Recording (offline, simulator state, never read by the controller): object pose, hand joints and targets, link
  positions (thumb_2, index_1, middle_1, wrist_yaw), the robot's observation, and contacts with the object. Contacts
  in MuJoCo come from the task's contact flags (thumb 1/2, index/middle 0/1, palm geom). In Isaac they come from one
  filtered contact sensor per link (the same links, palm = wrist_yaw link, 1 N threshold).
- Analysis `scripts/vla/q24/analyze_q31b2.py`. Per env: first contact time and group; pinch / thumb / finger height
  as a fraction of object height; wrist approach speed and downward speed over the last 0.1 s; lateral pinch offset;
  commanded vs physical closure and tracking error 0.1 / 0.3 s after contact; slide and tilt from contact to the 3 cm
  rise; time from contact to 10° tilt and its direction relative to the approach; tip > 30° before the rise; lift,
  success, kept. Cross-engine (same env): wrist, camera-estimate, object and joint gaps 0.5 s before and at contact,
  against the same-engine replicate.

**Engine differences known before the runs.** Isaac uses the cylinder's own inertia, while MuJoCo keeps the 5 cm
cube's inertia (the shape event resizes geoms only; mass 0.1 kg in both, about 30% inertia difference). Friction is
1.0 in both, plus MuJoCo torsional friction 0.005 (condim 4). With training-range colours, Isaac never detected the
object in 7/32 dev envs (pale cylinders under RTX lighting; MuJoCo 1/32, late). That is a separate perception finding,
so the matched runs use nominal colours (`--nominal_colors`, opt-in).

**Dev check (v17b, 46×70, 32 envs).**
- Lifted 23 (replicate 24) MuJoCo vs 20 Isaac; kept 4 / 8.
- Per-env lift agreement: 23/32 within MuJoCo vs 17/32 across engines.
- Wrist gap 0.5 s before contact: 0.00 cm within MuJoCo, 2.3 cm across engines.
- In both engines all contacted cylinders tilted > 10° before the lift, a median 0.04 s after first contact. First
  contact is mostly the index/middle fingers, at 0.79–0.86 of the height, with the wrist moving at about 43 cm/s.

**Decision rule (set before the full runs).**
- If the tall cylinders tip on first contact in both engines, much more than the short cylinders and blocks: the
  candidate mechanism is approach impact (speed and contact height). It is worth a robot-observable,
  training-free test next (31B.3 proposal only; no run without review).
- If the engines disagree beyond the replicate floor before contact: the gap is upstream (arm dynamics or
  perception), not grasp physics.
- If neither holds: stop the grasp-mechanism line and write it up as a negative result.

**Files.**
- Scripts: `scripts/vla/q24/mj_grasp_q31b.py`, `scripts/vla/q24/analyze_q31b2.py`.
- Isaac runner `scripts/isaac/run_policy.py`, with opt-in `--object`, `--trace` and `--nominal_colors`; the default
  path is re-checked with the section 2h Isaac reproduction (v15, seeds 0–1).
- Outputs: `output/vla/q31b2/{dev,runs}/`; queue `output/vla/q31b2/queue.sh`; tmux `pp_q31b2`.

<a id="step31b2-addendum"></a>

#### Step 31B.2 addendum · arm speed does not change tipping; replicate flip rates (Claude, Dec 18 ~21:10)

This addendum only adds what [31B.3](#step31b3-results) does not cover. It uses the same traces and the same offline,
simulator-state-for-scoring-only rule.

- **Arm speed check (causal, MuJoCo only, v17b, exploratory, not registered).**
  - Setup: deploy speed scale 0.5 / 0.75 / 1.0, all inside the trained range 0.5–1.0, same starts, 2 × 128 envs per
    cell. Wrist speed at first contact was 28 / 41 / 59 cm/s.
  - Narrow cylinder 46×70: tip > 30° before the rise 189 / 210 / 208 of 256; native kept 38 / 45 / 57.
  - 46×58: tip 207 / 209 / 219, kept 38 / 32 / 29. 54×58: tip 121 / 115 / 112, kept 105 / 142 / 125.
  - Block 46×46×70: tip 93 / 130 / 138, kept 196 / 191 / 192.
  - Within each 31B.2 case, wrist speed at contact has no association with native kept (AUC 0.50–0.51 in both engines).
  - So a slower approach does not prevent narrow-cylinder tipping. This supports 31B.3's "do not alter speed".
  - Files: `output/vla/q31b2/speed/`, `output/vla/q31b2/report/speed.json`.
- **Same-start replicate floor.** The same engine and start state flip the lift outcome in 5–40/128 envs (4–31%) in
  MuJoCo (both policies) and 5–44/128 (4–34%) in Isaac (v17b only). Narrow cylinders flip most (v17b 46×58: MuJoCo
  40, Isaac 44; 46×70: 34 / 40) and the wide block least (10 / 5). Wrist paths of replicates stay identical (0.00 mm) until first contact. Per-episode attribution
  inherits this ceiling.
- **Correction of my own number.** The protocol's dev figure "wrist gap 2.3 cm 0.5 s before contact" and the first
  report substituted step 0 when contact came earlier than 0.5 s, as 31B.3 found. `analyze_q31b2.py` now leaves those
  cases out. The corrected cross-engine gap is 2.0–2.7 cm on 68–86/128 starts per case (v17b 46×70: 25.1 mm,
  n = 71, matching 31B.3). The MuJoCo post-reset final sample is also dropped in `load()`.
- **Retracted wording.** A draft of mine said lost cylinders "roll off". Following 31B.3 §3 (entry is not release),
  that is not established for all losses.

<a id="step32a"></a>

#### Step 32A · can a grasp that is about to topple be seen in time, and can anything be done? (Claude, Dec 18 ~23:30)

Offline feasibility study for the reviewer's question: "can the humanoid recognise a physically unstable grasp from
vision and proprioception alone and intervene before the failure?" Frozen policies only (v17b 5400, V19c 6199). No
training. Simulator state is used only to label and score offline. Every probe input and every tested intervention
uses only robot signals: encoders, own commands, the colour mask and depth of the head camera, and the camera estimate.
All results are exploratory (not registered).

**Inputs built for this step**
- `scripts/vla/q24/q32_shape.py`: 13 shape features of the object from the robot's colour mask and depth plus the waist
  encoders, in the pelvis frame. They include pixel count, centroid, height percentiles, principal extents and the
  angle of the main axis from vertical (`elev`).
- Recorded in both engines: `mj_grasp_q31b.py --shape`, and `run_policy.py --trace` (opt-in; default path unchanged).
  The camera capture timing and 2-step delivery latency of each engine are respected (`delivered_index()`).
- Runs: `output/vla/q32a/runs/` holds 32 traces. They cover v17b with 6 objects × seeds 1 and 2 in both engines, lying
  starts for two cylinders, and V19c on two narrow cylinders.

**1. When does the tipping happen?**
- The robot-known closing instant `t_close` is defined as: commanded closure above 0.10 and rising, with the FK grasp
  site within 10 cm of the camera estimate. It comes about 0.1 s before the first finger contact.
- Tilt at `t_close` is 0 in 90–98% of cases, and the command closure at first contact is about 0.34.
- The reviewer's timing figure checks out (mj 46×70: 53/54 sideways at rise were sideways at least 0.2 s before rise,
  median 1.15 s). However, the tip itself starts at the first finger contact during closing. Before that moment there
  is nothing to see.
- What determines tipping, from per-layout rates and offline sim geometry (Spearman):
  - lateral offset +0.18…+0.49 and grasp-site distance at contact +0.21…+0.47;
  - fingers touching before the thumb +0.24…+0.35, and oblique approach +0.14…+0.24;
  - approach speed −0.07…−0.20, and contact height about 0.
- Mechanism: the hand arrives misaligned, and the fingers push the narrow object before the thumb opposes them.
  Contact height is fixed at about 5 cm, so narrow objects pass their tipping angle first.
- The camera estimate error 0.2 s before contact is mean (−0.7, +1.2, +1.25) cm, std (0.8, 1.3, 0.9) cm. Its
  correlation with the topple rate is weak (Spearman ≤ 0.21), so it is not the cause of the misalignment.

**2. Can it be seen? (probes trained on seed-1 layouts, tested on fresh seed-2 layouts)**
- Features: P = proprioception + command + estimate; S = shape-feature changes relative to a robot-known baseline
  taken 0.6–0.1 s before `t_close`. Logistic probes; the threshold is set at 10% false alarms on kept grasps of the
  training set.
- Observability of the current tilt above 45° from `elev` alone: AUC 0.88 (mj) / 0.80 (is) at +0.1 s. It falls to
  0.48–0.71 later because the hand hides the object.

| split (decision at t_close + 0.4 s) | PS AUC | notes |
|---|---|---|
| MuJoCo within (s1 → s2) | 0.83 | P 0.80; caught 131/280 topples, 36/239 false alarms on kept |
| Isaac within | 0.89 | P 0.87; S 0.76 |
| MuJoCo → Isaac | 0.74 | P 0.77; false alarms about 30% (threshold miscalibrates) |
| Isaac → MuJoCo | 0.60 | S 0.69 |
| V19c (mj / is) | 0.76 / 0.87 | |

- At +0.1–0.2 s the AUC is only 0.59–0.74. The lead time to the rise at +0.4 s is 0.7–1.5 s.
- With label = not kept (the final outcome) instead of topple, AUC is 0.63–0.72 within an engine and 0.55–0.65 across.
- The earlier probes of offline part 1 used only existing signals (centroid estimate + proprioception) and reached AUC
  0.44–0.68 ([report](output/vla/q32a/offline/report.md)).

**3. What is the best any predictor could do? (same-start replicates)**
- Setup: 10 same-start MuJoCo runs per layout, 128 layouts × 4 objects. The ceiling is leave-one-run-out: each run is
  scored by the outcome rate of the other 9 ([report](output/vla/q32a/ceiling/report.md)).

| object | kept: base rate / ceiling AUC | lifted | toppled |
|---|---|---|---|
| cyl46x70 | 0.18 / 0.76 | 0.79 | 0.95 |
| cyl46x58 | 0.12 / 0.66 | 0.69 | 0.90 |
| cyl54x58 | 0.57 / 0.85 | 0.86 | 0.94 |
| box46x46x70 | 0.79 / 0.83 | 0.92 | 0.97 |

- Runs first diverge −0.08 to +0.08 s around the first detected contact.
- Interpretation:
  - In simulation the topple is almost decided by the state before contact (ceiling 0.90–0.97). Our probes at
    `t_close` (about 0.55) are far below that, so the information exists but the robot does not see it before contact.
  - The final kept outcome is much less determined (0.66–0.85). Our kept probes (0.63–0.72) are already close to this
    ceiling.
  - The camera estimate at the start predicts topple only weakly (held-out AUC 0.67 / 0.64 / 0.56).

**4. Is there anything to do once it is seen? (training-free levers, MuJoCo, v17b, seed 1, 2 × 128 per cell)**

| lever (all robot-side) | 46×70 tip before rise / 256 | 46×70 kept | other objects |
|---|---|---|---|
| arm speed 0.5 / 0.75 / 1.0 (from 31B.2 addendum) | 189 / 210 / 208 | 38 / 45 / 57 | no consistent gain |
| grasp closing rate 0.7 / 1.0 / 1.3 (trained range) | 220 / 210 / 207 | 56 / 45 / 32 | 46×58 tip 222/209/217; 54×58 tip 123/115/117; box tip 180/130/116 |
| closure gate off / 3 cm / 2 cm (grip held open until FK site is near the estimate) | 210 / 233 / 238 | lifted 176 / 118 / 57 | box tip 130 / 181 / 217 |

- Closing rate does not change tipping. The closure gate makes tipping worse and is rejected.
- **Regrasp after a topple with the current policy fails almost always.**
  - Lying starts kept: MuJoCo 12/128 (46×70) and 14/127 (54×58); Isaac 21/127 and 36/127.
  - Kept after a topple from an upright start: MuJoCo 12/79 and 9/69; Isaac 6/81 and 8/85.

**Verdict.** A topple is detectable within an engine about 0.4 s after closing starts (AUC 0.83 / 0.89). Detection
transfers poorly across engines, and its thresholds miscalibrate. It cannot be acted on now: no training-free lever
helps, and v17b cannot regrasp a toppled object. Under the advance-only-on-improvement rule, **32B as proposed (a
selective intervention) is not justified now.** Reference unchanged: v17b 5400 + `look_raise_abs` + `--done_hold`.

**Ideas checked against the literature (Dec 18). Runtime failure prediction and pre-lift stability gates are crowded.**
- **A · predictability ceiling (recommended).** Measure how predictable a grasp failure is, and from when, using
  same-start replicates. No paper was found that reports an explicit per-start ceiling for contact-rich manipulation.
  The closest works report success over perturbations (IPC-GraspSim, Grasp'D) or name aleatoric vs epistemic
  separation as future work (FIPER).
- **B · cross-engine transfer of robot-side monitors.** Within-engine AUC is 0.83–0.89; across engines it drops to
  0.60–0.74 and the thresholds drift. No matched-start cross-engine study of failure monitors was found. Best combined
  with A.
- **C · alignment before contact.** This addresses the cause, but needs a finer robot-side alignment signal than the
  128×72 estimate (std about 1.3 cm), or training. Novelty is low to moderate.
- **D · recovery skill for lying objects.** Needs training and is not new; postponed.

**Files**
- `scripts/vla/q24/{q32_shape,feas_q32a,feas_q32a_shape,ceiling_q32a}.py`; additions in `mj_grasp_q31b.py`
  (`--shape --lying --grasp_rate --close_gate`) and `run_policy.py` (`--object_lying`, shape under `--trace`).
- Reports: `output/vla/q32a/{offline,report,ceiling}/`.
- Traces kept: `runs/` and `reps/`. The `rate/` and `gate/` folders keep summaries only; their trace arrays were
  deleted after analysis.

<a id="step35a"></a>

#### Step 35A · Grip closing rate vs opening rate · protocol written before the runs · Dec 19, 2026 (night)

Why: the reviewer's Step 34 review (Dec 19) found that `--grasp_rate` scales the symmetric rate limit of the grip command, so the replicated 34E/34E2 effect is a grip-rate effect (closing and opening). Verified in code and in the recorded 34E2 hand targets: largest per-step move 0.05 of the joint range at base, 0.035 at ×0.7 and 0.065 at ×1.3, the same for closing and opening, in both engines. The user approved the next step (Dec 19: "go for whatever you believ is a corect next step"); design as proposed by the reviewer, staying inside the trained range 0.7–1.3 (training randomizes the grip rate scale in 0.7–1.3).

**Code (opt-in, defaults unchanged):** `scripts/vla/q24/mj_grasp_q31b.py --close_rate/--open_rate` (replaces `GraspSynergyAction.process_actions` in this process only: `g += min(max(g_cmd − g, −max_step·open), max_step·close)`; `--grasp_rate` must stay 1.0); `scripts/isaac/run_policy.py --grasp_close_rate/--grasp_open_rate` (same formula on `gc`; excludes `--grasp_rate`; logged in the result JSON). With both scales 1.0 the formula equals the old `clamp(−m, m)` bit for bit (checked on 5×4096 random states for both forms). Backups `/tmp/run_policy.py.pre35`, `/tmp/mj_grasp_q31b.py.pre35`. v15 default-path recheck (`output/vla/q35/repro_v15.sh`, idle GPUs, 21:00–21:04, new flags absent from the result JSON): seed 0 57/64, seed 1 53/64 = **110/128**, falls 3 + 0. PASS. Correction to earlier wording: previous default-path repeats without any code change between them gave 53+57 = 110 (original), 54+55 = 109 (31B.3), 52+57 = 109 (34A), 51+54 = 105 (under load), 54+55 = 109 (34E2); only the totals matched, never the per-seed counts (range 51–57), so "identical" in 34A/34E meant the total. Pass = total within the observed 105–110 range with the new flags off.

Launched 21:05 Berlin, lanes `pp_q35a_00/01/10/11` (2 per A40). Early rate check (21:13, cyl 46×70 run 1; largest per-step closing / opening move, fraction of joint range): MuJoCo base 0.050/0.050, c07 0.035/0.050, c13 0.065/0.050, o07 0.050/0.035, o13 0.050/0.065; Isaac c13 0.065/0.050 (moved to the queue front for this check). The flags act as intended. **Design:** frozen v17b 5400, arm speed 0.75, new layouts **seed 4**, objects cyl 46×70, 46×58, 54×58, box 46×46×70, 3 runs per condition and engine, MuJoCo with the 34B matched flags, Isaac from the MuJoCo base run-1 start file. Conditions (closing, opening): base (1, 1; no rate flags), c07 (0.7, 1), c13 (1.3, 1), o07 (1, 0.7), o13 (1, 1.3), b07 (0.7, 0.7), b13 (1.3, 1.3). 168 runs: `output/vla/q35/a_queue.sh`, traces `output/vla/q35/a/`, analysis `scripts/vla/q24/analyze_q35a.py` → `output/vla/q35/report_a/`. Simulator state only for offline labels.

**Outcomes:** stable finish (31B.3 common stable finish, 4 cm; primary); sustained lift = object ≥ 3 cm above its start for ≥ 100 ms (5 control steps) while alive (registered mechanism measure); lift ≥ 3 cm ever, kept, topple (secondary). Contrasts per engine, pooled over the four objects with equal weight: close = c13 − c07, open = o13 − o07, both = b13 − b07; cross-engine C_x = MuJoCo − Isaac; 95% paired layout bootstrap (2000).

**Registered hypotheses:**
- **H1 (main, stable finish).** The closing rate carries the cross-engine difference more than the opening rate: C_close ≤ −5 pp with upper bound < 0, **and** C_open − C_close > 0 with lower bound > 0.
- **H2 (replication, stable finish).** C_both ≤ −5 pp with upper bound < 0 (seeds 2+3 gave −12.7 [−16.5, −9.1]).
- **H3 (mechanism measure).** H1 on sustained lift.
- **Rate check (validity):** largest per-step closing/opening move relative to base must match the set scales (±0.02) in both engines; otherwise the run is invalid.
- Reported without a pass rule: per-engine effects vs base, additivity C_close + C_open − C_both, selection regret over the 7 conditions (rule re-applied: pooled ≥ 5 pp with lower bound > 0), per-trial excess on base.
- Outcome rules: H1 pass → 35B studies closing-phase contact (no policy); H1 fails with C_open ≤ −5 → the opening/release phase is studied instead; neither → the grip-rate effect is not attributable to one phase and 35B uses the full grip cycle.

<a id="direction-dec20"></a>

#### Direction check, literature and stopping rules · Dec 20, 2026

Independent assessments (mine and the reviewer's, both Dec 20) agree: continue the question *Can we predict which learned-controller improvements are sensitive to simulation differences?*, but the evidence is a promising case study, not yet a strong paper. Main gaps: generality (one robot, policy, task, intervention family; two engines), modest effects (3–8 pp), "disagree" ≠ "mislead" without a reference, and no method yet.

**Literature check (abstract pages and partial full text read Dec 20):**
- TwinTrial (arXiv 2612.26425, 16 Dec 2026, "Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators") compares learned video world models (not physics engines) with real Franka trials, open-loop vs closed-loop. It studies policy ranking and per-trial verdicts, and per-rollout trust signals. It has no cross-engine comparison, no controller-change decisions and no hand-over experiment. Overlap: the open- vs closed-loop structure and the "agreement, not correlation" framing; it notes the two modes' biases "point in opposite directions". It must be cited and positioned against.
- SIMPLER (arXiv 2405.05941): sim-vs-real correlation of policy performance and control/visual gaps; not cross-engine, not decisions.
- Broader search (Dec 20, 18:05; web search over abstracts and project pages, not full papers; not yet read in full): no study found that measures whether two physics engines agree on a *decision between controller changes*, or that compares open-loop replay with closed-loop evaluation across engines. Related work to cite and position against: (a) Humanoid-Gym (arXiv 2404.05695) and H2-COMPACT (2505.17627; G1) use Isaac→MuJoCo sim-to-sim as a pre-hardware check of one policy's success; (b) PolySim (2510.01708) trains across several simulators because single-simulator inductive bias drives the gap (G1, MuJoCo as held-out engine); (c) Helpforce `policy-crosscheck` (GitHub) runs an Isaac Lab Go2 policy unchanged in MuJoCo and Genesis and compares verdicts: the closest practical tool, but whole-policy verdicts, not decisions or replay; (d) RoboGate (2603.22126): one VLA checkpoint at 97.65% on LIBERO (MuJoCo) vs 0/68 in its Isaac Sim scenarios; (e) SureSim (2025) combines large simulation with small real tests for confidence intervals; 2606.02636 separates a support simulator from a validation simulator; PhAIL (2612.16633) and others find weak sim-vs-real ranking agreement; an earlier physics-engine comparison of RL across ODE/Vortex/Newton (2008.06686). Positioning: these validate *a policy's* success in a second engine; we show that the *choice between controller changes* can flip between engines, that matched open-loop replay misses it, and where in the episode it arises. Read the closest ones (policy-crosscheck, PolySim, 2606.02636, SureSim) in full before writing.
- What appears new for us: cross-physics-engine disagreement that is absent open loop and appears with the closed-loop policy; decisions between controller changes, with the held-out cost of deciding in one engine; time-point hand-over to locate when feedback creates the disagreement. A broader search (cross-simulator policy evaluation, sim-to-sim transfer as a proxy) is still to do.

**Stopping rules (fixed now):**
1. Mechanism work ends after Step 36. 35D already stopped by its bounded rule; no further mechanism steps unless a later result requires one.
2. Generality next (Step 37). Proposed design, to be frozen before runs: a small decision benchmark of several controller changes (grip closing/opening rate, arm speed, at least one more) × two policies (v17b 5400 and V19c 6199; a separately trained policy if feasible) × both engines × closed loop and balanced replay, on fresh seeds. It answers generality and serves as the test bed for the decision aid (Step 38).
3. Kill criterion: if the replay-vs-feedback disagreement does not appear for the second policy or for a second kind of change, the claim is narrowed to a case study (workshop level). We then decide whether to return to the pick-and-place work.
4. The no-privileged-information rule applies to every controller and any detection method; simulator state only in offline scoring.

<a id="step35d"></a>

#### Step 35D · Which input group carries the engine difference in the policy's first local decision? · exploratory, bounded, offline · Dec 20, 2026

Following the review's §5.1 (bounded; stop if no consistent dominant group). `scripts/vla/q24/analyze_q35d.py` → [report_d](output/vla/q35/report_d/report.md).
- **Method.** Matched 35C pairs (MuJoCo vs Isaac; same source, object, rate, run and layout) at the first local tick after the hand-over: 1,980–2,026 pairs per switch and rate. The frozen v17b 5400 ONNX policy is evaluated in numpy on the recorded observations. Outcome: clamped grip command clip(a9, −1, 1), and the arm/waist command. Attribution per input group = mean of the two swap directions (Isaac obs with the group from MuJoCo, and the reverse); interaction = remainder. Only recorded real-robot-type inputs are swapped.
- **Validity.** pi(obs[t]) reproduces the logged applied action to 1e-6 in both engines. The negative control (previous action, identical at the switch) is exactly 0 in every cell.
- **Switch on (grasp onset; the rate has not acted yet).** The engines already differ in the grip decision (MuJoCo minus Isaac +0.18 to +0.21), the same for every rate (rate contrast −0.06 to +0.03 per source × object: the rate control behaves as expected). The difference comes mainly through the **arm-velocity encoders** (+0.48 attributed, partly offset by arm position −0.22; share of the absolute difference 0.94 and 0.46). The arm command difference is also mostly arm velocity (projected share 0.52). This links the open-loop arm-response gap (34C hold test, 35B B3: 2–3.5 cm) to the policy's decisions: it enters through what the encoders report about arm motion.
- **Switch end (after the shared first attempt; the rate has acted).** No group dominates: share of the absolute grip difference hand position 0.42, arm velocity 0.45, hand velocity 0.36, camera object estimate 0.39, IMU 0.17, camera plate 0.17, arm position 0.11. The rate contrast of the engine difference (c13 − c07) changes sign between sources (M: −0.36 to +0.10; I: +0.07 to +0.25) and its attribution changes sign between objects for every group (e.g. hand position −0.15 to +0.11, arm velocity −0.07 to +0.18).
- **Decision by the bounded rule: stop this branch.** No single input group gives a consistent rate-dependent result across both sources and several objects. One decision tick is a narrow window; the disagreement builds over many closed-loop ticks, so a single-tick swap can only rank the immediate inputs. Kept as descriptive evidence: the general engine gap reaches the policy mainly through arm-velocity encoders at grasp onset. No online change follows.

<a id="step40-results"></a>

#### Step 40 results and my opinion · Dec 22, 2026 (runs ended 18:38, analysis 18:50)

[Report](output/vla/q40/report/report.md) · `summary.json` · `analyze_out.txt` · [protocol](output/vla/q40/protocol.md) · [design and predictions](#step40) · [reviewer message](output/vla/q40/reviewer_message_40.md). **This is the last test of this kind (user, Dec 22).**

##### In plain words
- **The main finding held up on new data.** Faster finger closing versus slower finger opening gets opposite verdicts from the two simulators, in all four policies.
- **The difference comes mostly from closing**, the moment the hand takes the object. It is already visible in whether the object is lifted within 2 s.
- **Arm speed did not show a detectable difference** between the simulators at 0.6 or 0.85.
- **The "both simulators must agree" rule is not a useful method on this evidence.** The registered verdict is *inconclusive*. It is safe, but mainly because it rarely changes anything.

##### Validity
1,152 of 1,152 runs (Dec 21 22:49 – Dec 22 18:38), 0 FAILED lines, 0 missing traces, 0 command lines that do not match their setting (checked by the analysis), no error lines in any run log. SHA-256 of protocol, queue, analysis, scorer and `predictor_scoring.py` unchanged. The analysis was written and dry-run before any Step 40 data existed. Interim health checks after seeds 13 and 14 (below, in [the design section](#step40)) changed nothing. 27 GB on disk.

##### Registered tests
| test | question | v17b | V19c | v15 | v13 | verdict |
|---|---|---|---|---|---|---|
| H1 | C(c13 − o07), stable finish | **−7.3** | **−8.8** | **−8.1** | **−6.0** | **PASS** (4/4 flagged) |
| H2 | engine difference of the 2 × 2 interaction | +2.1 | −2.0 | −2.4 | +0.7 | none flagged |
| H3 | C(c13 − o07), lifted within 2 s | **−9.2** | **−8.1** | **−8.1** | **−4.1** | **PASS** (4/4 flagged) |
| H4 | C(s06 − base) | −3.1 | −1.2 | +0.4 | +1.1 | none flagged |
| H4 | C(s085 − base) | +1.7 | +2.9 | −0.4 | +1.1 | none flagged |
| decision test | `agree_pilot` | | | | | **INCONCLUSIVE** (1 qualifying decision of 20; 3 needed) |

C = effect in MuJoCo − effect in Isaac, in percentage points (pp); bold = flagged (|C| ≥ 3 pp and 95% interval excludes 0). Settings: c13 = closing ×1.3, o07 = opening ×0.7, co = both, s06 / s085 = arm speed 0.6 / 0.85 (base 0.75). All intervals are in the full tables below.

- **H1.** MuJoCo prefers slower opening (−2.6 to −4.1) and Isaac prefers faster closing (+2.3 to +5.4). All 12 policy × seed values are negative.
- **H2.** Within each engine the two changes roughly add up. The intervals are about ±3.6 pp, so a smaller engine difference in the interaction is not ruled out. `co` beats both single changes in no policy in MuJoCo, and in V19c and v15 in Isaac.
- **H3.** Falls show no engine difference (C within ±0.2 pp).
- **H4.** 0 of 8 flagged. This is not proof that the engines agree: the v17b s06 interval is [−6.4, +0.1].
- **Decision test.** Only V19c s06 improved both engines by ≥ 2 pp over all three seeds. `agree_pilot` met guards (a) to (e) numerically (loss 1.61 pp, harmful adoptions 1.6%, missed share on qualifying rows 21%), but with one qualifying decision the registered verdict is inconclusive.

##### Exploratory (chosen after seeing the results; not registered, no intervals)
- **Closing carries most of the gap.** C(c13 − base) is −7.5, −5.7, −4.9, −2.9 (three flagged in the registered table). C(o07 − base) is −0.3, +3.1, +3.1, +3.2: a smaller opposite-signed part in three policies, barely over the 3 pp line.
- **At the moment of acquisition.** Faster closing lowers the lifted-within-2-s rate in MuJoCo (−4.7, −0.9, −5.9, −2.9) and raises it in Isaac (+2.8, +6.7, +1.9, +1.1).
- **Each engine names a different best setting in every policy.** Best of the six, MuJoCo / Isaac: v17b s06 / c13; V19c s06 / co; v15 s06 / co; v13 o07 / c13. Some margins are under 1 pp.
- **Where the rule's gain over keeping base comes from:** 0.34 pp in total, of which the four s06 decisions give 0.31 pp. The eight grip-old decisions give 0.001 pp.

##### Scorecard of my recorded predictions
| prediction | outcome |
|---|---|
| H1 passes | right |
| V19c the weakest | **wrong** (V19c was the strongest, v13 the weakest) |
| H2: no reliable engine difference in the interaction (60%) | right |
| H3 passes | right |
| s06 helps v17b in both engines | **wrong** (Isaac +3.4, MuJoCo +0.2) |
| s085 mildly hurts | right (all 8 estimates negative, −1.5 to −5.6) |
| `agree_pilot` lower loss than keep_base, few harmful adoptions | right |
| 50% chance of "inconclusive" | it was inconclusive |

##### My opinion
1. **The empirical result is solid for this robot and task.** It was stated in advance and passed on layouts nothing had seen, in four policies. Together with Steps 34–39, faster closing versus slower opening has come out with the same sign in every policy-level test.
2. **The method claim should be dropped.** `agree_pilot` had the second-highest loss of the nine procedures (1.61 pp; only keeping base was worse). MuJoCo alone did about as well (loss 1.53, harm 3.3% against 1.6%) at 18 lane-minutes per decision against 47. These loss differences are small and have no intervals, so I would not rank the procedures finely. The rule that looked best on Step 39 data did not stand out on new data, except for being among the safest.
3. **Why the rule's loss is not the lowest.** When the engines disagree and one engine's gain is bigger than the other's loss, keeping base is not the choice with the smallest worst-case loss. The rule avoids harm; it does not minimise worst-case regret.
4. **The changes themselves are small.** Only 1 of 20 candidates helped both engines by 2 pp. Success stays around 35–53% on these mixed shapes, far from what a useful robot needs. Speed settings will not close that gap.
5. **Answer to the research question** ("can we predict which controller improvements are sensitive to simulation differences before deploying them?"): **partly, by type of change, within this policy family and task.** Changes to finger timing, above all closing speed, are sensitive: this was predicted and confirmed. Arm-speed changes mostly are not: across Steps 39 and 40, 2 of 14 arm contrasts were flagged, 1 of them with opposite signs. It is not a prediction from first principles (the type of change had to be measured once in two simulators), it has not been shown on another task or training lineage, and it does not say which simulator is right.

##### What I recommend next
**Stop testing and move on.** No further confirmation runs. If we write, the existing data support a short (workshop-length) paper: contact-timing changes get opposite verdicts from two simulators; open-loop replay understates it (shown for v17b); this is the number of episodes needed to see it; and a simple agreement rule is not enough to choose safely *and* well. A main-conference paper would need something new (a second task or an independent policy), which is new work, not a re-test. If the goal is a better robot instead, the thing to improve is grasp success itself, which needs training (paused; your call).

##### Full registered tables

###### v17b

| setting | stable MJ % | stable IS % | early lift MJ % | early lift IS % | fall MJ % | fall IS % |
|---|---|---|---|---|---|---|
| base | 39.5 | 45.3 | 56.3 | 52.8 | 1.3 | 1.8 |
| c13 | 36.7 | 49.9 | 51.6 | 55.6 | 0.8 | 1.7 |
| o07 | 39.3 | 45.3 | 56.2 | 51.1 | 1.2 | 1.9 |
| co | 36.9 | 48.3 | 50.7 | 55.7 | 1.0 | 2.1 |
| s06 | 39.7 | 48.6 | 46.6 | 46.7 | 0.7 | 0.5 |
| s085 | 37.9 | 41.9 | 54.9 | 51.8 | 1.6 | 3.3 |

| contrast | outcome | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|---|
| c13 − o07 | stable | -2.6 [-4.8, -0.4] | +4.7 [+2.5, +6.8] | -7.3 [-10.3, -4.2] * | s13 -4.6, s14 -9.7, s15 -7.5 |
| c13 − o07 | early | -4.7 [-7.3, -2.1] | +4.6 [+2.3, +6.9] | -9.2 [-12.6, -5.8] * | s13 -10.8, s14 -11.4, s15 -5.5 |
| c13 − o07 | fall | -0.4 [-0.9, +0.1] | -0.2 [-0.8, +0.4] | -0.2 [-1.0, +0.6] | s13 -0.8, s14 -0.5, s15 +0.7 |
| c13 − base | stable | -2.9 [-5.0, -0.7] | +4.7 [+2.6, +6.6] | -7.5 [-10.5, -4.5] * | s13 -6.8, s14 -6.8, s15 -8.9 |
| o07 − base | stable | -0.3 [-2.1, +1.5] | +0.0 [-1.9, +1.9] | -0.3 [-2.8, +2.3] | s13 -2.2, s14 +2.8, s15 -1.4 |
| co − base | stable | -2.6 [-4.7, -0.5] | +3.1 [+0.9, +5.2] | -5.7 [-8.7, -2.7] * | s13 -7.2, s14 -4.8, s15 -5.0 |
| co − c13 | stable | +0.3 [-1.4, +2.0] | -1.6 [-3.5, +0.4] | +1.9 [-0.8, +4.4] | s13 -0.4, s14 +2.1, s15 +3.9 |
| co − o07 | stable | -2.3 [-4.6, -0.1] | +3.1 [+0.8, +5.2] | -5.4 [-8.5, -2.2] * | s13 -5.0, s14 -7.6, s15 -3.6 |
| s06 − base | stable | +0.2 [-1.9, +2.4] | +3.4 [+1.0, +5.7] | -3.1 [-6.4, +0.1] | s13 -11.2, s14 +2.6, s15 -0.8 |
| s085 − base | stable | -1.6 [-3.7, +0.5] | -3.4 [-5.5, -1.2] | +1.7 [-1.2, +4.8] | s13 -1.0, s14 +4.4, s15 +1.8 |
| co − c13 − o07 + base (interaction) | stable | +0.5 [-2.0, +3.1] | -1.6 [-4.2, +1.0] | +2.1 [-1.6, +5.8] | |

(* flagged: |estimate| ≥ 3 pp, interval excludes 0). Best of base/c13/o07/co: MuJoCo base, Isaac c13. co beats both single changes: MuJoCo False, Isaac False.

###### v19c

| setting | stable MJ % | stable IS % | early lift MJ % | early lift IS % | fall MJ % | fall IS % |
|---|---|---|---|---|---|---|
| base | 41.9 | 48.2 | 58.0 | 55.9 | 0.8 | 2.9 |
| c13 | 39.8 | 51.8 | 57.1 | 62.6 | 1.3 | 2.5 |
| o07 | 43.3 | 46.5 | 57.9 | 55.3 | 0.9 | 2.4 |
| co | 42.0 | 52.9 | 55.9 | 61.3 | 1.3 | 1.8 |
| s06 | 44.7 | 52.2 | 52.3 | 49.9 | 0.5 | 0.6 |
| s085 | 39.3 | 42.7 | 59.6 | 55.8 | 1.3 | 4.1 |

| contrast | outcome | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|---|
| c13 − o07 | stable | -3.4 [-5.4, -1.4] | +5.4 [+3.2, +7.6] | -8.8 [-11.7, -5.9] * | s13 -11.4, s14 -4.4, s15 -10.5 |
| c13 − o07 | early | -0.8 [-3.2, +1.6] | +7.3 [+5.0, +9.6] | -8.1 [-11.6, -4.6] * | s13 -10.5, s14 -3.6, s15 -10.1 |
| c13 − o07 | fall | +0.3 [-0.1, +0.8] | +0.1 [-0.6, +0.8] | +0.2 [-0.6, +1.0] | s13 +0.6, s14 +0.1, s15 -0.1 |
| c13 − base | stable | -2.1 [-4.1, -0.1] | +3.6 [+1.3, +5.9] | -5.7 [-8.7, -2.7] * | s13 -5.9, s14 -5.5, s15 -5.7 |
| o07 − base | stable | +1.3 [-0.5, +3.1] | -1.8 [-3.7, +0.1] | +3.1 [+0.5, +5.8] * | s13 +5.6, s14 -1.1, s15 +4.9 |
| co − base | stable | +0.1 [-1.8, +2.1] | +4.6 [+2.4, +6.8] | -4.5 [-7.6, -1.5] * | s13 -5.3, s14 -4.4, s15 -3.9 |
| co − c13 | stable | +2.2 [+0.4, +3.9] | +1.0 [-0.8, +2.9] | +1.1 [-1.5, +3.6] | s13 +0.6, s14 +1.1, s15 +1.8 |
| co − o07 | stable | -1.2 [-3.3, +0.8] | +6.4 [+4.2, +8.7] | -7.6 [-10.7, -4.7] * | s13 -10.8, s14 -3.3, s15 -8.8 |
| s06 − base | stable | +2.8 [+0.7, +4.9] | +4.0 [+1.9, +6.1] | -1.2 [-4.2, +1.8] | s13 -0.2, s14 -0.4, s15 -3.0 |
| s085 − base | stable | -2.7 [-4.8, -0.6] | -5.6 [-7.8, -3.3] | +2.9 [-0.3, +6.1] | s13 +2.5, s14 +2.6, s15 +3.5 |
| co − c13 − o07 + base (interaction) | stable | +0.8 [-1.8, +3.4] | +2.8 [+0.1, +5.6] | -2.0 [-5.6, +1.7] | |

(* flagged: |estimate| ≥ 3 pp, interval excludes 0). Best of base/c13/o07/co: MuJoCo o07, Isaac co. co beats both single changes: MuJoCo False, Isaac True.

###### v15

| setting | stable MJ % | stable IS % | early lift MJ % | early lift IS % | fall MJ % | fall IS % |
|---|---|---|---|---|---|---|
| base | 38.6 | 42.0 | 59.9 | 50.8 | 1.2 | 1.2 |
| c13 | 36.3 | 44.6 | 54.0 | 52.7 | 1.1 | 0.7 |
| o07 | 40.5 | 40.7 | 58.4 | 49.1 | 1.1 | 0.8 |
| co | 37.3 | 44.9 | 53.6 | 51.6 | 1.1 | 0.8 |
| s06 | 40.9 | 43.8 | 55.0 | 46.5 | 0.4 | 0.5 |
| s085 | 34.6 | 38.3 | 58.2 | 50.7 | 2.0 | 1.2 |

| contrast | outcome | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|---|
| c13 − o07 | stable | -4.1 [-6.3, -2.1] | +3.9 [+1.8, +6.1] | -8.1 [-11.3, -5.0] * | s13 -8.7, s14 -6.6, s15 -8.9 |
| c13 − o07 | early | -4.4 [-6.8, -2.0] | +3.7 [+1.5, +5.8] | -8.1 [-11.1, -5.1] * | s13 -6.1, s14 -8.2, s15 -10.0 |
| c13 − o07 | fall | +0.0 [-0.5, +0.5] | -0.1 [-0.5, +0.3] | +0.1 [-0.5, +0.8] | s13 +0.2, s14 -0.4, s15 +0.6 |
| c13 − base | stable | -2.3 [-4.4, -0.2] | +2.6 [+0.4, +4.9] | -4.9 [-8.0, -2.0] * | s13 -5.1, s14 -5.8, s15 -4.0 |
| o07 − base | stable | +1.8 [-0.2, +3.8] | -1.3 [-3.3, +0.7] | +3.1 [+0.3, +5.9] * | s13 +3.6, s14 +0.9, s15 +4.9 |
| co − base | stable | -1.3 [-3.5, +0.8] | +2.9 [+0.7, +5.0] | -4.2 [-7.2, -1.2] * | s13 -4.7, s14 -4.0, s15 -3.9 |
| co − c13 | stable | +1.0 [-0.7, +2.7] | +0.3 [-1.8, +2.3] | +0.7 [-1.8, +3.3] | s13 +0.4, s14 +1.8, s15 +0.1 |
| co − o07 | stable | -3.1 [-5.4, -0.8] | +4.2 [+2.2, +6.2] | -7.3 [-10.3, -4.5] * | s13 -8.3, s14 -4.9, s15 -8.8 |
| s06 − base | stable | +2.2 [-0.0, +4.6] | +1.8 [-0.4, +4.1] | +0.4 [-2.8, +3.6] | s13 -0.7, s14 +0.7, s15 +1.3 |
| s085 − base | stable | -4.1 [-6.3, -1.9] | -3.7 [-5.9, -1.5] | -0.4 [-3.5, +2.7] | s13 +0.0, s14 -1.3, s15 +0.1 |
| co − c13 − o07 + base (interaction) | stable | -0.8 [-3.5, +1.9] | +1.6 [-1.3, +4.4] | -2.4 [-6.0, +1.3] | |

(* flagged: |estimate| ≥ 3 pp, interval excludes 0). Best of base/c13/o07/co: MuJoCo o07, Isaac co. co beats both single changes: MuJoCo False, Isaac True.

###### v13

| setting | stable MJ % | stable IS % | early lift MJ % | early lift IS % | fall MJ % | fall IS % |
|---|---|---|---|---|---|---|
| base | 42.0 | 44.3 | 61.9 | 47.7 | 0.2 | 1.0 |
| c13 | 40.3 | 45.5 | 59.0 | 48.8 | 0.1 | 1.0 |
| o07 | 44.0 | 43.2 | 60.1 | 45.7 | 0.2 | 1.2 |
| co | 42.2 | 43.5 | 57.5 | 48.1 | 0.2 | 1.4 |
| s06 | 41.9 | 43.1 | 52.2 | 42.1 | 0.2 | 1.2 |
| s085 | 40.5 | 41.7 | 63.8 | 48.4 | 0.2 | 0.9 |

| contrast | outcome | E MuJoCo | E Isaac | C = MJ − IS | per seed C |
|---|---|---|---|---|---|
| c13 − o07 | stable | -3.7 [-5.8, -1.7] | +2.3 [+0.1, +4.5] | -6.0 [-9.1, -3.0] * | s13 -7.2, s14 -2.9, s15 -7.9 |
| c13 − o07 | early | -1.1 [-3.5, +1.3] | +3.0 [+0.9, +5.1] | -4.1 [-7.2, -1.0] * | s13 -5.9, s14 -5.4, s15 -1.1 |
| c13 − o07 | fall | -0.1 [-0.3, +0.1] | -0.2 [-0.5, +0.2] | +0.1 [-0.3, +0.5] | s13 +0.4, s14 -0.2, s15 +0.1 |
| c13 − base | stable | -1.7 [-3.8, +0.5] | +1.2 [-0.8, +3.3] | -2.9 [-5.8, +0.1] | s13 -3.8, s14 -2.9, s15 -1.9 |
| o07 − base | stable | +2.1 [+0.3, +3.8] | -1.1 [-3.1, +1.0] | +3.2 [+0.6, +5.7] * | s13 +3.4, s14 +0.0, s15 +6.1 |
| co − base | stable | +0.3 [-1.9, +2.5] | -0.8 [-3.0, +1.4] | +1.0 [-1.9, +3.9] | s13 +3.1, s14 -1.3, s15 +1.3 |
| co − c13 | stable | +1.9 [+0.1, +3.8] | -2.0 [-3.8, -0.2] | +3.9 [+1.3, +6.6] * | s13 +6.9, s14 +1.7, s15 +3.1 |
| co − o07 | stable | -1.8 [-3.9, +0.3] | +0.3 [-1.8, +2.4] | -2.1 [-5.1, +0.9] | s13 -0.3, s14 -1.3, s15 -4.8 |
| s06 − base | stable | -0.0 [-2.2, +2.2] | -1.2 [-3.5, +1.2] | +1.1 [-2.0, +4.3] | s13 +3.7, s14 -0.8, s15 +0.5 |
| s085 − base | stable | -1.5 [-3.4, +0.4] | -2.6 [-4.8, -0.3] | +1.1 [-1.9, +4.1] | s13 -0.7, s14 +0.8, s15 +3.1 |
| co − c13 − o07 + base (interaction) | stable | -0.2 [-2.7, +2.4] | -0.9 [-3.5, +1.6] | +0.7 [-2.9, +4.4] | |

(* flagged: |estimate| ≥ 3 pp, interval excludes 0). Best of base/c13/o07/co: MuJoCo o07, Isaac c13. co beats both single changes: MuJoCo False, Isaac False.

###### Registered tests

- H1: v17b -7.3 [-10.3, -4.2]; v19c -8.8 [-11.7, -5.9]; v15 -8.1 [-11.3, -5.0]; v13 -6.0 [-9.1, -3.0] — n_flagged_negative 4; pass True
- H2: v17b +2.1 [-1.6, +5.8]; v19c -2.0 [-5.6, +1.7]; v15 -2.4 [-6.0, +1.3]; v13 +0.7 [-2.9, +4.4] — n_flagged 0
- H3: v17b -9.2 [-12.6, -5.8]; v19c -8.1 [-11.6, -4.6]; v15 -8.1 [-11.1, -5.1]; v13 -4.1 [-7.2, -1.0] — n_flagged_negative 4; pass True
- H4: v17b/s06 -3.1 [-6.4, +0.1]; v17b/s085 +1.7 [-1.2, +4.8]; v19c/s06 -1.2 [-4.2, +1.8]; v19c/s085 +2.9 [-0.3, +6.1]; v15/s06 +0.4 [-2.8, +3.6]; v15/s085 -0.4 [-3.5, +2.7]; v13/s06 +1.1 [-2.0, +4.3]; v13/s085 +1.1 [-1.9, +4.1] — flagged 0 of 8

###### Decision test (protocol section 5; 20 adopt-or-keep decisions, 3 folds each)

| policy | candidate | qualifying (3 seeds, both engines ≥ +2 pp) | MJ base→cand % | IS base→cand % | agree_pilot loss (adopt) | keep_base loss (adopt) | prior loss (adopt) | agree_full loss (adopt) | minimax_full loss (adopt) | adaptive39 loss (adopt) |
|---|---|---|---|---|---|---|---|---|---|---|
| v17b | c13 | no | 39.5→36.7 | 45.3→49.9 | 4.65 (0%) | 4.65 (0%) | 2.86 (100%) | 4.65 (0%) | 3.79 (67%) | 4.27 (33%) |
| v17b | o07 | no | 39.5→39.3 | 45.3→45.3 | 0.79 (36%) | 0.50 (0%) | 0.50 (0%) | 0.91 (33%) | 0.91 (33%) | 0.62 (10%) |
| v17b | co | no | 39.5→36.9 | 45.3→48.3 | 3.06 (0%) | 3.06 (0%) | 3.06 (0%) | 3.06 (0%) | 3.04 (67%) | 3.08 (12%) |
| v17b | s06 | no | 39.5→39.7 | 45.3→48.6 | 2.01 (46%) | 3.66 (0%) | 0.54 (100%) | 1.20 (67%) | 0.54 (100%) | 1.95 (69%) |
| v17b | s085 | no | 39.5→37.9 | 45.3→41.9 | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.02 (0%) |
| v19c | c13 | no | 41.9→39.8 | 48.2→51.8 | 3.58 (0%) | 3.58 (0%) | 2.08 (100%) | 3.58 (0%) | 2.99 (67%) | 3.38 (37%) |
| v19c | o07 | no | 41.9→43.3 | 48.2→46.5 | 1.44 (11%) | 1.33 (0%) | 1.33 (0%) | 1.33 (0%) | 1.86 (33%) | 1.40 (5%) |
| v19c | co | no | 41.9→42.0 | 48.2→52.9 | 3.38 (32%) | 4.62 (0%) | 4.62 (0%) | 3.34 (33%) | 0.05 (100%) | 0.11 (99%) |
| v19c | s06 | yes | 41.9→44.7 | 48.2→52.2 | 0.40 (90%) | 3.97 (0%) | 0.00 (100%) | 0.00 (100%) | 0.00 (100%) | 0.00 (100%) |
| v19c | s085 | no | 41.9→39.3 | 48.2→42.7 | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) |
| v15 | c13 | no | 38.6→36.3 | 42.0→44.6 | 2.64 (0%) | 2.64 (0%) | 2.31 (100%) | 2.64 (0%) | 2.93 (33%) | 2.67 (9%) |
| v15 | o07 | no | 38.6→40.5 | 42.0→40.7 | 1.76 (32%) | 1.82 (0%) | 1.82 (0%) | 1.82 (0%) | 1.82 (67%) | 1.84 (8%) |
| v15 | co | no | 38.6→37.3 | 42.0→44.9 | 2.90 (0%) | 2.90 (0%) | 2.90 (0%) | 2.90 (0%) | 1.30 (100%) | 2.71 (12%) |
| v15 | s06 | no | 38.6→40.9 | 42.0→43.8 | 0.80 (68%) | 2.25 (0%) | 0.00 (100%) | 0.96 (67%) | 0.00 (100%) | 0.93 (67%) |
| v15 | s085 | no | 38.6→34.6 | 42.0→38.3 | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) | 0.00 (0%) |
| v13 | c13 | no | 42.0→40.3 | 44.3→45.5 | 1.20 (0%) | 1.20 (0%) | 1.66 (100%) | 1.20 (0%) | 1.90 (67%) | 1.27 (6%) |
| v13 | o07 | no | 42.0→44.0 | 44.3→43.2 | 1.72 (34%) | 2.08 (0%) | 2.08 (0%) | 1.68 (33%) | 1.07 (100%) | 2.00 (9%) |
| v13 | co | no | 42.0→42.2 | 44.3→43.5 | 0.83 (36%) | 0.34 (0%) | 0.34 (0%) | 0.85 (33%) | 1.24 (67%) | 0.42 (6%) |
| v13 | s06 | no | 42.0→41.9 | 44.3→43.1 | 0.67 (21%) | 0.23 (0%) | 1.37 (100%) | 0.93 (33%) | 1.56 (67%) | 0.35 (6%) |
| v13 | s085 | no | 42.0→40.5 | 44.3→41.7 | 0.45 (10%) | 0.15 (0%) | 0.15 (0%) | 0.15 (0%) | 0.15 (0%) | 0.20 (2%) |

| procedure | mean loss pp | harmful adoptions | missed improvements | adopts | lane-min per decision |
|---|---|---|---|---|---|
| agree_pilot | 1.61 | 0.016 | 0.014 | 0.21 | 47 |
| keep_base | 1.95 | 0.000 | 0.067 | 0.00 | 0 |
| prior | 1.38 | 0.167 | 0.000 | 0.40 | 0 |
| mj_only | 1.53 | 0.033 | 0.000 | 0.38 | 18 |
| is_only | 1.14 | 0.233 | 0.017 | 0.58 | 114 |
| agree_full | 1.56 | 0.017 | 0.017 | 0.20 | 132 |
| minimax_full | 1.26 | 0.167 | 0.000 | 0.58 | 132 |
| minimax_pilot | 1.32 | 0.165 | 0.009 | 0.53 | 47 |
| adaptive39 | 1.36 | 0.051 | 0.016 | 0.25 | 104 |

Verdict for agree_pilot: a_loss True, b_cost True, c_harm True, d_beats_keep True, e_missed True, qualifying_decisions 1, qualifying_rows 4, missed_share_on_qualifying_rows 0.21499999999999997, verdict inconclusive (fewer than 3 qualifying decisions), adv_over_keep_pp 0.33573404947916696, adv_over_keep_excl_v17b_s06_pp 0.26621179413377183, adv_by_family_pp {'grip-old': 0.003712972005208426, 'grip-new': 0.18924967447916696, 'arm-new': 0.7409973144531248}

<a id="step40"></a>

#### Step 40 · the "both engines must agree" rule on new decisions, and the 2 × 2 grip design · registered · Dec 21–22, 2026

User (Dec 21): "for now forget the paper for later, do this last tests and then we can think if we should start writing … write everything in the note in detail and prepare the message for the reviewer". [Protocol](output/vla/q40/protocol.md) · queue `output/vla/q40/queue.sh` · analysis `scripts/vla/q24/analyze_q40.py` (written and dry-run on a mock built from Step 39 traces before any Step 40 data; thresholds not changed after the dry run). · [Reviewer message](output/vla/q40/reviewer_message_40.md) (response to the Step 39 review + this design; results to be added).

**Why this test, in plain words.** Step 39 showed the problem: for three related policies, MuJoCo and Isaac recommend opposite grip settings. Two things were still missing before we can say what to *do* about it.
1. *A method.* The review found, after seeing Step 39, a simple rule: test in MuJoCo, take a small Isaac sample, adopt a change only if both engines prefer it, otherwise keep the current controller. It looked best and cost about a third of full two-engine testing. But it was chosen after seeing the data, and Step 39 had only one change that clearly helped in both engines. So we could not tell whether the rule finds real improvements or just refuses everything. Step 40 fixes the rule in advance and gives it 20 new adopt-or-keep decisions, some likely to help (arm speed 0.6) and some likely to hurt (0.85).
2. *Mechanism.* Faster closing and slower opening were never combined. The 2 × 2 design (base, c13, o07, both) tells whether the engines disagree about closing, about opening, or about how they interact. The review's early-lift measure (sustained lift by 2 s) is a frozen secondary outcome.

**Design.** v17b, V19c, v15, v13 × base / c13 / o07 / co (closing ×1.3 + opening ×0.7) / s06 (arm speed 0.6) / s085 (0.85) × both engines × four objects × fresh seeds 13–15 (checked unused; old `run_s13_*` files are VLA Step 13 logs) × 2 runs = 1,152 runs, ≈20 h. 3,072 episodes per setting per engine per policy. No pilot (all policies and flags ran in Steps 37/39). The estimate grew from the ≈15 h I gave the user because three seeds are needed: each decision is chosen on one seed and judged on the other two (2,048 episodes), which makes the harm and missed-improvement labels less noisy than a one-seed judge.

**Registered.** H1: C(c13 − o07) negative and flagged in ≥ 3 of 4 policies. H2: engine difference of the 2 × 2 interaction (co − c13 − o07 + base), flagged count. H3: C(c13 − o07) on sustained close lift by 2 s, negative and flagged in ≥ 3 of 4. H4: s06 and s085 vs base, flagged count. Decision test: 20 decisions (4 policies × 5 candidates), three folds. `agree_pilot` (all 1,024 MuJoCo + a 256-episode Isaac pilot per arm, adopt iff the candidate is better in both) against keep-base, prior (c13, s06), MuJoCo-only, Isaac-only, agree-full, minimax-full, minimax-pilot and Step 39's adaptive rule. "Useful" needs: loss ≤ minimax-full + 0.5 pp, cost ≤ 60% (structural 35.5%), harmful adoptions ≤ minimax-full, loss below keep-base, and ≤ 50% missed improvements where one exists. **Inconclusive if fewer than 3 of 20 decisions are qualifying** (both engines ≥ +2 pp over base on all three seeds). Always reported: the advantage over keep-base without the v17b s06 decision, and per family.

**User, Dec 22 (while it ran):** Step 40 is the last step of this kind. "from here we should move, I don't want more test just to prove something." So its results close the sim-disagreement line: write them up in full, then move on; do not propose further confirmation runs.

**Frozen 22:49 Dec 21 (SHA-256).** Protocol `65551febb4ae8ea99562f5170ebfa8b6713402df3ce0087117bdf4fffc7d3f7f`; queue `a03bf8dbad1c3057db668bae652c5ec4febc087251580acf1622d7f269aa4e70`; analysis `1be62d7575a3d72d82834763c76f9336fdf15fdf3b6d9b87b3e05c0678e767fc`; `predictor_scoring.py` `7050713c3f05aa68dc98c45931a33db8fd767be7f8263467acf11b3d1f973aee`; common scorer `analyze_q31b3.py` `9f17b358d86a4a0172ecef8e434268919f660ed47c1740de5fc3b9db73734824`.

**My predictions (before data).** H1 passes (V19c the weakest). H2: no reliable engine difference in the interaction for most policies (60%). H3 passes. H4: s06 helps v17b in both engines; s085 mildly hurts. agree_pilot: lower loss than keep-base and few harmful adoptions; a 50% chance of "inconclusive" for lack of qualifying decisions.

**Interim check, Dec 22 09:17 (seed 13 complete, 615/1,152 runs, 0 FAILED).** A sanity look only, asked by the user (check each batch as it arrives): all 48 policy × engine × setting cells are complete, success 37–56%, falls under 4%, every seed-13 log starts with its command line, no error lines. These one-seed numbers are not registered results. Nothing was changed after seeing them, and the run continues to all three seeds.

**Interim check, Dec 22 12:02 (seed 14 complete, 772/1,152 runs, 0 FAILED).** Same sanity look: all 48 cells complete, success 34–52%, falls 0–5%, every log starts with its command line, no error lines. q40 19 GB, a 20 GB write test passed. Nothing changed.

<a id="review-39-dec21"></a>

#### Independent review of Step 39 · 21 December 2026

**Decision.** Continue the research question and start writing. Keep the manipulation reference at v17b 5400 + look_raise_abs + done_hold. No controller change follows from this benchmark. The result I would lead with is that **the same two grip settings change rank across MuJoCo and Isaac in three related checkpoints, and the difference is already measurable early in lifting**. We have strong evidence of sensitivity to the two simulation setups. We still need evidence that we can make better engineering decisions because of it. I would spend the next evaluation budget on that distinction, without resuming training yet.

**Scope and provenance.** This is a separate review of the [as-run results](#step39-results), [frozen protocol](output/vla/q39/protocol.md), [queue](output/vla/q39/queue.sh), [analysis](scripts/vla/q24/analyze_q39.py), [common outcome](scripts/vla/q24/analyze_q31b3.py), [report](output/vla/q39/report/report.md), [fold data](output/vla/q39/report/summary.json) and [reviewer questions](output/vla/q39/reviewer_message_39.md). The protocol and verdict below remain as recorded. All extra contrasts, timing checks, exclusions and candidate procedures in this review are **exploratory**. I used read-only CPU analysis of existing files on Denver. No simulator, training, export, policy edit or job launch. No privileged state enters the controller. True object trajectories are used only for offline evaluation. Actual deployment would require independently validated real-camera or human scoring.

##### What I independently verified

- All four SHA-256 values match the [recorded freeze](#step39). All 720 expected traces were present, with no FAILED lines in the four lane logs. I checked the commands for the expected checkpoint/export, object, seed, speed, grip rates, engine flags and corresponding Isaac start file. The stored base run-1 start arrays matched exactly across checkpoints. In every run-1 trace the extrema of the live fourth hand target increments matched the intended closing/opening steps within 0.000001 (base 0.050/0.050, c13 0.065/0.050, o07 0.050/0.035). These are **command limits**. Neither an exact physical finger velocity nor a measured time of first contact follows from them.
- I independently reconstructed the stable labels for **92,160 episode records** from the NPZ arrays, without calling the project scorer. All 30 cell rates and 18 contrasts agreed with the report, including both engine effects and their difference (bootstrap interval endpoints checked within 0.033 pp). I also reproduced the adaptive loss, harm, escalation and change frequency in all 12 rows from the raw outcomes with the frozen random streams. Checking hashes verifies the present files against the recorded values. It cannot certify every dependency or the date of the original freeze.
- A cell has 3,072 records but only 256 seed/layout indices, four objects and three repeats. Use the paired layout bootstrap within each seed (10,000 draws, RNG 3900). The common score drops the reset sample, uses a live rise >3 cm with grasp distance <6 cm at least once, requires survival without a fall, and checks final distance <4 cm from the **initial** plate centre, hand distance >8 cm, height 1–6.5 cm and movement ≤5 mm relative to the final pose over the last 11 samples. This is a proxy for a stable placement in the single-object test. It cannot track a displaced plate and it is separate from language-conditioned “both kept” on two-object scenes.
- Nominal start files agree, but a recorded tick already includes dynamics. I found first-sample horizontal object displacement from the start file as high as 5.05 mm in MuJoCo and 16.61 mm in Isaac. Restricting to the 1,003 of 1,024 seed/layout/object combinations within 1 mm in **every** engine, policy, setting and repeat gave C of −9.60, −6.21, −6.08 pp in v17b/v15/v13 order. Keep all records in the primary. This sensitivity check uses a post-start observation and only addresses those initial displacements. The data cannot isolate a particular contact solver from the rest of the two systems.

##### What the main result establishes

c13 raises the closing limit by 30% with nominal opening. o07 reduces the opening limit by 30% with nominal closing. E is the percentage-point difference in stable finish, c13 minus o07. C is E in MuJoCo minus E in Isaac. Negative C means c13 fares relatively better in Isaac. The count order below is c13 / o07, out of 3,072 each.

| Frozen policy | MuJoCo counts and E | Isaac counts and E | C with 95% interval | C by seed 11 / 12 |
|---|---:|---:|---:|---:|
| v17b | 1,143 / 1,250 (−3.48) | 1,564 / 1,376 (+6.12) | −9.60 [−12.73, −6.51] | −9.4 / −9.8 |
| v15 | 1,141 / 1,267 (−4.10) | 1,348 / 1,274 (+2.41) | −6.51 [−10.03, −3.03] | −4.3 / −8.7 |
| v13 | 1,254 / 1,340 (−2.80) | 1,393 / 1,294 (+3.22) | −6.02 [−9.51, −2.47] | −6.4 / −5.7 |

1. H1 and both H2 tests pass as written. In **all six policy × seed cells**, MuJoCo ranks o07 higher and Isaac ranks c13 higher. The v15 Isaac interval is [0.00, +4.79] up to numerical roundoff. Say “opposite observed rankings in all three policies” and reserve “each engine separately resolves the winner at 95%” for v17b and v13 at nominal, unadjusted coverage. A significant interaction alone does not establish two significant wins. The 3 pp flag applies to the estimate. It is not a lower confidence bound on the magnitude.
2. The smallest absolute C after dropping any one geometry was 8.33, 5.08 and 4.95 pp respectively. All 12 policy × object estimates were negative, ranging from −13.41 to −0.52. Re-scoring at 3 cm gave −8.95, −6.64, −4.30, and at 5 cm gave −9.57, −6.97, −7.00. The finding is not driven solely by a tall cylinder or a particular radius. No claim that every object individually shows a reliable reversal.
3. The paired differences in C were v17b minus v15 −3.09 [−7.55, +1.30], v17b minus v13 −3.58 [−8.24, +1.11], and v15 minus v13 −0.49 [−5.44, +4.36]. We cannot conclude that later training amplifies the effect. Equivalence is also untested. The checkpoints descend from the same training line and share the new scenes. Count the initial selection on seed 4 and **four subsequent v17b cohorts** (35A2, 36, 37, 39). The seven fresh policy/cohort estimates include shared layouts and related policies. They are not seven independent replications. V19c remains a relevant weaker case.
4. Two of six H3 contrasts flag. Both engines strongly disfavor the fast limit of 1.0 versus 0.75. v17b differs in magnitude. For v15, slowing to 0.5 has opposite point signs and C = −4.9 [−8.7, −1.2], although MuJoCo's own interval spans zero. I would remove the general advice that kinematic limits can safely be tuned in either simulator. The data support rejecting **this fast setting here**. A new task, speed or controller could change that decision.
5. The 9.6 pp number is a difference of effects. For v17b choosing the other engine's grip winner costs an estimated 3.48 pp in MuJoCo or 6.12 pp in Isaac on these scenes. It is neither a 9.6 pp improvement to the robot nor a measured hardware loss. Keeping base is also an option. No engine is established as the hardware reference.

##### New timing check using the recorded trajectories

I asked when the discrepancy first becomes practically visible, without selecting on success, first contact or reaching a stage. For each episode define a sustained close lift as **six consecutive live samples** with object height >3 cm above its own first sample and grasp distance <6 cm at every sample. Six samples at 50 Hz span 100 ms. For the 2 s column the entire window must fit in the first 100 samples. A failed or ended episode without such a window scores zero. This stricter diagnostic differs from the original Step 35 lift measure. Entry uses the standard one-sample lift followed by or coinciding with a visit within 4 cm. Every column uses all episodes and reports C(c13 − o07) in pp.

| Policy | Sustained close lift by 2 s [95%] | Sustained close lift anytime [95%] | Any standard lift | Entry | Stable | Fall |
|---|---:|---:|---:|---:|---:|---:|
| v17b | −7.91 [−11.13, −4.56] | −8.63 [−11.95, −5.31] | −8.20 | −7.55 | −9.60 | −0.72 |
| v15 | −6.41 [−10.25, −2.54] | −6.84 [−10.22, −3.39] | −5.89 | −7.52 | −6.51 | −0.29 |
| v13 | −4.00 [−7.36, −0.62] | −5.05 [−8.24, −1.82] | −6.18 | −4.72 | −6.02 | +0.20 |

This moves my attention to acquisition. A pure end-of-episode scoring or release explanation is hard to reconcile with the early gap. Yet “the fingers slip at first contact” is unproven. Object rise plus hand proximity is only a proxy. The events overlap and these numbers cannot be added or turned into a causal percentage. The early cutoff was examined after the results. A slower approach could change this metric even if final success is unchanged.

**A more useful clue than the headline alone.** Against base, C for faster closing on sustained close lift was −8.95 / −5.24 / −8.30, versus −5.31 / −3.74 / −2.67 at stable finish. For slower opening it was −0.33 / +1.60 / −3.26 on sustained close lift, versus +4.30 / +2.77 / +3.35 at finish. Opening is possible during retries too. The two settings can diverge at different stages. This makes a phase-specific test worthwhile. It does not prove which physical mechanism is responsible. For subsequent analysis use matched command and encoder trajectories first. The legacy MuJoCo contact flags and Isaac hand-force threshold have different meanings, so I would avoid comparing their raw first-contact timestamps directly.

##### The decision study changes my recommendation

The registered negative result stands. The cost uses estimated lane time from earlier logs, not measured wall time for a deployed adaptive scheduler. Full = 297.216 lane-min per three-setting decision. The pilot alone costs 35.47% of full. Completing two Isaac arms adds 43.02% of full each time, so the 60% cap allows escalation at most **57.03%** of the time. Actual escalation was **78.17%** and estimated cost 205.36 lane-min (69.1%). Spending more to learn a winner when the candidates are practically tied is expensive.

| Family, six selection/evaluation rows each | Keep-base loss | Both-full loss | Adaptive loss | Adaptive escalation | Adaptive changes setting |
|---|---:|---:|---:|---:|---:|
| Grip | 2.63 | 3.16 | 2.74 | 93.75% | 7.83% |
| Arm | 2.51 | 1.19 | 1.21 | 62.58% | 48.83% |

- Loss here means the larger of the two shortfalls to that engine's best option on the other seed. **The adaptive method spends the most on grip, almost always keeps base there, and gets its average gain over base from arm decisions.** The hardest disagreement is precisely where a confident, low-regret change may not exist. Requiring pick stability and limiting downside are different goals.
- **Correction to the prior explanation below.** The 4/12 harmful choices are real. All four occur on evaluation seed **12**, all in MuJoCo, against the 2 pp guard. They were v17b c13 −2.93, v15 c13 −4.17, v15 slow −2.02 and v13 slow −2.67. v13 c13 scored −1.63 and −0.98 across the two folds, so it did **not** cross the guard. On seed 11 there were zero prior harms. These results warrant caution about copying old choices, without establishing a stable one-third risk on future policies.
- The adaptive method changes the setting in 28.33% of selection orders. Its 3.00% harm is per decision, about **10.6% among changes**. Always keeping base gives zero harm by definition. There is only one of 12 evaluation rows with a setting that improves at least 2 pp in both engines (v17b slow on seed 11). The benchmark barely tests whether a conservative method misses real opportunities. The two folds exchange seeds, and 200 random orders simulate sampling variation. They do not create 2,400 independent decisions.

##### A simpler candidate I tried offline after reading the results

**Use the cheap pilot to ask whether a change is justified.** Select the highest stable-finish rate separately in each simulator. Change only when the two winners agree. Otherwise keep base. Same selection data as the adaptive first stage, all 1,536 MuJoCo and 384 Isaac records per setting. No escalation or fitted threshold. This procedure was chosen after seeing Step 39. Treat it as a new baseline requiring validation.

| Rule | Mean loss pp | Estimated cost relative to full | Harm per decision | Changes setting |
|---|---:|---:|---:|---:|
| Keep base | 2.57 | 0% | 0% | 0% |
| Registered both-full | 2.18 | 100% | 8.33% | 41.67% |
| Registered adaptive | 1.98 | 69.1% | 3.00% | 28.33% |
| Pilot, pick minimum worst loss immediately | 2.21 | 35.5% | 16.38% | 58.04% |
| **Pilot, require same winner** | **1.94** | **35.5%** | **0% observed** | **18.75%** |
| Same winner using all data on selection seed | 1.87 | 100% | 0% observed | 16.67% |

**How to reproduce.** Use the [frozen analysis](scripts/vla/q24/analyze_q39.py) loop order v17b, v15, v13 × F1, F2 × select seed 11, 12. Keep its candidate ordering with base first and its run/object/layout flattening. For each of 200 orders take the first 384 indices from `np.argsort(ro.random(1536))` with a single `default_rng(3901)` stream, shared across settings in that row. Let m and i be the separate argmax indices of full MuJoCo and sampled Isaac rates, ties to the first option. Score `m if m == i else 0` using the untouched opposite seed and the registered loss, harmful and missed definitions. Average orders within each row, then the 12 rows equally. For full agreement replace 384 by 1,536. For the pilot minimum-loss comparison use the original initial pick before escalation.

**Why I would test it, and why I would not adopt it yet.** The pilot agreement rule keeps base on 94% of grip orders. Its grip loss is 2.69 pp versus 2.63 for doing nothing. Its arm loss is 1.20 pp and it misses the one qualifying improvement in 17/200 orders for that row (0.71% of orders overall). All its changes were either v17b slow or o07 for v15/v13. The small mean loss advantage over adaptive (0.034 pp) is immaterial. The attraction is simplicity and lower cost. The serious weakness is that most of the apparent value comes from one arm decision. Zero observed harm here is no safety guarantee. Agreement can also reflect shared modeling errors. The frozen adaptive verdict stays negative even though this new comparison looks promising.

##### Answers to the reviewer and suggested order

1. **Write the empirical paper now.** Lead with one question. *When a team tunes a frozen manipulation policy in simulation, will a second simulator recommend the same controller change, and can replay reveal the risk?* Show a matched rollout diagram, a plot of both engine effects with zero lines, an early-lift-to-finish plot, the Step 35–37 replay/hand-over comparison, and cost versus loss with adoption and harm alongside. Distinguish the replay comparisons. The earlier c13 versus c07 hand-over study and the c13 versus o07 decision use different alternatives. In 36–37 balanced replay attenuated the v17b gap while retaining the two point-estimate directions. Step 39 had no replay arm. Avoid saying replay chose the wrong grip winner or that replay attenuation was replicated in v15/v13.
2. **CoRL assessment.** Strong workshop material and a credible empirical main-track direction. I would still want one prospective test outside this shared lineage or a convincingly isolated mechanism before relying on the main-track case. A different architecture is one route, not a formal requirement. A new random seed from v17b is still related. Fresh initialization with no inherited weights tests training lineage. An independent controller or another manipulation task tests broader scope. I would prioritize a genuinely different feedback controller that can already solve the task over more v17b refinements.
3. **Position the novelty precisely.** An earlier shorthand in these notes understates prior work. [SIMPLER, p. 8 and Table 9](https://jiajunwu.com/papers/simpler_corl.pdf) already repeated the Google Robot evaluation in Isaac Sim alongside SAPIEN and found similar aggregate correlations with real performance. [TwinTrial](https://arxiv.org/abs/2612.26425) already examines paired replay, closed-loop evaluation and trial agreement for learned world models against real trials. Our strongest distinction is a **within-checkpoint intervention** tested with matched starts across two simulator stacks, including how the estimated effect changes when live feedback resumes. Similar overall rankings and local reversals can coexist. This is a focused positioning check, not a priority claim or an exhaustive literature review.
4. **Next scientific experiment, if approved.** Keep the exact c13 versus o07 comparison and stable finish as primary. Add the missing combination, faster closing **and** slower opening, to base, c13 and o07 on fresh layouts. This completes a 2 × 2 experiment. Within each engine estimate interaction = combined − c13 − o07 + base. Compare that interaction across engines directly. Freeze a secondary early metric (the 100 ms close lift by 2 s above), an end metric and falls before launch. The combined setting is a diagnostic. Under simple additivity the estimated v17b change from base is only +0.94 / +1.95 pp in MuJoCo / Isaac, with mixed signs for the ancestors. Do not promise a performance gain or put it on hardware. If resources permit only one substantial extension, prioritize a fresh independent controller on the exact grip decision over repeating the same three checkpoints. Size the new test for its own interaction precision. Two thousand episodes is not a universal minimum.
5. **Next decision experiment.** Freeze the 384-episode agreement rule now as a candidate, keep the current adaptive rule unchanged as a comparator, and include base, prior, equal-cost pilot minimum-loss, single-engine and full two-engine baselines. Use genuinely new decision families with opportunities to improve as well as risks, plus untouched evaluation layouts. Select the decision list before measuring effects. Report separate family results and average only across independent problems. Use the existing ≤60% cost, ≤0.5 pp excess loss and harm guards, plus a predeclared requirement to improve on keeping base and a cap on missed opportunities. Require enough qualifying improvements to assess that cap or declare the test inconclusive. If it mainly refuses changes or gains vanish outside v17b slow, drop the method claim and publish the empirical result. I would not change the stability threshold on these results.
6. **Practical direction for Kiefer and eventual transfer.** The useful deliverable is a reproducible controller comparison that identifies configurations worth hardware time and records unresolved cases. A simulator disagreement prioritizes a future paired physical test. Agreement permits further validation, never automatic deployment. A future robot test should log timestamped commands, encoders, camera observations and independent outcome labels on matched trials. For now keep simulation-only scope, the existing task reference, and the same sensor boundary. No new run has been scheduled by this review.

<a id="step39-results"></a>

#### Step 39 results and my opinion · Dec 21, 2026 (analysis 21:45–21:54)

[Report](output/vla/q39/report/report.md) · `summary.json` · `analyze_out.txt` · [protocol](output/vla/q39/protocol.md) · [design and predictions](#step39). · [Reviewer message](output/vla/q39/reviewer_message_39.md).

**Validity.** 720/720 runs (09:13–21:39), 0 FAILED lines, 0 missing traces, 0 command lines that do not match their policy, setting, flags and v17b start file (checked by the analysis, and separately on seed 11 at 15:30). SHA-256 of protocol, queue, analysis and `predictor_scoring.py` unchanged at analysis time. 18 GB on disk.

**Stable finish rates (%, MuJoCo / Isaac, seeds 11–12 pooled, 3,072 episodes per cell).**

| setting | v17b | v15 | v13 |
|---|---|---|---|
| base (speed 0.75) | 38.5 / 46.9 | 39.5 / 42.5 | 42.1 / 44.0 |
| o07 (opening ×0.7) | 40.7 / 44.8 | 41.2 / 41.5 | 43.6 / 42.1 |
| c13 (closing ×1.3) | 37.2 / 50.9 | 37.1 / 43.9 | 40.8 / 45.3 |
| slow (0.5) | 40.7 / 51.0 | 38.0 / 45.9 | 40.3 / 43.3 |
| fast (1.0) | 32.6 / 35.4 | 31.6 / 35.1 | 36.8 / 37.7 |

**Registered tests** (C = effect in MuJoCo − effect in Isaac, pp, 95% paired layout bootstrap, 10,000 draws).

| policy | contrast | E MuJoCo | E Isaac | C | result |
|---|---|---|---|---|---|
| v17b | c13 − o07 | −3.5 [−5.9, −1.1] | +6.1 [+3.6, +8.6] | **−9.6 [−12.7, −6.5]** | H1 PASS (5th replication; per seed −9.4, −9.8) |
| v15 | c13 − o07 | −4.1 [−6.6, −1.7] | +2.4 [−0.0, +4.8] | **−6.5 [−10.0, −3.0]** | H2 PASS, same sign (per seed −4.3, −8.7) |
| v13 | c13 − o07 | −2.8 [−5.4, −0.2] | +3.2 [+0.8, +5.8] | **−6.0 [−9.5, −2.5]** | H2 PASS, same sign (per seed −6.4, −5.7) |
| v17b | slow − base | +2.2 [−0.6, +4.9] | +4.2 [+1.3, +6.9] | −2.0 [−5.8, +1.9] | H3 not flagged |
| v17b | fast − base | −5.8 [−8.3, −3.4] | −11.4 [−14.0, −8.9] | **+5.6 [+2.2, +9.0]** | H3 flagged (same direction, different size) |
| v15 | slow − base | −1.6 [−4.3, +1.1] | +3.4 [+0.5, +6.2] | **−4.9 [−8.7, −1.2]** | H3 flagged (opposite point signs) |
| v15 | fast − base | −7.9 [−10.8, −5.0] | −7.4 [−10.0, −4.8] | −0.5 [−4.2, +3.1] | H3 not flagged |
| v13 | slow − base | −1.8 [−4.4, +0.8] | −0.7 [−3.4, +2.0] | −1.1 [−4.7, +2.4] | H3 not flagged |
| v13 | fast − base | −5.3 [−8.0, −2.6] | −6.3 [−9.0, −3.5] | +1.0 [−2.8, +4.8] | H3 not flagged |

- Kill criterion **not triggered** (3 flags outside v17b).
- Descriptive (not registered): in all three policies MuJoCo prefers slower opening (E(c13 − o07) −2.8 to −4.1, every interval below 0) and Isaac prefers faster closing (+2.4 to +6.1; v15's interval touches 0). So **the two engines recommend opposite grip settings for all three policies.** Simple average over the three: MuJoCo −3.5, Isaac +3.9, C −7.4. o07 − base is flagged for v17b (+4.3) and v13 (+3.4), not v15 (+2.8).
- Arm speed: both engines agree that fast (1.0) is clearly worse for every policy (−5 to −11 pp), and differ in size only for v17b. Slow (0.5) is mixed and small, flagged only for v15.

**Decision procedures** (protocol §5; 3 policies × 2 families × 2 folds = 12 selections; loss = larger shortfall to each engine's best on the evaluation seed).

| procedure | mean loss pp | harmful adoptions | missed improvements | lane-min per decision |
|---|---|---|---|---|
| base (keep incumbent) | 2.57 | 0.00 | 0.08 | 0 |
| prior (c13 / slow) | 2.29 | 0.33 | 0.00 | 0 |
| MuJoCo only | 2.52 | 0.08 | 0.00 | 41 |
| Isaac only | 1.99 | 0.25 | 0.00 | 256 |
| both engines, full | 2.18 | 0.08 | 0.00 | 297 |
| adaptive | **1.98** | **0.03** | 0.00 | 205 (69%) |

- Registered verdict: **adaptive not "useful"**. It meets (a) loss within 0.5 pp of both-full (it is lower), (c) harmful adoptions (lowest of all except base) and (d) loss ≤ prior + 0.5, but fails (b) cost ≤ 60% of both-full: 69%, because it escalated in 78% of selections. With effects of a few pp, a 384-episode Isaac pilot is rarely stable.
- The loss differences between procedures (1.98–2.57 pp) are small against the noise of a single-seed evaluation over 12 selections. No procedure can be called better on loss. The clearer differences are in harm: the fixed prior pick adopted a harmful setting in a third of selections (c13 hurts MuJoCo for v15 and v13), and Isaac-only in a quarter.

**Scorecard of my recorded predictions.** H1 passes: right. H2 "same sign, smaller, flagged for at most one ancestor (40% each)": the sign and smaller size were right, but both flagged, so I underestimated generality. H3 slow flags for at least one policy: right (v15), and fast also flagged for v17b, which I did not predict. Adaptive fails the cost bar: right. "The fixed prior pick stays hard to beat": wrong; it was the most harmful procedure on the new policies.

**My opinion.**
1. **This is the most important result of the series.** The grip-rate disagreement is not a v17b quirk. It replicates a fifth time in v17b (−9.6) and appears with the same sign and similar size in v15 (−6.5) and v13 (−6.0). Those two were trained on cubes only, before cylinders, the tilt term and the v17 camera effects. In all three the engines recommend opposite grip settings. On fresh layout seeds this decision has now been tested seven times in four policies (v17b: 35A2, 36, 37, 39; V19c: 37; v15 and v13: 39). Every estimate has the same sign, and all except V19c (−2.5 [−6.1, +1.0]) exclude 0.
2. **Sensitivity is mechanism-specific, and that is a useful finding in itself.** Grip timing (contact-rich, feedback-dependent) flips the recommendation. Arm speed mostly changes only the size of an effect both engines agree on (fast is bad everywhere; slow is small and mixed). For an engineer: kinematic limits can be tuned in either engine with reasonable confidence; contact-timing parameters cannot be trusted from one engine. *(Correction after the [Step 39 review](#review-39-dec21): the first half overstates the data. v15 slow − base has opposite point signs (C −4.9), and only this fast setting is rejected by both engines here. Supported: grip-timing changes flipped the observed ranking in all three policies; arm-speed changes flipped it in one of six contrasts.)*
3. **Which engine is right cannot be settled in simulation.** The best a procedure can do is limit the worst-engine loss. That is why a cost-aware procedure is the natural method contribution. It is also why the paper must say clearly that it measures engine-vs-engine disagreement, not transfer.
4. **The adaptive procedure is promising but not proven.** It had the lowest loss and the fewest harmful adoptions, but it failed its registered cost bar (69% vs 60%), and the loss differences are within noise. I will not tune it on these data (stability threshold, Isaac pilot size); any retuned version needs a new held-out test.
5. **On the research question.** The question is now well posed and has a solid answer for this robot and task. Controller changes that act through contact timing make the two simulators disagree, consistently across a policy lineage. Open-loop replay understates it. Detecting it needs ≈1,000–3,000 episodes per setting per engine, so it must be budgeted, not assumed. Remaining gaps for a strong main-conference paper: a policy from a different training lineage or architecture (needs training, which is paused), a second task or contact mechanism, and a method that clearly beats simple baselines at lower cost.
6. **Publication.** Stronger than yesterday: a solid workshop paper now, and a credible main-conference submission if one more axis of generality (independent policy or a second task) holds. The headline would be: "Simulator choice flips contact-timing decisions for learned humanoid grasp controllers; open-loop replay misses it; here is the budget and a procedure to catch it."

**Check of the review's agreement rule (Dec 21, after the review).** Reproduced exactly from the frozen loop with the stated random streams: mean loss 1.942 pp, harm 0, missed 0.71%, changes the setting in 18.75% of selections. Per row, almost all of its advantage over keeping base comes from the two v17b arm rows (loss 0.09 and 0.39 vs base 3.71 and 4.62, slow adopted in 97% and 92% of orders). On grip it changes the setting in 0–15% of orders. This confirms the review's caution: on these data it behaves like "keep base unless v17b slow".

**Recommended next steps (none started; for the user and the reviewer to decide).** (a) Offline, no GPU: write the paper outline and figures from Steps 34–39, and add a short exploratory look at grasp timing (closing time to first contact, slip, re-grasp) in the 39 traces, to describe how the flip arises in all three policies. (b) If training becomes allowed: one policy from a different lineage (fresh seed or different architecture) on the same task, then a frozen replication of the c13/o07 decision. (c) A pre-registered second version of the adaptive procedure on new decision families, sized so that its cost bar is reachable. No new GPU runs until the user decides.

<a id="step39"></a>

#### Step 39 · grip and arm-speed decisions beyond v17b, and a cost-aware decision procedure · registered · Dec 21, 2026

User (Dec 21): "yes draft the protocol and check v15 and v13 / go on the plan". [Protocol](output/vla/q39/protocol.md) · queue `output/vla/q39/queue.sh` · analysis `scripts/vla/q24/analyze_q39.py` (written and dry-run on a mock before any Step 39 data).
- **Frozen 09:12 (SHA-256):** protocol `8be44eabb1fb0f61c88c83884e9be945f3653b496fef971df56460918802e241`; queue `a56968405b3d2416ee170fc78c703e6c1b01c7d2805a61e48e7fe864a0f511de`; analysis `160e4e7c53c66dd5b3ee832c0fd62d7d0e179f0771ec52e5614a87a1f117497b`; `predictor_scoring.py` `7050713c3f05aa68dc98c45931a33db8fd767be7f8263467acf11b3d1f973aee`.
- **Lineage check (why not "independent").** v13 → v15 (BodySafe, from v13 4400) → v17 (from v15 4799) → v17b → V19c; the GRU is distilled from v17b. No frozen policy is independent of v17b. v15 and v13 are ancestors trained on cubes only, before cylinders, the tilt term and the v17 camera effects. They are the most different controllers available without training. Same 63-input layout (deploy specs differ only in camera-effect fields and v13's older tracker description).
- **Function pilot** (08:46–09:11, base only, pilot seed 90, 24 runs, `output/vla/q39/pilot_queue.sh`, [report](output/vla/q39/pilot/report.md)). All 24 traces valid. Pooled stable finish MuJoCo / Isaac: v17b 40.4 / 43.4, v15 38.5 / 40.8, v13 43.4 / 43.0. **Both ancestors pass the inclusion rule.** Per-episode agreement with v17b on the same layouts 65–70%, about v17b's own repeat agreement (66–77%): they may behave much like v17b.
- **Design.** v17b, v15, v13 × base / o07 / c13 / slow (0.5) / fast (1.0; trained range 0.5–1.0) × both engines × four objects × fresh seeds 11, 12 (checked unused) × 3 runs, full feedback only (720 runs, ≈12 h on four lanes). 3,072 episodes per setting per engine per policy: SE of C ≈ 1.6 pp, 80% power at ≈4.4 pp (budget-curve closed form).
- **Registered.** H1 v17b C(c13 − o07) ≤ −3, UB < 0 (fifth replication). H2 per ancestor C(c13 − o07) flagged. H3 per policy C(slow − base), C(fast − base) flagged. Kill: H1 passes and nothing flags outside v17b → the disagreement is v17b-specific; stop this line. Decision procedures (two-fold cross-fitting over seeds; loss = larger shortfall to each engine's best on the evaluation seed): base, prior (c13 / slow), MuJoCo-only, Isaac-only, both-full, adaptive (MuJoCo full + Isaac 384 per setting, escalate the top two to full Isaac if bootstrap pick stability < 0.9). Adaptive is "useful" only if loss within 0.5 pp of both-full, cost ≤ 60%, harmful adoptions ≤ both-full, loss ≤ prior + 0.5 pp.
- **My predictions (before data).** H1 passes (90%). H2: same sign, smaller; flagged for at most one ancestor (40% each). H3: slow − base flags for at least one policy (60%). Adaptive: probably fails the 60% cost bar, because escalation is common when effects are a few pp (mock dry run on Step 37 data: 66% escalation, cost 64% of both-full); the fixed prior pick is again hard to beat.

<a id="budget-dec21"></a>

#### Scoring fix and budget curve · offline, exploratory · Dec 21, 2026

Requested by the user after the [independent review](#review-37-dec21) ("go ahead with the scoring fix and budget curve"). No GPU, no new simulation, nothing frozen touched.

**Design, written before the budget curve was run** (script: `scripts/vla/q24/analyze_q38_budget.py`).
- *Question.* How many episodes per setting per engine does a two-engine decision need, and does a cheap-MuJoCo / small-Isaac allocation do as well at lower cost?
- *Family A.* v17b 5400, settings base / o07 / c13, full feedback, seeds 5–10 (35A2 s5–6 three runs, 36 s7–8 three runs, 37 s9–10 two runs; identical flags and rates, checked in the three queue scripts). Leave one seed out: pilot from one seed, reference = the other five pooled, seeds weighted equally.
- *Family B.* Step 37's eight items (two policies × four contrasts), seeds 9–10. Pilot from one seed, reference = the other seed in full. The whole-seed pilot gives the split-half ceiling.
- *Pilot.* n ∈ {32, 64, 128, 256, 512, 1024} episodes (layout, object, run) per setting per engine, the same episodes for every setting, Isaac a subset of MuJoCo. Symmetric (n in both) and MuJoCo-heavy (MuJoCo 1024, Isaac n). 600 random draws, default_rng(3800).
- *Metrics.* Both engine signs agree with the reference; flag (|C| ≥ 3 pp and |C| > 1.96 layout-clustered SE) agrees with the reference flag; flips caught; selection loss = larger reference shortfall to each engine's best for the setting a rule picks from the pilot (MuJoCo best, Isaac best, mean of engines, minimax shortfall; ties keep base). Fixed choices as baselines. Cost = lane-seconds per episode from the 36/37 lane logs.
- *Closed form.* Episodes for 80% power at |C| = 3, 5, 8, 10 pp from the clustered per-episode variance.
- *Limits known in advance.* One decision family in A (c13 is a strong fixed choice, picked on seed 4 outside these data); references overlap across held-out seeds; normal-approximation flags.

**Scoring fix (done, verified).** New shared module `scripts/vla/q24/predictor_scoring.py` scores every metric of a predictor against one reference; `tests/test_predictor_scoring.py` (5 tests, pass) includes the case where a borderline full-data flip disappears once the probe is removed. `analyze_q37.py` now defaults to `--p4_ref consistent` and writes [report_corrected](output/vla/q37/report_corrected/report.md) (+ `analyze_corrected_out.txt`). `--p4_ref as_run` reproduces the archived [as-run report](output/vla/q37/report/report.md) byte for byte (checked: report.md identical, predictor summary and answer identical, 10,000 draws). The archived report is untouched.
- Corrected P4: 7/8 agreement, 1/1 flips caught → **meets the registered rule ("predictable cheaply", by P4)**. P1–P3 unchanged (5/8 3/4, 3/8 0/4, 6/8 4/4). Exploratory probe rotation (reproduces the reviewer's table exactly): seed 9 run 2 5/8 1/3; seed 10 run 1 5/8 1/3; seed 10 run 2 5/8 0/2; with the other seed only as reference 6/8 0/1, 7/8 0/1, 5/8 1/3, 5/8 0/3. Only the registered split passes, and there only one item stays sensitive once the probe is removed (flagging nothing would also give 7/8 but miss it).
- **Reading.** The registered verdict, correctly scored, is "predictable cheaply by a quarter-budget closed-loop probe". It is fragile, and the budget curve below shows why: the eight-item benchmark cannot support a 7/8 rule at this budget.

**Budget curve results** ([report](output/vla/q38_budget/report.md), `summary.json`; labels cached in `labels.npz`). Exploratory. Cost from 200 + 200 full jobs of the 36/37 lane logs: MuJoCo 0.54 s, Isaac 3.33 s per episode (6.2×).
- *References (family A, five seeds each, mean over held-out seeds).* c13 − o07: MuJoCo −2.26, Isaac +6.35, C −8.61 (SE 1.13); c13 − base: −1.46, +3.54, C −5.00; o07 − base: +0.79, −2.82, C +3.61. All three flagged in all six references.
- *How often a one-seed pilot gets it right (symmetric, n per setting per engine):* flags the −8.6 pp c13 − o07 gap in 10% (n 32), 24% (128), 42% (256), 67% (512), 98% (1,024). Both engine directions right for c13 − o07: 36%, 58%, 70%, 80%, 79%. For the smaller contrasts (−5.0, +3.6) flag agreement stays ≤ 60% even at 1,024. The registered P4 (512 per setting per engine) sits at the 67% point.
- *MuJoCo-heavy (MuJoCo 1,024, Isaac n) at equal cost:* only modest gains. Around 100 lane-minutes for three settings it flags c13 − o07 about 70–75% vs 67% symmetric; around 50 lane-minutes no gain (37% vs 42%). MuJoCo is cheap, but Isaac's sampling noise still dominates C. Not worth a method on its own here.
- *Selection (larger shortfall to each engine's best, pp):* following Isaac's pick gives 3.41 (n 32) → 2.32 (1,024); mean-of-engines 3.72 → 2.95; minimax 3.74 → 2.99; following MuJoCo gets *worse* with data, 4.35 → 5.26 (it converges on o07). Fixed choices: c13 2.26, base 3.54, o07 6.35. **No rule beats the fixed c13 (chosen on seed 4) at any budget.** Isaac's effects are about three times MuJoCo's here, so under this loss MuJoCo's small, noisy preferences only add error. Which engine is closer to reality is unknown; this is a property of the loss and these data, not evidence that Isaac is right.
- *Family B (Step 37 items, one seed vs the other):* the split-half ceiling is only **5/8** in both directions (whole-seed pilot, 1,024 episodes vs the other seed). Pilot flag agreement is 4.8–6.1/8 at every budget, partly by flagging nothing. **The eight-item benchmark at Step 37's budget cannot reliably separate a good predictor from a useless one; the registered 7/8 rule was underpowered.** That explains both the original fail and the fragile corrected pass.
- *Closed form:* clustered per-episode SD of the paired C contrast 0.87. Episodes per setting per engine for 80% power: 589 (Δ = 10 pp), 920 (8), 2,356 (5), 6,542 (3). A two-setting comparison costs about 76, 119, 304, 844 lane-minutes (four lanes on two A40s: /4 wall time). Step 37's 2,048 gives 80% power for about 5.4 pp.
- **Answer to "what is the minimum budget?"** It is set by the size of the disagreement we care about, not by a fixed number. The disagreements we found (3–9 pp) need roughly 900–6,500 episodes per setting per engine. Those are the published-paper sizes, so a "cheap" probe at ~500 per setting catches only the largest effect, about two-thirds of the time. My Dec 21 statement "≈2,000 episodes are needed" was an overclaim: 2,000 suffices for ≈5 pp effects; a 3 pp limit needs about three times more.
- **Consequence for the next step.** A selection method cannot be validated on these data (one decision family; fixed c13 is unbeaten). Any new benchmark must be sized with the closed form before launch, so that its reference set itself can reach the agreement the rule demands (the Step 37 rule could not).

<a id="review-37-dec21"></a>

#### Independent review of Steps 36–37 and the screening decision · 21 December 2026

**Recommendation.** Continue the question of which controller changes we can trust. Keep v17b 5400 + look_raise_abs + done_hold as the separate task reference. Pause the search for a sensor explanation and any new training. The next useful outcome is a better decision at a measured cost. The present evidence supports a focused simulation paper. I would prepare a workshop submission and require a new result before pitching a general CoRL method.

**Material correction to the original handover below.** The quarter-budget probe passes the numeric rule on its designated split if its comparison consistently excludes the probe. It fails on each of the other three choices of probe. We have no validated shortcut and no estimate of the minimum necessary budget. For the fixed grip choice, replay gets the two point-estimate directions right but substantially underestimates the difference. These distinctions change the headline. Retain the original protocol, code, automatic report and reviewer message as a record of what was done.

##### 1. What I checked and what remains solid

I checked the [36 protocol](output/vla/q36/protocol.md), [37 protocol](output/vla/q37/protocol.md), both queue scripts, [predictor code](scripts/vla/q24/analyze_q37.py), [self-replay check](scripts/vla/q24/analyze_q37_selfreplay.py), [36 report](output/vla/q36/report/report.md) and [37 report](output/vla/q37/report/report.md). Both protocol and queue hashes match the recorded values. I found no FAILED lines in the lane logs. I independently rebuilt the common stable-finish labels from 432 + 512 raw traces and used 144 earlier 35A2 traces in a separate pooled analysis. This review checks the primary outcome, without re-running the simulators or independently revalidating every actuator diagnostic. All new comparisons below are exploratory except the direct reproductions of the written tests.

**Question.** On matched layouts, how much does a change affect stable finish? Let E be the candidate success rate minus the alternative in one engine. Let C = E(MuJoCo) − E(Isaac), and D = C(full feedback) − C(balanced replay). Negative C means the first setting fares better relative to the second in Isaac than in MuJoCo. c13 speeds up closing by 30%, o07 slows opening by 30%, and slow reduces the arm speed scale from 0.75 to 0.5. All differences and 95% intervals below are in percentage points.

| Stable finish comparison | Full feedback C | Balanced replay C | D |
|---|---:|---:|---:|
| Step 36, v17b c13 − o07 | −10.29 [−13.93, −6.84] | −1.66 [−3.71, +0.39] | −8.63 [−12.62, −4.61] |
| Step 37, v17b c13 − o07 | −7.86 [−11.48, −4.25] | −1.46 [−3.6, +0.6] | −6.40 [−10.65, −2.10] |
| Step 37, V19c c13 − o07 | −2.54 [−6.05, +0.98] | +0.34 [−1.8, +2.4] | −2.88 [−7.08, +1.27] |
| Step 37, V19c slow − base | −4.79 [−8.64, −1.03] | +5.37 [ +3.1, +7.7] | −10.16 [−13.77, −6.54] |

- Step 36 G1–G4 stand. Handing control back at grasp onset gives C = −11.43 [−14.75, −8.15]. Step 37 H3 replicates the v17b effect. Count seed 4 as selection and seeds 5–6, 7–8, 9–10 as three subsequent full-feedback layout cohorts. The exact balanced-replay comparison of c13 against o07 was repeated in **36 and 37**. Earlier c13 vs c07 and combined opening/closing trials answer different questions.
- In Step 36 replay E was −0.98 in MuJoCo and +0.68 in Isaac. In Step 37 it was −0.73 and +0.73. **The signs agree with the corresponding full-feedback choices in both tests.** A rule that simply picks the larger sample mean would select the same grip settings. A rule requiring substantial evidence misses the gap. Neither replay interval for C lies wholly inside ±3 pp. The defensible claim is attenuation with feedback removed. It would be inaccurate to say replay chose the wrong grip setting here or established equivalence.
- H1 fails and H2 stays unevaluated. V19c is another checkpoint descended from v17b, with the original 35% cylinder share and the tilt penalty. The 50% share was V19a/b. The V19c grip interval permits a material discrepancy. The two simulators have not been shown equivalent.
- H4 passes for V19c. Slower motion helps by +2.10 [−0.63, +4.83] in MuJoCo and +6.88 [+3.86, +9.96] in Isaac. This is a difference in benefit with **the same preferred direction**. The Step 37 stop condition was avoided under its literal definition. The broader question about generalizing a consequential reversal remains open, particularly given the near-zero slow replay success.
- Direct paired comparisons, V19c minus v17b, give +5.32 [+0.20, +10.40] for grip C, −2.20 [−7.76, +3.13] for slow-arm C, and +3.52 [−2.29, +9.28] for grip D. There is tentative evidence for a smaller closed-loop grip gap in V19c. The arm and replay interaction estimates are imprecise. These tests are post hoc with no multiplicity correction. A pass in one policy and a miss in another cannot by itself establish an interaction.

##### 2. P4 uses two different reference sets in the same verdict

The [frozen protocol](output/vla/q37/protocol.md) specifies that P4 uses seed 9 repeat 1 and is scored against truth recomputed without it (T4). The analysis script builds T4 at lines 246–251. At lines 269–274 it uses T4 for agreement but reuses the full-data flip labels for recall. The original note disclosed this split. It changes the pass decision. Preserve the as-run answer and report the consequence of both consistent readings.

| Evaluation reference for P4 | Flags matched | Opposite-sign cases caught | Meets ≥7/8 and all flips? |
|---|---:|---:|---|
| As implemented, mixed reference | 7/8 | 2/4 | No |
| Full data throughout, includes probe | 5/8 | 2/4 | No, data overlap |
| Exclude probe throughout as specified for P4 | 7/8 | **1/1** | **Yes for this split only** |

P4 flags v17b o07 − base and v17b c13 − o07. Only the latter stays sensitive under T4. Its remaining-run effects are −0.635 in MuJoCo and +6.006 in Isaac, C = −6.641 [−10.84, −2.39]. It is a flip under the protocol's point-sign rule. Seven negatives mean that flagging nothing also gets 7/8 agreement, but would miss the flip. The remaining reference shares seed 9 layouts with the probe. The probe and reference use different runs but share layouts.

**Rotation check.** I repeated the calculation for each single seed and repeat as probe. For the probe seed use the other repeat in the reference. For the other seed use both repeats. Give both seeds equal weight. Recompute the per-engine signs, C and sensitivity flag for each reference. The last column removes the entire probe seed from the reference.

| Probe | Remaining-run agreement | Remaining-run flips caught | Entirely different seed, agreement and flips caught |
|---|---:|---:|---:|
| Seed 9, run 1 (original) | 7/8 | 1/1 | 6/8 and 0/1 |
| Seed 9, run 2 | 5/8 | 1/3 | 7/8 and 0/1 |
| Seed 10, run 1 | 5/8 | 1/3 | 5/8 and 1/3 |
| Seed 10, run 2 | 5/8 | 0/2 | 5/8 and 0/3 |

These overlapping splits test fragility. They are not four independent replications. No fully seed-disjoint split clears the bar. The reference itself changes when its precision changes, even for effects with similar point estimates. E.g. V19c c13 − base has a full-data upper endpoint of −0.049 pp, rounded to −0.0. “5 of 8” is a description of these selected tests. The eight items share settings and layouts, and C(c13 − o07) equals C(c13 − base) minus C(o07 − base) exactly for each policy. Avoid treating the items as independent draws from all robotics decisions.

<details>
<summary>Small read-only reproduction of the scoring discrepancy from the archived JSON</summary>

Run on Denver from the project directory with the project Python. The JSON stores T4 as a difference. Its component signs above come from rescoring the raw files.

```python
import json
from pathlib import Path
result = json.loads(Path("output/vla/q37/report/summary.json").read_text())
items = result["predictors"]["items"]

def flagged(row):
    x, (lo, hi) = row["P4"]
    return abs(x) >= 0.03 and (lo > 0 or hi < 0)

held = [r for r in items if r["sensitive_T4"]]
print("P4 flags", [(r["policy"], r["contrast"]) for r in items if flagged(r)])
print("T4 flags", [(r["policy"], r["contrast"]) for r in held])
for label in ("sensitive", "sensitive_T4"):
    print(label, sum(flagged(r) == r[label] for r in items), "of", len(items))
print("full flips caught", sum(flagged(r) for r in items if r["flip"]),
      "of", sum(r["flip"] for r in items))
```

For a corrected implementation, retain E_MJ and E_IS for the reference after omitting the probe. Compute both sensitivity and flip from those values, and use that same reference for **all** metrics of that probe. Add a regression test where a borderline full-data flag disappears when the probe is removed.

</details>

##### 3. Replay, cost and the alleged one-engine shortcut

**Keep every registered row.** Separate three use cases in the discussion. A comparison against the recording condition can favour that condition. A comparison between two alternatives removes the shared base score algebraically, but both still inherit the base trajectory distribution. Changing the arm speed under fixed commands pushes the system to a floor (0.3–1.4% by source). These remain informative diagnostics with different interpretations.

I matched each original full base run 1 to its own-source base replay by seed, object and index. In the table, a lost success means the original succeeded and replay failed. There are 1,024 outcomes per row. The last column compares two ordinary full-feedback base runs.

| Policy and engine | Source successes → replay | Lost / gained | Replay minus source, pp | Full repeat disagreements |
|---|---:|---:|---:|---:|
| v17b, Isaac | 488 → 485 | 3 / 0 | −0.29 [−0.68, 0.00] | 250 |
| V19c, Isaac | 476 → 470 | 6 / 0 | −0.59 [−1.07, −0.20] | 288 |
| v17b, MuJoCo | 390 → 349 | 68 / 27 | −4.00 [−5.86, −2.25] | 220 |
| V19c, MuJoCo | 412 → 354 | 82 / 24 | −5.66 [−7.52, −3.81] | 212 |

This supports a source-specific advantage and very close Isaac self-reproduction. It does not show exact reproduction or isolate GPU noise, camera noise or the physics solver as the sole cause. The [replay builder](scripts/vla/q24/make_replay_q35b.py) reads previous actions from the next observation and pads the unobserved tail. If isolating the bias becomes essential, record each candidate's commands and cross replay source setting × applied setting × source engine, plus an independent baseline repeat. Check whether the apparent advantage follows the recording setting. This requires new trials and is optional. The higher-value work is an independent decision test.

**Predictors.** P2 and P3 operate in one receiving engine but use balanced commands recorded in **both** engines. They also reuse full-feedback trials that contribute to the reference. A genuine one-engine test should include data collection costs and evaluate on independent scenes. I recomputed the descriptive flags using only each engine's own source. MuJoCo matched 5/8 and caught 2/4, Isaac matched 6/8 and caught 4/4 while flagging 7/8. This still shares reference trials. The raw P3 sign agrees on 1/5 sensitive items. Algebraically C(full) = C(replay) + G_MJ − G_IS, where G is the local feedback effect minus the local replay effect. Isaac’s contribution enters with a minus sign. Negating P3 gives 4/5 here simply because raw P3 is positive on **all eight** items and four sensitive C values are negative. Keep the registered result. There is too little evidence to develop a one-engine predictor on that basis.

**Cost check.** I summed consecutive job-start intervals to the next start or lane completion in the four Step 37 lane logs, handling midnight. This includes launcher overhead. Full evaluation used ~1,055 lane-minutes, replay ~1,091. Dividing by four concurrent lanes and eight policy-setting cells gives about **33 minutes per full setting vs 34 for replay** at the observed utilization. A full setting has 2,048 episodes per engine. With a reusable baseline this is also roughly the marginal cost of a new setting. A fresh two-setting comparison needs both settings. An Isaac job took median 425.5 s full and 445.5 s replay, compared with 69 and 71 s in MuJoCo. P1 uses the same episode count as full evaluation here, plus the need for source commands. P4 actually reduces trial count. The existing budget gives one measured precision point. It cannot establish a minimum, and requiring agreement of two noisy point signs alone is a poor acceptance rule.

##### 4. A more useful question for an engineer

**Can we choose an acceptable setting when the simulators rank settings differently?** Disagreement alarms are useful if they change a decision. A large C can occur when both engines recommend the same direction. Two opposite point signs can represent a negligible trade-off. Report the task score lost by following the recommendation in each engine and the cost of the trials used to make it.

I pooled the fixed v17b choices on seeds **5–10**, excluding selection seed 4. These use the same common stable-finish rule, four objects and matched evaluation flags. I averaged the available full repeats within each seed (three repeats on 5–8, two on 9–10), then gave each layout index, object and seed equal weight. This is post hoc synthesis, with no new selection or promotion criterion.

| Setting | MuJoCo stable | Isaac stable | Shortfall to best in MuJoCo | Shortfall to best in Isaac | Larger shortfall |
|---|---:|---:|---:|---:|---:|
| o07 | 38.32% | 43.23% | 0.00 | 6.35 | 6.35 pp |
| Unchanged | 37.53% | 46.05% | 0.79 | 3.54 | 3.54 pp |
| c13 | 36.07% | 49.59% | 2.26 | 0.00 | 2.26 pp |

- **Pooled c13 minus o07** gives MuJoCo −2.26 [−3.74, −0.76], Isaac +6.35 [+4.82, +7.83] and C −8.61 [−10.60, −6.54]. Isaac favoured c13 on 6/6 seeds. MuJoCo favoured o07 on 5/6. The last seed gives +0.29 in MuJoCo. Here the two average directions are well supported. The wrong-engine cost is asymmetric.
- Relative to unchanged, c13 gives −1.46 [−2.88, −0.03] and +3.54 [+2.08, +5.01]. If we simply minimize the larger empirical stable-finish shortfall among these three, c13 is the point-estimate choice. Its potential cost in MuJoCo matters if we want a strict no-regression rule. An observed loss of 2.26 pp cannot certify a 3 pp limit. The limit in the original protocol concerned C. A tolerance for deployment loss needs separate justification. There is no hardware ranking and no safety conclusion here.
- **A deliberately small test of the idea.** Take the first full run of one seed as a pilot, choose among the three settings, then score the chosen setting by the larger of its two shortfalls to the engine-specific best on the other five seeds pooled. Rotate over the six pilot seeds. Average shortfall was 4.70 pp for the MuJoCo pilot, 2.61 for the Isaac pilot, 2.61 for maximizing the mean of both engines, 2.90 for minimizing the larger observed shortfall, 3.54 for retaining base and 2.26 for always using the seed-4 Isaac pick c13. This descriptive example has overlapping test sets and one policy decision family. **The simple fixed choice is a difficult baseline to beat.** It would be premature to sell a two-engine decision algorithm. Predicting a sensitivity label and choosing a useful setting are different tasks.

**Reproduction.** For each trace in `output/vla/q35/a2`, `q36/{full,replay,on}` and `q37/{full,replay}`, use the corresponding baseline MuJoCo plate XY for that object and seed. Follow [the common scorer](scripts/vla/q24/analyze_q31b3.py). Keep ticks 0–598, exclude the MuJoCo next-spawn sample, require a >3 cm rise with hand within 6 cm, goal entry after lift and a live upright finish within 4 cm, hand >8 cm away, height above table 1–6.5 cm, maximum displacement ≤5 mm over the last 11 samples relative to the final one. Compute all differences on the same layout indices before resampling. Use 10,000 paired draws of 128 indices per seed in ascending order with NumPy default_rng(3600), (3700), or (3710) for the six-seed pool. Take the 2.5/97.5 percentiles. The intervals condition on this task, trained weights and observed repeats. The empirical best-setting shortfalls are illustrative point estimates.

##### 5. Where I would take the work

**A falsifiable next question.** At a fixed wall-clock budget, can we identify a controller setting whose loss is acceptable in each test domain, and know when to request a hardware trial? Keep the current narrow claim if a simpler rule works as well.

1. **Start with the decision and the fallback.** The options are adopt, retain the previous controller or escalate for more evidence. Specify how much lost stable finish is tolerable relative to the incumbent. Keep falls, distractor motion and hardware constraints as separate guards. Show each engine’s benefit and uncertainty. A small or imprecise result means unresolved. It should not be turned into proof of safety or of agreement.
2. **Use the runtime asymmetry.** The expensive resource in these logs is Isaac. Compare a broad MuJoCo run plus a small random paired Isaac sample against an equal-time uniform two-engine pilot, Isaac-only, MuJoCo-only, unchanged and a frozen default. Add further Isaac batches only for unresolved or consequential choices. Keep a random audit of apparently easy choices to measure misses. Use paired differences and either fixed analysis times with adjusted error control or sequentially valid bounds. Repeatedly checking an ordinary 95% interval can overstate certainty.
3. **Make the test hard to win by memorizing c13.** Freeze candidate changes, decision loss, thresholds, tie rules, timing and evaluation splits before launch. Include a genuinely independent controller and a different task or mechanism. Hold out entire change families and layout seeds. Count harmful adoptions, unnecessary escalations, improvements lost by leaving the baseline alone and total lane-minutes. Estimate the full procedure on untouched trials. If it cannot beat simpler policies at comparable risk, publish the negative result and return to the manipulation system. Do not spend nine times the budget merely to make V19c significant.
4. **For Kiefer**, the deliverable could be a regression report on a named controller update. Include action and camera timing, per-engine changes versus the incumbent, unresolved failure modes, compute cost and the smallest informative physical comparison. If G1 access becomes available, first verify sensors and timing, then test a preselected high-disagreement change and a matched low-disagreement control under the hardware team’s approved safeguards. Include agreements as well as disagreements or the study cannot tell whether agreement predicts reality. In simulation the controller continues to use only encoder, IMU, camera-derived and own-command inputs. Ground truth stays in offline scoring. No new controller, online detector, GPU job or hardware trial was started by this review.

##### 6. Publication judgement

**Proposed claim.** In this dexterous manipulation setup, balanced baseline-command replay repeatedly understates the difference between two physics engines in how much a grip change helps a learned policy. Source choice and actuator timing limit the interpretation of replay. A shared-command approach followed by local feedback recovers a large discrepancy. This says something actionable about evaluating closed-loop controllers. It does not establish a general impossibility result or predict the physical robot.

**CoRL.** I would write this as a workshop-quality empirical study today. For a competitive main-conference attempt I would want an independent policy/task replication plus either a cost-matched decision improvement or persuasive evidence that the effect predicts deployment risk. A physical comparison would be particularly valuable. The [CoRL 2026 call](https://www.corl.org/contributions/call-for-papers) encourages hardware experiments or convincing transfer evidence. It does not make hardware an absolute requirement.

- [TwinTrial](https://arxiv.org/abs/2612.26425) already compares open-loop replay with closed-loop verdicts and real trials. [PolySim](https://arxiv.org/abs/2510.01708) already studies simulator-specific behaviour in humanoid training. [Agentic Diagnosis of Robotic Sim-to-Real Gap](https://agentic-sim2real.github.io/) uses paired MuJoCo and Isaac tasks for diagnosis. Our best distinction is the matched intervention, handover timing and cost of a fixed controller choice.
- [SureSim](https://arxiv.org/abs/2510.04354) combines simulation with paired physical evaluations. [DRIVE](https://arxiv.org/abs/2612.13815) already addresses sequential policy choice and deployment regret. A generic proposal to “test until confident” is not a novelty claim. A more specific opportunity is deciding when to buy additional evidence across unequally costly, fallible simulators before spending physical trials. This targeted literature check cannot establish priority.

<a id="answer-dec21"></a>

> **21 Dec review update.** The following original answer and as-run predictor verdict are preserved for provenance. See the [independent review](#review-37-dec21) for the P4 scoring correction, exact self-replay counts, V19c training mix and revised conclusions about deployment and budget.

#### The general question after Steps 34–37: can we predict which controller changes are sensitive to simulator differences? · Dec 21, 2026

> **Corrections (Dec 21, after the [scoring fix and budget curve](#budget-dec21)).** (1) With P4 scored against one reference, the registered rule says "predictable cheaply, by P4"; the pass is fragile (only the registered split passes; the eight-item benchmark's split-half ceiling is 5/8). The honest answer is *not determined by this benchmark*, not "no cheap shortcut". (2) "≈2,000 episodes per arm per engine" was an overclaim; the needed budget scales with the disagreement size (≈920 for 8 pp, ≈2,400 for 5 pp, ≈6,500 for 3 pp). (3) Balanced replay of the c13 − o07 choice gave the same point-estimate preference as full feedback in both engines; it understated the gap, it did not choose the wrong setting. (4) Replay is not cheaper in our implementation (33 vs 34 lane-minutes per setting). Text below kept as written.

**Short answer for this setup: no cheap shortcut was found. The only reliable signal was closed-loop evaluation of the change in both engines at full budget. Open-loop replay misses the disagreement on the one clean contrast and is distorted on the others. One engine alone does not reveal it. Sensitivity depends on the policy-change pair, not on the type of change.** This is the registered answer rule of Step 37 ("needs closed-loop evaluation in both engines"), plus the explanation from the exploratory self-replay check.

What supports each part (stable finish unless stated; C = (change effect in MuJoCo) − (change effect in Isaac); pp, 95% paired bootstrap):
1. **Simulator-sensitive changes are common, and sensitivity is a property of the policy-change pair.** Under full feedback, 5 of 8 policy × change contrasts in Step 37 show a cross-engine disagreement (|C| ≥ 3, CI excludes 0), in both policies and for grip and arm changes. v17b: o07 − base +3.8, c13 − base −4.1, c13 − o07 −7.9. V19c: c13 − base −3.7, slow arm −4.8. The same change differs by policy: c13 − o07 is −7.9 for v17b (fourth replication: 35A2 −7.7, Step 36 −10.3, Step 37 −7.9) but −2.5 [−6.1, +1.0] for V19c; slow arm is −2.6 [−6.6, +1.6] for v17b but −4.8 [−8.6, −1.0] for V19c. So a rule like "grip changes are risky, arm changes are safe" (my earlier prediction) is not supported.
2. **Typical disagreements are small (3–8 pp) and mostly one-sided: Isaac responds to the change, MuJoCo hardly does.** In every sensitive item the MuJoCo effect's CI includes 0 (points −1.6 to +2.1), while Isaac's excludes 0 in 4 of 5 (V19c c13 − base +2.6 [−0.2, +5.5]). Deciding in MuJoCo is therefore close to deciding at random for these changes. In 4 items the point estimates point in opposite directions (a "decision flip").
3. **Open-loop replay is not a usable predictor.**
   - On the clean decision contrast (c13 − o07) it shows no disagreement for either policy (v17b −1.5 [−3.6, +0.6], V19c +0.3), while closed loop shows −7.9 for v17b (Step 36: −1.7 vs −10.3).
   - On contrasts against base it shows +5 to +8 pp of disagreement with the opposite sign to the closed-loop truth (sign agreement 2 of 5). Cause: in balanced replay each engine reproduces its own base run (Isaac exactly, MuJoCo up to GPU noise), so every change looks worse than base, by about 13 pp in Isaac but only 2–5 pp in MuJoCo.
   - For the arm change, replay is at the floor (≈1% success) because commands planned for speed 0.75 cannot be followed at 0.5.
   - Replay can thus miss a real disagreement or invent a spurious one, depending on the contrast.
4. **A single engine does not reveal it.** Registered P2 (MuJoCo full − replay) matches 3/8 flags and catches 0/4 flips; P3 (Isaac) 6/8 and 4/4 but with the wrong sign on 4/5 sensitive items. Both are contaminated by the same self-replay and floor effects. On the clean contrast only, the Isaac gap was large where the truth was sensitive (v17b +5.6; Step 36 +6.5) and small where it was not (V19c +2.9). This is a lead with three data points, not evidence.
5. **Closed loop in both engines works, but small budgets are too noisy for 3–8 pp effects.** The probe at a quarter budget (P4: seed 9, 1 run) gives the best ranking (Spearman +0.69) and 7/8 flag agreement, but catches only 2 of 4 flips because its interval is about ±6 pp. The full Step 37 budget per change and policy is 2 engines × 4 objects × 2 seeds × 128 layouts × 2 runs = 32 runs of 128 envs, about 35 minutes on the 2 A40s with 4 lanes, giving ±3.5–4 pp on C.

**Practical recipe (for a team deciding which simulated improvements to trust):** screen each candidate change closed loop in two engines with the policy reacting to its own sensors, with about 2,000 episodes per arm per engine. Treat a change as simulator-robust only if both engines agree on its sign. Do not use open-loop replay of recorded commands, and do not use one engine's sensitivity, as a shortcut. Replay contrasts against the recorded condition are biased by self-replay.

**Limits:** two related policies (same architecture and observations; V19c adds a topple term and more cylinders), one task family, four objects, two engines, four changes; truth flags near the threshold (several CIs end within 0.5 pp of 0); 8 items, so the predictor comparison is descriptive. This is sim-to-sim disagreement, not a measured sim-to-real gap. The hardware link is untested; the robot is not connected.

<a id="step37-results"></a>

#### Step 37 results · H3 and H4 (V19c) PASS; H1 not confirmed; registered answer "needs closed-loop evaluation in both engines" · Dec 21, 2026 03:10 CET

512/512 traces (17:53–02:51), 0 FAILED. Protocol and queue hashes re-checked before analysis and unchanged (`005a1903…`, `2baf2542…`). Analysis `scripts/vla/q24/analyze_q37.py --boot 10000` (6 min CPU); [report.md](output/vla/q37/report/report.md), `summary.json`. Exploratory follow-up `scripts/vla/q24/analyze_q37_selfreplay.py` → [selfreplay.md](output/vla/q37/report/selfreplay.md) (written after the registered analysis). Validity: 0 missing; 0 command lines not matching their setting; replay hand targets and recorded previous raw actions identical across engines (max 0.0); V19c and v17b MuJoCo start files identical (0.0); rate check exact for every policy/mode/engine/setting (closing/opening 0.050/0.050 base and slow, 0.065/0.050 c13, 0.050/0.035 o07).

Stable finish, pp (C = MuJoCo effect − Isaac effect):

| policy | contrast | MuJoCo (full) | Isaac (full) | C full | C replay | D_rep |
|---|---|---|---|---|---|---|
| v17b | o07 − base | +0.4 | −3.4 | +3.8 [+0.8, +6.7] | +6.9 | −3.2 [−6.5, +0.2] |
| v17b | c13 − base | −1.2 | +2.9 | −4.1 [−7.6, −0.4] | +5.5 | −9.6 |
| v17b | slow − base | −0.7 | +1.9 | −2.6 [−6.6, +1.6] | +8.4 | −11.0 |
| v17b | **c13 − o07** | −1.6 | +6.3 | **−7.9 [−11.5, −4.2]** | −1.5 [−3.6, +0.6] | **−6.4 [−10.6, −2.1]** |
| V19c | o07 − base | −0.5 | +0.6 | −1.1 [−4.3, +2.0] | +5.4 | −6.5 |
| V19c | c13 − base | −1.0 | +2.6 | −3.7 [−7.3, −0.0] | +5.8 | −9.4 |
| V19c | **slow − base** | +2.1 | +6.9 | **−4.8 [−8.6, −1.0]** | +5.4 | −10.2 |
| V19c | **c13 − o07** | −0.5 | +2.0 | **−2.5 [−6.1, +1.0]** | +0.3 [−1.8, +2.4] | −2.9 [−7.1, +1.3] |

Closed-loop stable finish (MJ / IS, %): v17b base 37.9 / 47.7, o07 38.3 / 44.3, c13 36.7 / 50.6, slow 37.2 / 49.6; V19c base 40.7 / 47.2, o07 40.2 / 47.8, c13 39.7 / 49.8, slow 42.8 / 54.1. Replay: 23–33% for the grip settings, 0.3–1.0% for slow.

Registered hypotheses:
- **H1 not confirmed:** V19c's engines do not clearly disagree on c13 vs o07 (−2.5 [−6.1, +1.0]; same sign as v17b, a third of the size; seed 9 −0.7, seed 10 −4.4). H2 therefore not evaluated (its value: signed D_rep +2.9 [−1.3, +7.1]).
- **H3 PASS:** v17b, fourth replication on new layouts: C_dec(full) −7.9 [−11.5, −4.2] and D_rep −6.4 [−10.6, −2.1]; both seeds (−9.9 / −5.9); three of four objects (cyl54x58 −1.4).
- **H4:** v17b not confirmed, as registered (−2.6 [−6.6, +1.6]); **V19c PASS** (−4.8 [−8.6, −1.0]): with V19c, slowing the arm helps more in Isaac (+6.9) than in MuJoCo (+2.1).
- Kill criterion (H1 fails AND H4 fails for both policies): **not triggered**, because H4 passes for V19c. The decision disagreement on c13 vs o07 is v17b-specific in size; cross-engine disagreement as such appears in both policies.

Registered predictor comparison (8 items; truth = C(full); flagged = |·| ≥ 3 and CI excludes 0):

| predictor | flag agreement | flips caught | sign agreement on sensitive items | Spearman abs |
|---|---|---|---|---|
| P1 replay, both engines | 5/8 | 3/4 | 2/5 | −0.14 |
| P2 MuJoCo-only feedback gap | 3/8 | 0/4 | 3/5 | +0.52 |
| P3 Isaac-only feedback gap | 6/8 | 4/4 | 1/5 | +0.26 |
| P4 closed-loop probe, both engines, 1/4 budget | 7/8 | 2/4 | 1/1 | +0.69 |

No predictor meets the registered rule (≥ 7/8 and every flip) → **registered answer: needs closed-loop evaluation in both engines.** Reporting note: P4's flag agreement is scored against the truth recomputed without the probe data (only 1 item flagged there), while "flips caught" uses the full-data flips, as the script was written before launch; both are given.

Exploratory (after the registered analysis), the self-replay ("home") effect that explains why P1–P3 fail on contrasts against base (stable %, own-source replay vs closed loop): Isaac replays its own base commands to 47.4 (closed loop 47.7; V19c 45.9 vs 46.5), MuJoCo to 34.1 (38.1; V19c 34.6 vs 40.2). In own-source replay, change − base is −11.7 to −13.7 in Isaac vs −1.7 to −5.1 in MuJoCo, and within ±2.4 in other-source replay; c13 − o07 is within ±2.4 in every cell. The 35B "home effect" is the same phenomenon. Consequences: (i) registered P1–P3 on the six contrasts against base mostly measure this artifact (and the floor for slow), not engine sensitivity; (ii) the clean replay test is c13 − o07, where replay misses v17b's disagreement in Steps 36 and 37; (iii) Isaac physics is repeatable given identical commands and starts (its closed-loop run-to-run variation comes from the camera path, cf. Step 26), while MuJoCo Warp is not exactly repeatable even open loop.

Cleanup: `jobs.txt`, `jobs.lock`, `src.lock` removed; q37 uses 12 GB. Nothing running.

<a id="step37"></a>

#### Step 37 · Generality benchmark: second policy, non-grip change, predictor comparison · protocol FROZEN before any run · Dec 20, 2026 17:53 CET

User instruction (17:35): go for Step 37; keep everything in detail in NOTES; after Step 37 try to answer the general question and prepare the reviewer message. The Step 36 outcome rule (G1 and G2 pass) points here.

Protocol: [output/vla/q37/protocol.md](output/vla/q37/protocol.md), **SHA-256 `005a1903dc107e0596d3d18bda84be056f11afa1baa50e5c5e30388e284e8845`**. Queue `output/vla/q37/queue.sh`, SHA-256 `2baf25427570b1d7b0fd85969bcfc7558ee68556d70e9959fcc00d6cec442751` (both hashed 17:53:28 on denver, before the job list was made or any run started). Analysis script `scripts/vla/q24/analyze_q37.py`, written before launch and not yet run; it will be tested on the first traces, and any fix that changes a registered statistic will be reported as a deviation.

Design (512 runs): frozen v17b 5400 and V19c 6199 × base / o07 / c13 / slow (arm speed 0.5 instead of 0.75) × MuJoCo and Isaac × four objects × fresh layout seeds 9 and 10 (never used; checked). Modes: full feedback (2 runs) and balanced open-loop replay of both engines' base commands of the same policy (1 run per source). Isaac starts from the v17b MuJoCo start file for both policies (shared layouts). Each run log now starts with its full command line, so the analysis can verify policy, speed and rate flags in both engines (Isaac's result JSON does not record the speed). No code change; existing opt-in flags only. Pre-launch checks: both policies have the identical 63-input layout (`deploy_spec.json`); both runners apply the arm speed limiter and the grip rate limiter after the replayed raw command (MuJoCo via the action-manager `speed_scale`, Isaac `arm_step` at run_policy.py:749), so replay shows the open-loop effect of the same change; 32 GB dd test OK; both GPUs idle.

Registered (primary stable finish, tolerance 3 pp, seed-stratified paired bootstrap 10,000, rng 3700):
- H1: V19c engines disagree on c13 vs o07 under full feedback (|C_dec| ≥ 3, CI excludes 0; two-sided).
- H2: V19c replay misses it (signed D_rep ≥ 3, CI above 0); only if H1 passes.
- H3: v17b fourth replication on seeds 9+10 (C_dec(full) ≤ −3, UB < 0, and D_rep ≤ −3, UB < 0).
- H4: arm speed (slow − base) disagreement per policy (|C| ≥ 3, CI excludes 0). Registered expectation: not for v17b.
- Predictor comparison ("Step 38", descriptive): 8 items (2 policies × o07−base, c13−base, slow−base, c13−o07); truth = C(full); P1 replay in both engines, P2 MuJoCo-only feedback gap, P3 Isaac-only feedback gap, P4 closed-loop probe in both engines at 1/4 budget (seed 9 run 1, scored against the truth without that data). Answer rule: "predictable cheaply" if any predictor matches the truth flag on ≥ 7 of 8 items and catches every decision flip; otherwise "needs closed-loop evaluation in both engines".
- Kill criterion: H1 fails and H4 fails for both policies → narrow to a v17b grip case study.

Precision (stable finish, from Step 36 per-layout data subsampled to this design: full runs 1–2, replay 2 sources × run 1): C_dec(full) −9.2 ± 3.8 (95% half-width; 3 runs gave ± 3.55), C(replay) −2.2 ± 2.3, D_rep −7.0 ± 4.2. An effect the size of v17b's would be detected; a V19c effect half as large (≈ −5) would pass H1 only about half the time.
- Launch and pilot (18:36–19:05): 40 traces at 18:36, 0 FAILED. `analyze_q37.py` ran end to end (200 draws) on a throwaway mock folder. Missing cells were symlinked to the same policy's base run, so the numbers were meaningless and are not reported; the mock was deleted. Real checks from it: V19c's MuJoCo start files equal v17b's exactly (max difference 0.0 for all 8 seed/object pairs), so Isaac's shared start files match both policies' layouts. The command-line check passes on all 52 real traces present at 19:00. Two non-statistical script changes before any real analysis: the probe predictor P4 now reuses the per-run outcomes from the main pass instead of reloading traces (speed only), and the Spearman summary uses average ranks for ties (scipy `rankdata`; the earlier argsort ranking was arbitrary for ties). Backup of the first version in the session scratchpad. No registered statistic changed.

<a id="step36-results"></a>

#### Step 36 results · balanced replay misses the actual decision disagreement · all four registered tests PASS · Dec 20, 2026 17:25 CET

432/432 traces (09:44–17:17), 0 FAILED. Protocol and queue hashes re-checked before analysis and unchanged (`c00a63b8…`, `fcae7a4f…`). Analysis `scripts/vla/q24/analyze_q36.py --boot 10000` (5 min CPU); report [output/vla/q36/report/report.md](output/vla/q36/report/report.md), `summary.json`. Validity: 0 missing; commanded hand targets identical across engines in all 96 replay/on cells (max 0.0 rad; replay whole episode, on before the switch); rate check exact (closing 0.050/0.050/0.065, opening 0.050/0.035/0.050 for base/o07/c13 in all modes and engines).

Common stable finish, pp, 95% seed-stratified paired layout bootstrap, C_dec = (c13 − o07)_MuJoCo − (c13 − o07)_Isaac:

| mode | MuJoCo c13 − o07 | Isaac c13 − o07 | C_dec | picks MJ / IS |
|---|---|---|---|---|
| full feedback | −3.1 [−5.7, −0.6] | +7.2 [+4.6, +9.8] | **−10.3 [−13.9, −6.8]** | o07 / c13 |
| balanced replay | −1.0 [−2.3, +0.3] | +0.7 [−1.1, +2.4] | −1.7 [−3.7, +0.4] | (both ≈ 0) |
| shared approach, hand-over at grasp onset | −3.5 [−6.0, −1.0] | +8.0 [+5.6, +10.4] | −11.4 [−14.7, −8.2] | o07 / c13 |

- **G1 PASS**: C_dec(full) −10.3 [−13.9, −6.8] (35A2 on seeds 5+6 was −7.7: third independent layout set).
- **G2 PASS (main)**: D_rep = C_dec(full) − C_dec(replay) **−8.6 [−12.6, −4.6]**.
- **G3 PASS**: Isaac's c13 − o07 under full feedback +7.2 [+4.6, +9.8], i.e. following MuJoCo's choice costs stable finish in Isaac again.
- **G4 PASS**: D_on = C_dec(on) − C_dec(replay) −9.8 [−13.5, −6.1]; on − full −1.1 [−5.4, +3.2]: handing control to the policy at grasp onset restores the whole disagreement.
- Same picture on every secondary outcome: D_rep lift_hold −10.5, kept −10.4, lift3 −9.4 (all CIs exclude 0). Topple is the exception in sign only (C_dec(full) +5.5: Isaac's c13 topples less; replay 0.0).
- Consistency: both seeds (full −12.4 / −8.1, replay −1.9 / −1.4, on −12.0 / −10.8). Per object, replay misses it on three objects (cyl46x70 +1.4, cyl46x58 −2.3, cyl54x58 −0.2 vs full −8.7 to −15.0); on the **box** replay does see most of it (replay −5.5 [−10.8, −0.2] vs full −6.1). By source, replay of MuJoCo's commands shows part of it (−4.2 [−7.1, −1.2]), replay of Isaac's commands none (+0.8).
- Decomposition: under full feedback the disagreement sits in fast closing (c13 − base −7.7 [−11.2, −4.4]; o07 − base +2.6 [−0.3, +5.5]). Under replay both arms do differ between engines (c13 − base +3.7, o07 − base +5.4) but in the same direction, so they cancel in the decision. Replay is therefore not "engines agree on everything"; it misses this particular decision.
- **Correction (Dec 21, from the Step 37 self-replay check, [selfreplay.md](output/vla/q37/report/selfreplay.md)):** the replay half of the decomposition above is confounded and should not be read as an open-loop engine difference. In balanced replay each engine also replays its own base commands, which reproduces its closed-loop base run (Isaac exactly, MuJoCo up to GPU noise), so any contrast against base is inflated for base by an engine-asymmetric amount (Step 37: own-source change − base about −12 to −14 pp in Isaac vs −2 to −5 in MuJoCo). The registered G1–G4 are unaffected: C_dec uses c13 − o07, which has no base arm.
- Caveats: (1) replay success is much lower (stable 22–30% vs 36–49%) because open-loop commands cannot correct; the per-engine effects under replay are small partly for that reason (compression), so "replay shows no decision difference" is partly "replay is a weak regime". The equivalence test (whole CI within ±3 pp) fails. (2) One policy (v17b 5400), one decision family (grip rates). (3) The on-switch uses recorded future commands offline to find the onset; it is an analysis tool, not a deployable detector.
- Outcome rule (protocol): G1 and G2 pass → Step 37 (second policy, V19c 6199), then Step 38 (detection-method comparison). Combined with the stopping rules in [direction check](#direction-dec20): mechanism work ends here.

<a id="step36"></a>

#### Step 36 · Does balanced open-loop replay miss the actual 35A2 decision (c13 vs o07)? · protocol FROZEN before any run · Dec 20, 2026 09:43 CET

Protocol: [output/vla/q36/protocol.md](output/vla/q36/protocol.md), **SHA-256 `c00a63b8e8eef17e981b69fc86f607a349f64805bc94785d4e01683aad39fd10`**. Queue `output/vla/q36/queue.sh`, SHA-256 `fcae7a4f0a05c69f4fda57ed29476f289b999d1874c24511d3e60468f680c6dc` (both hashed 09:43:38 on denver; queue launched 09:44:00, `pp_q36_00/01/10/11`). It follows the review's highest-priority GPU recommendation (#step35-review §5.2).
In short: base / o07 / c13 (frozen since 35A), fresh layout seeds 7 and 8, four objects; full feedback (3 runs), balanced open-loop replay of both engines' base commands (2 runs per source), shared-approach hand-over at the source's first grasp onset (1 run per source); 432 runs. Primary outcome: common stable finish. C_dec = (c13 − o07)_MuJoCo − (c13 − o07)_Isaac.
- G1: C_dec(full) ≤ −3 with upper bound < 0.
- G2 (main): D_rep = C_dec(full) − C_dec(replay) ≤ −3 with upper bound < 0.
- G3: Isaac's c13 − o07 under full feedback > 0.
- G4: D_on = C_dec(on) − C_dec(replay) ≤ −3 with upper bound < 0.
Seed-stratified paired layout bootstrap (10,000, rng 3600); tolerance 3 pp; precision estimate and outcome rules in the protocol. No code change: the existing opt-in flags are used, and the default path was last verified at 110/128 (05:04).
- Pilot check (12:18, first replay pair `replay/{mj,is}_Mbase_cyl46x70_s7_r1`): commanded hand targets identical across engines on all jointly alive samples (max difference 0.0 rad over 29,720 samples) through the analysis loader. The raw traces show 28 mismatches, one per env, all at MuJoCo's last alive sample (the known next-spawn logging artifact, already dropped by the loader). The MuJoCo self-replay reproduces the MuJoCo full-feedback source's hand targets exactly (0.0). Its outcomes still differ (kept 0.17 vs 0.27), within the run-to-run spread of identical full-feedback repeats (kept 0.21–0.27 over r1–r3; env agreement r1 vs r2 77% MuJoCo, 66% Isaac), i.e. GPU non-determinism, not a replay fault. Full mode finished 12:09 (144/144), no FAILED lines; ETA for all 432 about 17:00.
- Analysis dry run (12:40, NOT the registered analysis): `analyze_q36.py` was run end to end on a throwaway mock folder. Missing replay/on traces were symlinked to full-feedback traces, so only full-mode numbers were real, with 300 draws; the mock was deleted afterwards. The code matches protocol G1–G4 (lines 43–46). One cosmetic fix: the descriptive "would pick" column now treats lower topple as better; no registered statistic changed. Interim full-mode view (complete 144/144 traces, stable finish): MuJoCo c13 − o07 −3.1, Isaac +7.2, C_dec(full) −10.3 [−13.6, −7.1], i.e. G1 and G3 would pass. The two engines pick opposite settings again on fresh seeds. G2/G4 await the replay and hand-over runs; the registered 10,000-draw analysis runs after all 432.

<a id="step35-response"></a>

#### Response to the independent Step 35 review · Dec 20, 2026

All four qualifications are accepted. They correct my 35C interpretation and the reviewer message; the original texts stay unchanged above and below.
- A. "A shared approach does not reduce the disagreement" is replaced by: sharing the approach *commands* still lets a large gap appear (on − full −1.6 [−7.4, +4.1]); the measured wrist positions still differ by centimetres, so a material approach effect is not excluded.
- B. The "about 60% first grasp / 40% retries" split is withdrawn. It is the change of one contrast under a changed hand-over, not a causal split; the review's timing bins show later attempts are a credible part (−8.0 [−12.2, −4.0]), while the first-grasp part is unresolved.
- C. The tipping statement is limited to the 35C hand-overs; under full feedback (35A) the tipping contrast differed (+8.7 [+2.3, +15.0]).
- D. The 35A2 decision (c13 vs o07) involves opening, which 35B/35C did not study; opening carries a substantial part of the stable-finish difference (+4.5 [+1.7, +7.3]). Step 36 tests that exact decision.
- Protocol timing of 35C: the heading time "05:10" was wrong. The protocol was written while the v15 check ran (started 05:00:42, finished 05:04:21) and before the queue launch (05:05:17), but no hash was taken. From Step 36 on, protocols are frozen as files with a SHA-256 in NOTES before any run.
- Working headline adopted: *Matched command replay can miss how feedback changes the effect of grip speed across simulators.* Plan after the review: Step 36 (running), the bounded offline 35D input analysis meanwhile (CPU), then Step 37 (second policy) and Step 38 (decision aid), following the outcome rules.

<a id="step35-review"></a>

#### Independent review of Steps 35A–C · Dec 20, 2026

**Recommendation — continue this research question.** A practical version is *When can replaying the same commands in two simulators give a misleading answer about a controller change, and how little live feedback do we need to detect that risk?* Here “live” means the policy reacts to the sensors in each simulator. The immediate engineering use is deciding which controller changes deserve a more expensive test before eventual hardware trials. We have evidence for a failure of one replay comparison, a way to locate when it arises, and a separate example of a costly choice. We still need to connect these findings on the **same decision and endpoint**. No controller promotion follows from this work.

This review qualifies the interpretation in [the original 35C results](#step35c-results) and the [reviewer message](output/vla/q35/reviewer_message_35.md). The original results and protocols remain below. All additional intervals here are exploratory paired 95% bootstrap intervals in percentage points (pp). No training, simulation, controller changes, checkpoint cleanup or trace deletion in this review.

##### 1. What I independently checked

I read the switch construction, both simulator runners, the outcome definitions, the reports and the recorded traces on Denver. I found 168 / 144 / 96 / 192 trace files in `output/vla/q35/{a,a2,b,c}`. I independently decoded the 528 traces needed for the comparisons below, including all 192 from C. The other 72 are the A arms `o13`, `b07` and `b13`. I did not repeat the simulations. See [35A](output/vla/q35/report_a/report.md), [35A2](output/vla/q35/report_a2/report.md), [35B](output/vla/q35/report_b/report.md) and [35C](output/vla/q35/report_c/report.md).

- **F1 and F2 pass their written tests.** For sustained lift, define C as (fast closing minus slow closing in MuJoCo) minus (fast closing minus slow closing in Isaac). Opening stays at 1.0. Negative C means the faster setting helps more in Isaac. F1 gives C(on) = −19.09, from −6.30 in MuJoCo and +12.79 in Isaac. F2 gives C(end) − C(on) = +11.62. My intervals with 10,000 draws are [−23.19, −15.04] and [+5.96, +17.09]. The report's 2,000 draws give slightly different limits and the same decisions.
- **The replay wiring checks out.** The report's validation loop retains repeat 1. I checked both repeats. Across all 96 matched engine pairs the largest pre-switch hand-target difference on jointly valid samples was 0 rad. The recorded previous action at t+1 matched the replay action at t exactly on available pre-switch samples in both engines. In 23,979 of 24,022 eligible trajectories the action departed from replay by >0.001 within 25 ticks of the switch. Eligibility uses the analysis script's remaining live window. The minimum cell proportion was 96.1%. This denominator excludes short or missing follow-up. It measures a changed command, not a sensor or contact event.
- **What the switch controls.** [Replay generation](scripts/vla/q24/make_replay_q35b.py) reads previous actions from the source run, with last-command padding after the usable recording. [Switch generation](scripts/vla/q24/make_replay_q35c.py) finds the first run of at least ten positive raw grip commands in that recording. `on` is its start and `end` its first subsequent nonpositive command. Of 1,024 source schedules, 1 had no onset and 2 had no end and stayed in replay for the corresponding condition. Both [MuJoCo](scripts/vla/q24/mj_grasp_q31b.py) and [Isaac](scripts/isaac/run_policy.py) use replay for t < until. At t = until the local policy decides. The schedule uses recorded future commands to identify a sustained run offline. It cannot serve as a real-time onset detector as written. The actor gets no simulator pose, contact, future command or success flag.
- **Reporting detail.** The 35C protocol heading says 05:10, the queue start says 05:05, and the first pilot check says 05:12. Preserve the actual timestamped protocol if available. The notes alone do not establish that it was written before launch. Freeze the next protocol and its hash before starting any pilot.

##### 2. Compare the effects directly

35A, B and C share seed 4 and the same layout indices. I paired the *difference between conditions* within each layout. This measures how much the simulator disagreement changes when we change the feedback schedule. It avoids inferring a difference from separate significance tests.

| Difference between two values of C | Sustained lift, pp | Common stable finish, pp |
|---|---|---|
| Full policy (A) minus replay (B) | **−17.89 [−24.37, −11.57]** | **−7.21 [−12.96, −1.42]** |
| Policy from onset (C on) minus replay | **−19.53 [−25.10, −13.77]** | **−6.84 [−11.47, −2.15]** |
| Policy from onset minus full policy | −1.64 [−7.44, +4.10] | +0.37 [−5.16, +5.78] |
| Policy from end minus policy from onset (F2) | **+11.62 [+5.96, +17.09]** | +4.20 [−1.03, +9.38] |
| Policy from end minus replay | −7.91 [−12.60, −3.12] | −2.64 [−6.59, +1.42] |

My strongest paper figure would show the **per-engine effects** alongside this table. With full feedback, faster closing reduces sustained lift in MuJoCo and improves it in Isaac. On stable finish faster closing **helps in both engines** (+5.0 and +13.7). A different effect size and an opposite recommendation are different claims. F2 is clear on lift. Its analogue on stable finish remains uncertain.

- A shared approach is sufficient to recover a large gap. The onset-minus-full interval still permits a material approach effect. The shared quantities are commands. Measured wrist positions under replay still differ by centimetres. Dynamics, tracking, camera observations and the policy's reactions can all contribute.
- Averaging replay sources matters. For sustained lift, B gives C = +6.0 with MuJoCo commands and −5.1 with Isaac commands, pooled +0.4. For stable finish the source values are +9.5 and −12.5. Even pooled, B's native kept contrast is −3.6 [−6.6, −0.8]. Say **balanced replay missed the large closed-loop lift difference here**. Agreement across all metrics, sources and open-loop tests would be a much stronger claim.
- Tipping before lift means >45° before a >3 cm rise in this analysis. The C handovers show no clear rate-by-engine difference on tipping. In full feedback A, the same tipping contrast was **+8.7 [+2.3, +15.0]**. Faster closing reduced tipping in both engines, by unequal amounts. Keep the scope of the negative result to C.
- The lift label is five consecutive live samples ≥3 cm above the first sample, with no grasp-distance test. At 50 Hz the first and fifth timestamps are 80 ms apart. As a sensitivity check I required **six consecutive samples** with the same rise and grasp-site distance <6 cm at every sample. C was −16.15 full, −17.48 on, −5.32 end and +1.22 replay. F2 remained +12.16 [+5.91, +18.46]. This reduces concern about a transient object bounce driving the result. Proximity alone cannot establish secure contact.

##### 3. How much is really a retry?

The ratio 11.62 / 19.09 ≈ 61% describes the change in one contrast when we delay handover. Sharing commands changes the state from which the robot continues, including whether it needs another attempt. The remaining −7.47 pp cannot be assigned uniquely to retries by subtraction. I checked this directly in the `end` traces.

| End handover, all assigned trajectories | MJ c07 | MJ c13 | Isaac c07 | Isaac c13 |
|---|---:|---:|---:|---:|
| First sustained lift confirmed before the scheduled switch | 20.56% | 39.36% | 20.41% | 41.70% |
| First confirmed from switch until before a new closing run | 2.73% | 9.67% | 2.15% | 6.05% |
| First confirmed at or after a new closing run starts | 39.50% | 19.92% | 29.88% | 18.31% |
| Total sustained lift | 62.79% | 68.95% | 52.44% | 66.06% |
| Local grip command still positive at switch, separate diagnostic | 45.26% | 40.62% | 36.72% | 31.45% |

The three timing bins contribute **−2.49 [−6.15, +1.03]**, **+3.03 [+0.54, +5.47]** and **−8.01 [−12.16, −3.96]** pp respectively. Their sum is −7.47. The last bin gives −7.96 if the five-sample window must *start* at or after a new closing run. The later attempts are a credible part of the explanation. The other two terms partly cancel. These are counts per assigned trajectory, without conditioning on failed attempts, and they describe timing. They do not measure the causal value of allowing a retry. The grip at handover is often still positive because the source's opening command is precisely the command replaced by the local policy.

**Reproduction details.** In `c/replay_end/{M,I}_<object>.npz` take u = `until`. In the receiving trace use `obs[t+1, :, 49] > 0` for the raw grip at tick t, only with a valid next sample. Find the first positive run starting at t ≥ u, preceded by a nonpositive command and lasting ≥10 valid ticks. A positive continuation across u does not start a new run. With no qualifying run the second bin extends to the end. Split the first five-sample lift confirmation tick into <u, [u, new run), or ≥new run. Missing final actions are unobserved. Per condition there are 2 sources × 4 objects × 2 repeats × 128 trajectories. Exclude MuJoCo's reset pose from live pose/observation windows. Common stable finish uses the same initial plate location and tick 598 as [the common scorer](scripts/vla/q24/analyze_q31b3.py). Average the labels over objects, repeats and available source arms with equal weight per layout index. Resample those 128 indices together across all comparison cells with replacement (`numpy.random.default_rng(3505)`, 10,000 × 128 indices, percentile limits). A2 uses this draw for seed 5 and the next independent draw for seed 6, with equal seed weights. These intervals describe layout variability for the recorded policy and repeats. They do not estimate variability across independently trained policies. All task truth and validity masks are offline scoring only.

##### 4. The missing connection to a decision

[35A2](#step35a2-results) is the independent test of the two frozen choices. Its stable-finish result is worth keeping. On seeds 5 and 6, Isaac scored 48.7% for c13 and 43.2% for o07. The registered difference of +5.6 [+3.2, +7.8] passes D1 and D4. The lower limit is below 5. MuJoCo's reverse preference was uncertain and D2/D3 failed. The choices were fixed on seed 4, so this is a measured cost for this comparison. The expected cost of running an entire selection procedure on future tasks is still unknown.

**New paired calculation on those same held-out recordings.** The actual choice changed two settings. Each cell below is the difference of the two engines' effects, MuJoCo minus Isaac. Keep the signs of the opening comparison straight.

| Change | Sustained lift, pp | Common stable finish, pp |
|---|---:|---:|
| c13 − base, faster closing alone | −8.20 [−11.52, −4.75] | −3.19 [−6.32, 0.00] |
| o07 − base, slower opening alone | +0.72 [−2.05, +3.45] | +4.49 [+1.72, +7.26] |
| c13 − o07, the actual decision | **−8.92 [−12.30, −5.44]** | **−7.68 [−11.00, −4.26]** |

The third row is the first minus the second, calculated per matched layout before bootstrapping. This is an arithmetic decomposition using the unchanged policy as reference. No assumption about independently acting physical mechanisms is needed. The lift difference is largely associated with closing. **Opening accounts for a substantial part of the stable-finish difference.** Neither a handover comparison of c13 against c07 nor a lift-only test establishes why the o07 decision cost 5.6 points in Isaac. A difference between engine effects can be clear while the sign in one engine remains uncertain. The new calculation does not turn D3 into a pass.

##### 5. Next work in order of value, proposed only

1. **One short offline analysis on seed 4.** Follow the existing 35C decision rule. Use matched `on` trajectories, particularly the last shared command and the first locally chosen command. At the first local tick the previous command should still be identical. Use that as a negative control. Reproduce the logged policy output with frozen v17b 5400 and the deployed normalization before interpreting sensitivities. Group the 63 real inputs by Dex3 position/velocity, arm/waist position/velocity, IMU, camera object/plate estimates including validity, age and velocity, and previous action. Measure how paired differences in each group change the **applied rate-limited grip target and arm target**, as raw differences can disappear at saturation. Compare the rate contrast within each source and object. Use local perturbations within observed sensor ranges and check both directions. Report interactions and avoid treating impossible mixtures of sensor readings as causal evidence. If no single group gives a consistent result across both sources and several objects, stop this branch. An online change would need a separate test using only real sensor history. No paired simulator observations, engine identity, true contacts, poses or future commands may enter a deployed controller.
2. **Highest priority for the next GPU run — test the exact choice.** Freeze `base`, `o07` and `c13` before seeing unused layout seeds. Compare full feedback, equal-weight replay from both engines' base commands, and one shared-approach handover. Keep layout, object, source, horizon, gains and repeat allocation matched. Use the same common stable finish as the primary endpoint. For each mode report c13 minus o07 in each engine, the engine difference, and the direct paired change of that difference from replay to feedback. Show both sources separately. Add lift and native kept as secondary checks. Calculate precision from the existing per-layout data and freeze the budget and a practical tolerance before launch. A small or imprecise replay estimate alone cannot establish equivalence. If replay predicts the same useful choice, report that. If the two engines prefer the same setting but with different strengths, report sensitivity. Reserve “wrong choice” for a frozen rule that costs performance on independent layouts. Keep fresh evaluation layouts separate from all tuning and threshold choice.
3. **Second policy before a further intervention family.** Keep rates, robot, scoring and layouts paired and change the policy. V19c is available and useful for a related-checkpoint test. It descends from v17b. A separately trained policy would be stronger evidence. A slower arm is a useful subsequent control because its earlier result was inconsistent. Include cases where the engines agree to measure false alarms. If the result is confined to v17b, narrow the claim to this controller.
4. **Only then test a decision aid.** At a fixed rollout budget, compare replay-only selection, a small two-engine closed-loop check, choosing from one engine alone, and leaving the baseline unchanged. Use separate selection and evaluation layouts. Count how often the check rejects a beneficial change, misses a harmful one or abstains, and measure final held-out task score and compute cost. A procedure that rejects every change can look safe while giving up all useful improvements. Evaluate across multiple choices and policies before spending heavily on selection regret. The 35A2 example is sufficient for the present case study.
5. **Working headline** — *Matched command replay can miss how feedback changes the effect of grip speed across simulators.* This is a credible paper direction. The stronger contribution would be a tested way to detect a fragile controller choice cheaply. The current evidence covers one policy family, a single-object diagnostic and two simulated systems. It does not show which engine is more predictive of hardware or improve the deployed pick-and-place score. Keep v17b + look_raise_abs + done_hold as the separate task reference. Retain the source commands, switch schedules and paired trace data until the analysis can be reproduced.

<a id="step35c-results"></a>

#### Step 35C results · hand-over test · Dec 20, 2026 (05:05–08:34)

192/192 traces, no failures. Report: [report_c](output/vla/q35/report_c/report.md) (`scripts/vla/q24/analyze_q35c.py --boot 2000`).

**Validity.** Commanded hand targets identical in both engines before the switch in every cell (largest difference 0.0 rad). After the switch the applied action departs from the replay within 0.5 s in 96–100% of envs (median 100%): the policy is acting.

**F1 (main) CONFIRMED.** Shared approach, policy in control from the first grasp: C_close(on) = **−19.1 [−23.4, −15.0]** (MuJoCo c13 − c07 −6.3 [−9.6, −3.0], Isaac +12.8 [+9.1, +16.6]). Same sign and similar size for both sources (M −18.9, I −19.2) and all four objects (−14.6 to −24.6, all CIs below 0).
**F2 CONFIRMED.** Sharing the first grasp as well: C_close(end) = −7.5 [−11.9, −3.1]; C_close(end) − C_close(on) = **+11.6 [+6.2, +17.2]**.

| policy in control | MuJoCo c13 − c07 | Isaac c13 − c07 | C_close (sustained lift) |
|---|---|---|---|
| whole episode (35A closed loop) | −6.5 [−10.7, −2.0] | +10.9 [+6.9, +15.2] | −17.4 [−23.2, −11.7] |
| from the first grasp (35C on) | −6.3 [−9.6, −3.0] | +12.8 [+9.1, +16.6] | −19.1 [−23.4, −15.0] |
| after the first grasp (35C end) | +6.2 [+2.7, +9.9] | +13.6 [+9.8, +17.3] | −7.5 [−11.9, −3.1] |
| never (35B open loop) | +27.3 [+22.8, +31.9] | +26.9 [+22.8, +31.2] | +0.4 [−4.0, +4.7] |

**Secondary (pooled, MuJoCo minus Isaac; on / end).** Lift ≥ 3 cm −16.0 [−19.7, −12.2] / −8.9 [−13.7, −4.3]; stable finish −8.3 [−12.1, −4.4] / −4.2 [−8.3, −0.3]; kept −12.6 [−16.6, −8.7] / −8.1 [−12.0, −4.1]; tipping before lift +2.3 [−2.4, +7.5] / −1.3 [−5.9, +3.6]. The disagreement carries through to the finish measures but **not to tipping**: both engines tip less with faster closing by similar amounts, whatever the hand-over point. So the disagreement is in acquiring and holding the lift, not in knocking the object over.
Per object at "end": cyl 46×58 −15.6, cyl 54×58 −10.2, cyl 46×70 −3.1, box −1.0. The retry-stage part is concentrated on the two short cylinders.

**Exploratory attempt breakdown** (same definition as the 35B follow-up: attempt = closing run ≥ 10 steps; sustained lift % by attempt 1 / 2 / final, pooled over sources, objects and runs):

| | MJ c07 | MJ base | MJ c13 | IS c07 | IS base | IS c13 |
|---|---|---|---|---|---|---|
| on | 43.5 / 61.6 / 74.4 | 46.9 / 61.0 / 72.3 | 45.2 / 58.6 / 68.1 | 40.3 / 47.5 / 58.3 | 48.6 / 56.4 / 67.0 | 52.1 / 60.3 / 71.1 |
| end | 23.3 / 43.6 / 62.8 | 45.8 / 60.3 / 70.9 | 49.0 / 59.8 / 68.9 | 22.6 / 33.8 / 52.4 | 46.0 / 54.2 / 66.2 | 47.8 / 56.1 / 66.1 |

- Switch on: by the end of the first attempt c13 − c07 is MuJoCo +1.7, Isaac +11.8 (difference −10.1, about half of the final −19.1). With feedback during the first grasp, Isaac turns faster closing into more first-attempt lifts; MuJoCo does not.
- Switch end: the shared first attempt gives the same result in both engines (c07 23.3 vs 22.6, c13 49.0 vs 47.8). Afterwards MuJoCo's retries recover slow-closing failures better (c07 +39.5 pp from attempt 1 to final vs Isaac +29.8; c13 +19.9 vs +18.3). That is the residual −7.5.
- So the retry stage does contribute. The first-pass "retry" hypothesis was not entirely wrong, but it came from the wrong attempt definition and it missed the first-grasp part.

**Interpretation.**
1. The closing-rate disagreement is created by the closed-loop interaction between the frozen policy and each engine. With identical commands it vanishes (35B). It appears in full when the policy acts from the first grasp, even with an identical approach (35C on). Part of it remains when only the retries are closed loop (35C end).
2. Two stages contribute, both closed loop: feedback within the first grasp (about 60% by the F2 contrast) and retries after a failed first grasp (about 40%).
3. Most of the change across hand-over points is on the MuJoCo side (c13 − c07: +27 → +6 → −6 as the policy takes over earlier), while Isaac stays at +11 to +14 for any amount of feedback. In MuJoCo the policy's feedback cancels the open-loop benefit of faster closing; in Isaac it keeps part of it. Which engine is closer to reality is not known (no real-robot claim).
4. Method lesson: open-loop replay or system-identification-style tests of an intervention would conclude that the simulators agree. The disagreement that misleads decisions exists only in closed loop, so detection must use closed-loop tests.
5. The registered outcome rule (F1 and F2 pass) points next to which observation carries the first-grasp feedback (offline sensitivity of the policy on recorded observations, then an online test if warranted). Paused for review (user, Dec 20: write everything up and prepare the reviewer message).

Disk: `output/vla/q35` = 15 GB (a 4.0, a2 3.4, b 2.2, c 4.6), `output/vla` 31 GB. Job lists and locks removed. No runs pending.

<a id="step35c"></a>

#### Step 35C · Hand-over test: when in the closed loop is the closing-rate disagreement created? · protocol written before the runs · Dec 20, 2026 (05:10)

Why: 35B (registered rule "B1 fail → study the feedback") showed that identical open-loop commands give the same closing-rate effect in both engines (C_close +0.4 [−4.0, +4.7]), while the closed loop disagrees (35A: −17.4 [−23.2, −11.7]). The exploratory attempt analysis (35B results) suggests that most of the difference already exists by the end of the first grasp attempt. 35C moves the hand-over point between shared commands and the policy.

**Code (opt-in, defaults unchanged):** `--replay_switch` in `mj_grasp_q31b.py` and `run_policy.py` (with `--replay`): the replay file's per-env `until` step; recorded actions for t < until, the policy's own action afterwards. The policy is evaluated at every step in both modes, so its observations (including its last action = the applied action) stay consistent at the switch. Backups `/tmp/*.pre35c`. `scripts/vla/q24/make_replay_q35c.py` adds `until` to the 35B replay files. Attempt = run of closing grip commands (raw > 0) lasting ≥ 10 steps; shorter runs are start-up blips. **on**: until = start of the source's first attempt (median 0.64–0.66 s, p10 0.24–0.29, p90 1.06–1.14). **end**: until = end of the first attempt (first non-closing command after it; median 1.12–1.28 s, p10 0.67–0.85, p90 1.74–1.85). 99–100% of envs switch. Only the policy's own recorded outputs define the switch; no simulator state enters any command.

**Design:** sources M and I (the 35B replay files: 35A base run 1, seed 4); switch on / end; closing rate 0.7 / 1.0 / 1.3 (opening 1.0); both engines; 4 objects; 2 runs: 2 × 2 × 3 × 4 × 2 × 2 = 192 runs. Settings as 35B. v15 default-path recheck after the change (`output/vla/q35/repro_v15c.sh`, idle GPUs, 05:00–05:04): 55 + 55 = **110/128**, PASS. Queue launched 05:05 (`pp_q35c_00/01/10/11`); the first traces serve as the pilot (validity checked before the rest is trusted). Pilot (cyl 46×70, source M, switch on, ×0.7, run 1, 05:12): hand targets identical in both engines before the switch (0.0); applied actions equal the replay before the switch (0.0); after the switch the action departs from the replay in 100% of envs. Sustained lift MuJoCo 65.6 / Isaac 46.9%, close to 35A closed loop (63.3 / 50.0) and far from 35B open loop (22.7 / 13.3). `output/vla/q35/c_queue.sh`, traces `output/vla/q35/c/`, analysis `scripts/vla/q24/analyze_q35c.py` → `output/vla/q35/report_c/`.

**Registered hypotheses (sustained lift; pooled over both sources and four objects with equal weight; paired layout bootstrap):**
- **F1 (main).** With a shared approach and the policy in control from the first grasp (switch on), the disagreement returns: C_close(on) ≤ −5 pp with upper bound < 0.
- **F2.** Sharing the first grasp as well (switch end) removes a substantial part of it: C_close(end) − C_close(on) ≥ +5 pp with lower bound > 0.
- Descriptive: C_close along the hand-over point next to 35A (policy in control throughout) and 35B (never), per source and object; secondary outcomes lift ≥ 3 cm, tipping before lift, stable finish, kept.
- Validity: commanded hand targets identical in both engines before the switch; the applied action departs from the replay after the switch in most envs (the policy is acting).
- Outcome rules: F1 and F2 pass → the disagreement is created by the policy's feedback during the first grasp; next, find which observation carries it (finger encoders vs camera estimate vs arm state), by an offline sensitivity analysis of the policy on the recorded observations, followed by an online test if warranted. F1 passes, F2 fails → the disagreement is created after the first grasp (retries or transport); next, study that stage. F1 fails → the engine-specific approach is needed (with a shared approach the disagreement does not appear); next, study the approach (pinch offset at contact; mech table).

<a id="step35b-results"></a>

#### Step 35B results · open-loop replay · Dec 20, 2026 (03:07–04:48)

96/96 traces, no failures. Report: [report_b](output/vla/q35/report_b/report.md) (`scripts/vla/q24/analyze_q35b.py --boot 2000`).

**Validity.** Commanded hand targets are identical in both engines for every source × rate over the first 1 s (largest difference 0.0 rad). Rate check on the replays (cyl 46×70, both sources, both engines): largest closing step 0.035 / 0.050 / 0.065 of the joint range for ×0.7 / 1.0 / 1.3, opening 0.050 everywhere. Note: MuJoCo logs the post-reset hand target on an env's last alive step (a full-range jump); this also occurs in the 35A traces. The check therefore drops that step. The `rate_steps` function in `analyze_q35a.py` as it stood would have reported a MuJoCo opening step of 1.0 in every 35A condition. The 35A table had been produced by an earlier version of the function. `rate_steps` now drops that step; the regenerated 35A report is identical (same rate table, ×0.70/×1.30 in both engines; all other numbers unchanged). Labels use object height, and on that step the object is back at its start height, so lift labels cannot be inflated by it.

**B1 (main) NOT confirmed.** Sustained lift, c13 − c07, pooled over both sources and four objects: MuJoCo +27.3 [+22.8, +31.9], Isaac +26.9 [+22.8, +31.2], C_close = **+0.4 [−4.0, +4.7]**. The interval excludes the registered −5 pp, so this is a clear negative, not a lack of power. Per object −2.0, −2.0, −0.8, +6.4 (all CIs include 0).
**B2 NOT confirmed.** Source M: +6.0 [−0.3, +12.5]; source I: −5.1 [−11.3, +1.1]. Opposite signs (see "home" effect below).
**B3 (measurement).** Wrist gap between engines under identical commands, median: 3.2–3.6 cm at 0.1 s, 1.7–2.0 at 0.5 s, 2.2–2.7 at 1 s, 1.9–2.6 at 2 s, nearly the same for every rate, source and object (34C hold test: 2.0–2.7 cm at 0.2 s). The arm-response gap is a constant offset that does not depend on the closing rate.
**Secondary (pooled over sources, MuJoCo minus Isaac).** Lift ≥ 3 cm −1.8 [−6.8, +3.2]; tipping before lift −2.3 [−7.3, +2.4]; stable finish −1.5 [−4.5, +1.5]; kept −3.6 [−6.6, −0.8].

Rates (%, MuJoCo / Isaac), sustained lift:

| source | c07 | base | c13 |
|---|---|---|---|
| M (MuJoCo commands) | 29.9 / 23.0 | 60.9 / 41.6 | 55.2 / 42.4 |
| I (Isaac commands) | 23.3 / 25.0 | 49.3 / 69.9 | 52.6 / 59.4 |

**Interpretation.**
1. Without feedback the closing rate matters much more than in closed loop (open loop c13 − c07 ≈ +27 pp in both engines; closed loop 35A: MuJoCo −6.5, Isaac +10.9). Open loop, slow closing is catastrophic in both engines (sustained lift falls by about 31 to 45 pp vs base). In closed loop the policy recovers all of that in MuJoCo (73.7 vs 73.2) but only part of it in Isaac (61.0 vs 70.4).
2. By the registered outcome rule (B1 fail), the closed-loop disagreement is created by the policy's response, not by the open-loop plant response to the rate. The commanded rate itself acts the same in both engines.
3. "Home" effect (not registered): commands work best in the engine they were recorded in (base sustained lift: M 60.9 in MuJoCo vs 41.6 in Isaac; I 69.9 in Isaac vs 49.3 in MuJoCo). On stable finish and kept, the rate effect is larger in the home engine: M +9.5 [+5.8, +13.2], I −12.5 [−17.0, −8.1] (MuJoCo minus Isaac). Pooled over sources this cancels. Lesson: an open-loop comparison with commands from only one engine would have produced a spurious disagreement of either sign.

**Exploratory follow-up: where does the feedback make the difference?** (`scripts/vla/q24/analyze_q35c_fb.py` → [feedback](output/vla/q35/report_c0/feedback.md); 35A closed loop vs 35B home replays, seed 4, 1,024 episodes per cell.) The policy closes, tests, opens and retries. Closing-command runs are bimodal: blips of 2–5 steps (mostly right after the start, before contact) and attempts of ≥ 10 steps; the first attempt starts at about 0.65 s, the object first moves at about 0.8 s. Attempt = closing run ≥ 10 steps. (A first pass counted runs ≥ 3 steps, so the start-up blip was counted as attempt 1. That pass suggested a retry-stage effect, which was wrong and is not used.)

| sustained lift % | MJ c07 | MJ base | MJ c13 | IS c07 | IS base | IS c13 |
|---|---|---|---|---|---|---|
| closed loop, by attempt 1 / 2 / 3 / final | 43.7 / 60.5 / 67.7 / 73.6 | 47.1 / 63.3 / 68.4 / 73.2 | 41.7 / 57.5 / 63.0 / 67.3 | 39.5 / 47.8 / 52.6 / 60.3 | 50.7 / 57.3 / 62.1 / 69.8 | 52.1 / 60.4 / 65.5 / 71.9 |
| open loop (home replay), by attempt 1 / final | 23.5 / 29.9 | 46.2 / 60.9 | 46.6 / 55.2 | 23.0 / 25.0 | 51.8 / 69.9 | 51.6 / 59.4 |

- Closed loop, c13 − c07 by the end of the first attempt: MuJoCo −2.0, Isaac +12.6 (difference −14.6). This is most of the final closed-loop difference (−17.4), so the disagreement is mostly built during the first grasp, not by later retries.
- Slow closing, first attempt: open loop costs both engines a lot (−22.7 MuJoCo, −28.8 Isaac vs base). Closed-loop feedback recovers about the same amount in both (19 and 18 pp), and Isaac ends with the larger deficit (−3.4 vs −11.2).
- Fast closing, first attempt: no effect open loop (+0.4, −0.2); in closed loop MuJoCo loses 5.4 while Isaac gains 1.4. Here the disagreement arises only with feedback.
- These open-loop rows use home replays, so they carry the home effect; the pooled-source comparison is the registered 35B result.
- Caveat (Dec 21): in a home replay the base column is the engine's own base commands replayed, which Isaac reproduces exactly and MuJoCo nearly (Step 37 self-replay check), so open-loop contrasts against base (e.g. "slow closing costs −22.7 MuJoCo, −28.8 Isaac vs base") are inflated for base, more in Isaac. c13 − c07 (the registered B1) has no base arm and is unaffected.
- Hypothesis for 35C: the disagreement is created by feedback during the first grasp. Test it with two hand-over points (shared commands up to the start or up to the end of the first attempt, then the policy).

<a id="step35b"></a>

#### Step 35B · Open-loop replay: does the closing-rate disagreement exist without policy feedback? · protocol written before the runs · Dec 20, 2026 (night)

Why: 35A localised the lifting disagreement to the closing rate; the reviewer asked to remove the learned policy (identical motor commands in both engines). The 35A2 outcome rule sends 35B to the closing phase.

**Exploratory input (35A traces, not registered; `scripts/vla/q24/analyze_q35a_mech.py` → [mech](output/vla/q35/report_a/mech.md)):** fingers follow faster closing in both engines (finger closure 0.1 s after contact rises with the rate in both); MuJoCo fingers lag the command about twice as much (0.33 vs 0.15 rad at base). Tilt from contact to lift: MuJoCo 48° / 38° / 43° and tipping before lift 72 / 62 / 65 % for c07 / base / c13; Isaac 49° / 32° / 28° and 71 / 56 / 51 %: faster closing tips the object more than base in MuJoCo and less in Isaac. At first contact the pinch point is about 2 cm further from the object axis in MuJoCo (4.4–5.3 vs 2.4–3.0 cm) and lower.

**Code (opt-in, defaults unchanged):** `--replay <npz>` in `mj_grasp_q31b.py` and `run_policy.py` replaces the policy output by recorded raw actions (T, N, 10). `scripts/vla/q24/make_replay_q35b.py` builds them from a trace: act[t] = obs[t+1, 40:50] (the policy's own last action, no noise), held after the last observed step. Backups `/tmp/*.pre35b`. Pilot (cyl 46×70, MuJoCo-sourced base run 1 of 35A): MuJoCo self-replay keeps the wrist within 0.24 cm of the source at 2 s (closed-loop repeat: 4.9 cm), object 2.6 cm (repeat 5.3), kept 16 vs source runs 19/23/32: valid. Isaac with the same file: commanded hand targets identical to MuJoCo (difference 0.0), wrist 1.9–3.6 cm from the MuJoCo wrist over 0.1–4 s (closed-loop Isaac 2.6–24 cm). v15 default-path recheck after the change (`output/vla/q35/repro_v15b.sh`, idle GPUs, 02:53): 51 + 50 = **101/128**, below the 105–110 range, so the queue was held. The diff shows that with the flags off only unreachable branches were added. Control on idle GPUs, run back to back (02:58–03:06): current file 52 + 54 = **106**, untouched pre-Step-34 copy of `run_policy.py` 56 + 51 = **107**. PASS; the 101 was Isaac run-to-run variation (all default-path totals so far: 110, 109, 109, 105, 109, 110, 101, 106, and 107 for the old file). The control copy was deleted after the check. Queue launched 03:07 (`pp_q35b_00/01/10/11`).

**Design:** sources = the 35A base run-1 actions of each object, once from MuJoCo (M) and once from Isaac (I) (seed 4 layouts, 128 per object); closing rate 0.7 / 1.0 / 1.3 (opening 1.0) via the 35A flags; both engines; 4 objects; 2 runs. 2 × 3 × 4 × 2 × 2 = 96 runs. MuJoCo as in 35A (b5 flags, seed 4), Isaac from the 35A MuJoCo base run-1 start file. `output/vla/q35/b_queue.sh`, traces `output/vla/q35/b/`, analysis `scripts/vla/q24/analyze_q35b.py` → `output/vla/q35/report_b/`. No simulator state enters any command; state only for offline labels.

**Registered hypotheses (pooled over four objects with equal weight; paired layout bootstrap):**
- **B1 (main).** With identical open-loop commands, the closing-rate effect on sustained lift still differs: C_close = (c13 − c07)_MuJoCo − (c13 − c07)_Isaac ≤ −5 pp with upper bound < 0, pooled over both sources.
- **B2.** The same direction holds for each source separately (upper bound < 0 for M and for I).
- **B3 (measurement, no pass rule).** Wrist gap between engines under identical commands (median at 0.5, 1, 2 s; per source and rate), next to the 34C hold-test gap.
- Validity: identical commanded hand targets in both engines for the same source and rate; rate check as in 35A.
- Secondary: tipping before lift, tilt from contact to lift, lift ≥ 3 cm.
- Outcome rules: B1 pass → the difference exists in the simulated plant without feedback; next, separate arm tracking from hand–object contact (35C). B1 fail → the closed-loop policy response creates it; next, study the feedback.

<a id="step35a2"></a>

#### Step 35A2 · Held-out decision test: does following MuJoCo's choice cost performance in Isaac? · protocol written before the runs · Dec 20, 2026 (launched 00:07 Berlin, lanes `pp_q35a2_00/01/10/11`)

Why: in 35A the two engines chose different grip settings (MuJoCo: slow opening o07; Isaac: fast closing c13), but the cost of following the wrong engine could not be established without independent evaluation layouts (same-layout regret biased; disjoint halves 5.9 [−0.7, 11.7]). The reviewer asked to separate controller selection from evaluation on untouched layouts. The choices are now fixed from 35A; this step only evaluates them.

**Design:** frozen v17b 5400, arm speed 0.75, conditions base (no rate flags), **o07** (closing 1.0, opening 0.7; MuJoCo's 35A pick) and **c13** (closing 1.3, opening 1.0; Isaac's 35A pick); fresh layout **seeds 5 and 6** (256 layouts per object), same 4 objects, 3 runs per condition and engine, MuJoCo with the 34B matched flags, Isaac from the MuJoCo base run-1 start file of the same seed and object. 144 runs: `output/vla/q35/a2_queue.sh`, traces `output/vla/q35/a2/`, analysis `scripts/vla/q24/analyze_q35a2.py` → `output/vla/q35/report_a2/`. Offline labels only.

**Outcome and statistics:** stable finish (primary), kept and sustained lift (secondary), pooled over the four objects with equal weight and over both seeds (256 layouts per object), 95% paired bootstrap over layouts stratified by seed (2000).

**Registered hypotheses:**
- **D1 (main).** Following MuJoCo's choice costs performance in Isaac: Isaac c13 − o07 > 0 with lower bound > 0.
- **D2.** MuJoCo prefers its own choice: MuJoCo o07 − c13 > 0 with lower bound > 0.
- **D3 (decision reversal).** D1 and D2 both hold: the engines rank the two candidates in opposite order on untouched layouts.
- **D4 (practically misleading, the 34E rule).** Isaac c13 − o07 ≥ 5 pp with lower bound > 0.
- Reported without a rule: per object, per seed, effects vs base, the same contrasts on kept and sustained lift.

<a id="step35a2-results"></a>

#### Step 35A2 results · Dec 20, 2026 (02:41 Berlin)

Runs: 144/144 traces, 0 failed, start files identical (0.0), 00:07–02:41. Report: [report_a2](output/vla/q35/report_a2/report.md) (`analyze_q35a2.py`).

**Registered hypotheses (stable finish, pooled over four objects and seeds 5+6, 256 layouts per object):**

| | test | result | verdict |
|---|---|---|---|
| D1 (main) | Isaac c13 − o07 > 0, lower bound > 0 | **+5.6 [+3.2, +7.8]** (seed 5 +4.0 [+0.5, +7.2], seed 6 +7.2 [+3.8, +10.4]) | **CONFIRMED** |
| D2 | MuJoCo o07 − c13 > 0, lower bound > 0 | +2.1 [−0.3, +4.6] (seed 5 +3.7, seed 6 +0.5) | not confirmed |
| D3 | D1 and D2 | | not confirmed on stable finish |
| D4 | Isaac c13 − o07 ≥ 5, lower bound > 0 | +5.6 [+3.2, +7.8] | **CONFIRMED** (just: point estimate above 5, lower bound 3.2) |

Secondary (reported without a rule): kept, MuJoCo o07 − c13 **+4.5 [+2.1, +6.9]** and Isaac c13 − o07 **+5.7 [+3.2, +8.0]**: on kept the engines rank the two candidates in opposite order on untouched layouts. Sustained lift: MuJoCo +4.3 [+1.7, +6.8] for o07, Isaac +4.6 [+2.2, +7.0] for c13: also opposite. Against the unchanged controller: MuJoCo's choice o07 is −3.0 [−5.0, −1.0] in Isaac (worse than doing nothing) while +1.5 [−0.4, +3.3] in MuJoCo; Isaac's choice c13 is +2.5 [+0.2, +4.9] in Isaac and −0.7 [−2.8, +1.5] in MuJoCo.

**Reading.**
1. First registered, held-out evidence that a controller decision made in one simulator is practically misleading in the other: the change MuJoCo selects costs 5.6 pp of stable finish in Isaac relative to the change Isaac selects, and 3.0 pp relative to not changing anything. Selection was fixed on seed 4 and evaluated on fresh seeds 5 and 6.
2. The reverse cost (following Isaac, scored in MuJoCo) is smaller and not established on stable finish (2.1), but established on kept (4.5) and sustained lift (4.3). The asymmetry is consistent with 34E–35A: Isaac responds strongly to grip settings, MuJoCo weakly.
3. Sizes are modest (3–8 pp). Which engine is closer to the physical system is outside the scope of these simulations.

<a id="step35a-results"></a>

#### Step 35A results · Dec 20, 2026 (00:02 Berlin)

Runs: 168/168 traces, 0 failed, start files identical (max difference 0.0), 21:05–00:02. Rate check exact in both engines (relative closing/opening step 0.70/1.00, 1.30/1.00, 1.00/0.70, 1.00/1.30, 0.70/0.70, 1.30/1.30). Report: [report_a](output/vla/q35/report_a/report.md) (`analyze_q35a.py`), post hoc disjoint-split selection loss: [xfit](output/vla/q35/report_a/xfit.md) (`analyze_q35a_xfit.py`).

**Registered hypotheses (pooled over four objects, seed 4):**

| | test | result | verdict |
|---|---|---|---|
| H1 | stable: C_close ≤ −5, upper < 0, and C_open − C_close > 0 | C_close −8.7 [−13.6, −3.7]; C_open −7.4 [−11.5, −3.2]; C_open − C_close +1.4 [−5.3, +7.9] | **not confirmed** (both phases matter for stable finish) |
| H2 | stable: C_both ≤ −5, upper < 0 | −14.9 [−19.9, −10.2] (MJ −0.6, IS +14.3) | **CONFIRMED** (third layout seed) |
| H3 | sustained lift: H1 | C_close −17.4 [−23.2, −11.7] (MJ −6.5, IS +10.9); C_open −1.1 [−5.4, +3.0]; C_open − C_close +16.3 [+8.5, +24.3] | **CONFIRMED** |
| regret | pooled ≥ 5, lower bound > 0 (same-layout, as registered) | stable: MuJoCo picks o07, Isaac's best c13: 6.9 [2.9, 10.8]; reverse 3.5 [0.6, 9.0]; kept 7.2 [3.5, 14.9] / 4.7 [1.4, 9.2] | rule **met** as registered, but see below |

Per object, sustained lift C_close: −16.9, −22.1, −18.2, −12.5 (all CIs exclude 0); stable C_both −14.1, −16.4, −18.0, −11.2 (all exclude 0). Lift ≥ 3 cm ever gives the same picture as sustained lift (C_close −15.4, C_open −0.9). Additivity C_close + C_open − C_both ≈ 0 on every outcome (stable −1.2 [−7.9, +5.3]).

**Reading.**
1. **Grasp acquisition: the closing rate alone carries the cross-engine difference.** Faster closing lowers lifting in MuJoCo (−6.5 pp sustained lift) and raises it in Isaac (+10.9). The opening rate has no effect on lifting in either engine. This localises the 34E effect to the closing phase for acquisition, as the reviewer suspected.
2. **The opening rate matters after the lift.** On stable finish and kept, the opening contrast also differs between engines (stable −7.4: slow opening helps in MuJoCo, o07 +3.4 vs base, and hurts in Isaac, −3.2). Since lifting is unaffected, this must act in placement/release; not yet measured stage by stage.
3. The grip-rate difference replicated a third time (seeds 2, 3, 4) and the two phase effects add up.
4. **Selection.** MuJoCo's best condition is slow opening (o07); Isaac's is fast closing (c13/b13). The registered regret rule is met (6.9 [2.9, 10.8]), but this regret picks and scores on the same layouts, so the target engine's best is an upward-biased maximum over 7 noisy conditions; the bootstrap lower bound > 0 is not a valid test against "no cost". Post hoc, with selection and evaluation on disjoint random halves of the layouts: following MuJoCo costs 5.9 [−0.7, 11.7] pp of stable finish in Isaac (kept 6.8 [0.0, 16.4]); MuJoCo picks o07 in 88% of splits, Isaac c13 55% / b13 37%. **Cost plausible (~6 pp) but not established.** I will not claim the regret rule as met.
5. Per-trial excess on base > 0 for all four objects again (stable +8.3 to +29.6).

**Next (follows the registered outcome rules, user approval Dec 19 "go for whatever you believ is a corect next step"):** 35A2, a confirmatory held-out decision test on fresh layouts (MuJoCo's pick o07 vs Isaac's pick c13, plus base; seeds 5 and 6), protocol below; then 35B on the closing phase without the policy.

<a id="step34e2"></a>

#### Step 34E2 · Confirmation of 34E on new layouts · protocol written before the runs · Dec 19, 2026 (evening)

The user asked (Dec 19): "ok start the second seed repeat of 34E". Same design as [34E](#step34ce): frozen v17b 5400 and V19c 6199, conditions base / v19c / slow / gr07 / gr13, objects cyl 46×70, 46×58, 54×58, box 46×46×70, 3 runs per condition and engine, MuJoCo with the 34B matched flags, Isaac as in Step 33, Isaac starts from the MuJoCo base run-1 start file. Only the layout seed changes: **seed 3** (`output/vla/q34/e3_queue.sh`, traces `output/vla/q34/e3/`, analysis `scripts/vla/q24/analyze_q34e.py --edir output/vla/q34/e3 --seed 3 --out output/vla/q34/report_e3`). No code change to the runners since the passing v15 recheck. Simulator state only for offline labels.

**Confirmatory hypotheses (from the 34E results, outcome = common stable finish, pooled over the four objects, 95% paired layout bootstrap):**
- **H1 (main).** A faster grip closing (×1.3) has a different effect in the two engines: MuJoCo minus Isaac effect ≤ −5 pp with the upper bound of the interval < 0. Confirmed if both hold; direction reversed or interval including 0 = not confirmed.
- **H2.** The slower arm (0.5) helps more in Isaac than in MuJoCo: MuJoCo minus Isaac ≤ −5 pp with the upper bound < 0.
- **H3 (agreement).** V19c and grip ×0.7 give the same verdict in both engines: |difference| < 5 pp or interval including 0.
- **H4 (replication of 34B).** Per-trial excess disagreement on base is > 0 (lower bound > 0) for at least 3 of the 4 objects on stable finish.
- Selection regret is reported per object and pooled as in 34E, without a pass threshold; the 34E rule (pooled regret ≥ 5 pp with lower bound > 0) is re-applied.
- Seeds 2 and 3 are also reported pooled (8 objects × layouts, equal weight per seed) as a descriptive summary, not as a test.

<a id="step34e2-results"></a>

#### Step 34E2 results · Dec 19, 2026 (19:02 Berlin)

Runs: 120/120 traces, 0 failed, start files identical across conditions (max difference 0.0), lanes 16:56–19:02 on both A40s. Analysis: `scripts/vla/q24/analyze_q34e.py --edir output/vla/q34/e3 --seed 3` → [report_e3](output/vla/q34/report_e3/report.md). Descriptive seed 2+3 view: new `scripts/vla/q24/analyze_q34e_pool.py` → [report_e23](output/vla/q34/report_e23/report.md) (256 layouts per object, bootstrap within seed).

**Registered hypotheses (stable finish, pooled, seed 3):**

| | test | seed 2 (34E) | seed 3 (34E2) | verdict |
|---|---|---|---|---|
| H1 | gr13 MuJoCo − Isaac ≤ −5, upper < 0 | MJ −3.3, IS +5.5, diff −8.7 [−13.5, −4.1] | MJ −3.2 [−6.8, +0.4], IS +3.5 [−0.2, +7.2], diff **−6.6 [−11.5, −1.8]** | **CONFIRMED** (opposite signs again) |
| H2 | slow MuJoCo − Isaac ≤ −5, upper < 0 | MJ +2.1, IS +7.6, diff −5.5 [−10.5, −0.1] | MJ +1.9, IS +4.6 [+0.8, +8.4], diff −2.7 [−8.2, +3.0] | **not confirmed** (same direction, smaller) |
| H3 | V19c and gr07 agree | V19c +0.9 / +3.7; gr07 −4.6 / −6.8 | V19c +3.8 / −0.1, diff +3.8 [−1.4, +9.2] agree; gr07 +0.4 / −7.3, diff **+7.7 [+3.2, +12.1]** | **half**: V19c agrees, gr07 disagrees |
| H4 | per-trial excess > 0 on ≥ 3 of 4 objects | 4/4 | +11.5, +10.4, +16.8, +13.6 (all lower bounds ≥ +5.6) | **CONFIRMED** (4/4) |
| regret | pooled ≥ 5 with lower bound > 0 | 0 (both pick slow) | MuJoCo picks V19c, Isaac's best is slow: 4.6 [0.0, 10.7]; reverse 1.9 | **not met** |

Per object (stable, seed 3): gr13 difference −6.5, −5.2, −5.7, −9.1 (only box flagged alone); gr07 +6.5, +8.6, +12.5, +3.1 (cyl46x58, cyl54x58 flagged). Kept shows the same: gr13 −7.7 [−13.0, −2.5], gr07 +9.1 [+4.3, +13.8]. Topple per-trial excess +16.5 to +27.6, all objects. Per-object regret on stable up to 13.8 (cyl46x58, MuJoCo picks gr07, Isaac prefers slow), but every lower bound is 0.0.

**Seeds 2+3 pooled (descriptive, not a test), stable finish, pp:**

| change | MuJoCo | Isaac | MuJoCo − Isaac |
|---|---|---|---|
| V19c | +2.3 [−0.2, +4.8] | +1.8 [−1.1, +4.9] | +0.5 [−3.2, +4.3] |
| slow arm | +2.0 [−0.8, +4.6] | +6.1 [+3.2, +8.7] | −4.1 [−8.0, −0.0] |
| grip ×0.7 | −2.1 [−4.6, +0.5] | −7.1 [−9.5, −4.4] | +5.0 [+1.5, +8.3] |
| grip ×1.3 | −3.2 [−5.5, −0.8] | +4.5 [+1.8, +7.0] | −7.7 [−11.0, −4.4] |
| grip ×1.3 − grip ×0.7 (post hoc) | −1.1 [−4.1, +1.8] | +11.5 [+8.3, +14.6] | **−12.7 [−16.5, −9.1]** |

The grip-rate contrast has the same sign on all four objects (stable −14.3, −11.5, −17.4, −7.4; kept −16.5, −13.3, −18.1, −13.0; every CI excludes 0) and in each seed separately (seed 2 MJ +1.3 / IS +12.3; seed 3 MJ −3.6 / IS +10.8). Pooled regret (seeds 2+3): stable 4.2 [0.0, 7.0], topple 5.6 [0.0, 8.5], kept 1.5 / 7.4 with lower bound 0.0.

**Correction (Dec 19, after the reviewer's Step 34 review).** `--grasp_rate` scales the symmetric rate limit of the grip command in both engines (MuJoCo `GraspSynergyAction.process_actions`: `(g - self._g).clamp(-max_step, max_step)`; Isaac `run_policy.py`: `(g - gc).clamp(-g_step, g_step)`), so gr07/gr13 change closing AND opening speed. The help text of `mj_grasp_q31b.py --grasp_rate` and the protocols above call it the closing rate; that wording is wrong. Read every "grip closing" in 34E/34E2 as "grip rate (closing and opening)". The protocol text is left as registered. Further corrections from the review: a CI including 0 is not agreement ("no clear disagreement detected"; V19c seeds 2+3 +0.5 [−3.2, +4.3] lies inside a ±5 pp margin, which would be equivalence only if registered); regret 4.6 [0.0, 10.7] is unresolved, not small; the 34C hold test does not show what happens in an active grasp.

**Reading.**
1. The registered main effect replicated on new layouts: the engines disagree on the sign of the effect of faster grip closing. Read with gr07, the robust finding is a **grip-rate sensitivity difference**: in Isaac, stable finish rises steeply with the closing rate (×0.7 → ×1.3: +11.5 pp); in MuJoCo it is flat (−1.1). This contrast was chosen after seeing seed 3, so it is a hypothesis for a new test, not a confirmed result.
2. The slow-arm difference did not replicate at the registered size. It stays a weaker, same-direction effect (seeds 2+3: −4.1, upper bound at 0).
3. V19c (the retrained policy) is judged the same by both engines in both seeds. The disagreement concerns a contact-timing parameter, not the policy change.
4. Per-trial excess disagreement replicated on a third set of layouts (34B, seed 2, seed 3).
5. Selection regret is below the "practically misleading" rule in both seeds and pooled. The engines rank the grip rate differently, but in this set no condition looks best in one engine and clearly bad in the other on average. Per-object regrets of 6–14 pp all have lower bound 0.
6. Limits: one policy family, five conditions, two engines, offline labels; no mechanism yet for why the closing rate matters only in Isaac.

**Possible next step (not started, needs approval):** a registered grip-rate dose-response test on a new seed (rates ×0.5, 0.7, 1.0, 1.3, 1.6; prediction: Isaac slope > MuJoCo slope by ≥ 10 pp per unit rate), plus a hold-and-close diagnostic without the policy (finger contact onset time and object tilt at closure in both engines) to look for the mechanism. Disk: `output/vla/q34` is now 7.4 GB and `output/vla/q33` 6.1 GB; slimming is advisable before new runs.

<a id="step34ce"></a>

#### Step 34C/E · Protocol, written before the runs · Dec 19, 2026 (afternoon)

The user approved (Dec 19): "first add everything ... in the note and then yes start the next steps", using both GPUs. Frozen policies only, no training, simulator state only for offline labels. Reference unchanged.

**New opt-in code (defaults unchanged).** `scripts/isaac/run_policy.py`: `--grasp_rate` (scales the spec's grip closing rate, as MuJoCo `--grasp_rate`), `--solver_iters P,V` (default 8,4), `--body_damping LIN,ANG` (default: the USD's values), `--dump_props <json>` (PhysX masses, COMs, inertias and per-body damping as simulated). `scripts/vla/q24/mj_grasp_q31b.py`: `--mj_integrator euler|implicitfast`, `--mj_iterations`, `--dump_props`. Backups on denver: `/tmp/run_policy.py.pre34`, `/tmp/mj_grasp_q31b.py.pre34c`. The v15 default-path check is repeated as the last two jobs of the 34E queue (`output/isaac/q34e_repro_v15_s{0,1}.json`); it must give a pooled result within the earlier 109–110/128 range by Isaac run-to-run variation (±4 per seed) before the Isaac changes are committed.

**34C · Where does the arm and body response differ? (diagnostic, no decision rule).** Hold the start pose for 1 s, no policy, cyl 46×70 seed-1 layouts (`output/vla/q34/c_hold.sh`). MuJoCo (b5 flags): props dump, Euler integrator, 50 solver iterations. Isaac (encoder start): props dump, solver 32/16, body damping 0/0, both. Compare wrist and joint paths with the existing pair (MuJoCo b5 vs Isaac encoder start) and compare body inertia tensors (eigenvalues, COM) between engines. A variant "explains" the gap if it brings the median wrist gap at ticks 2–10 below half of the current 20–27 mm.

**34E · Do the engines agree on which change helps? (main test).** Fresh layouts (seed 2, 128 per object; MuJoCo base run 1 writes the start files, every other run starts from them). Objects: cyl 46×70, 46×58, 54×58, box 46×46×70. Conditions: base (v17b, arm speed 0.75, grip rate 1.0), v19c (V19c 6199), slow (arm speed 0.5), gr07 and gr13 (grip closing rate ×0.7 / ×1.3; trained range 0.7–1.3). 3 runs per condition and engine (120 runs; `output/vla/q34/e_queue.sh`, traces `output/vla/q34/e/`). MuJoCo with the 34B matched flags; Isaac as in Step 33 (`--no_delay --latency 2 --frame_period 2 --nominal_colors`).
- Primary outcome: the common stable finish (31B.3 scorer, 4 cm). Secondary: topple before rise, native kept.
- Effect of a condition = its rate minus base, same layouts, per engine; pooled over the four objects with equal weight. 95% intervals by a paired bootstrap over layouts (all conditions, runs and engines of a layout resampled together).
- **Disagreement on an effect**: |effect in MuJoCo − effect in Isaac| ≥ 5 pp with the 95% interval of the difference excluding 0.
- **Selection regret**: pick the condition with the highest pooled stable finish in one engine; regret = best rate in the other engine minus the rate of the picked condition there. Reported both ways, per object and pooled, with bootstrap intervals. Practically misleading if pooled regret ≥ 5 pp with the lower bound > 0.
- Also reported: per-trial excess disagreement on base (3 runs), as a fresh-layout replication of 34B.
- Stop rule: if no effect disagrees and pooled regret is < 5 pp, the claim "simulators recommend different changes" fails for these options and is reported as such.

##### Step 34C results · No-contact hold diagnostics (Dec 19, 14:10–14:35)

All runs: v17b start files of cyl 46×70 (seed 1), hold the start pose 1 s (arm command = start encoders, hand open), no policy. MuJoCo with the 34B matched flags. Wrist gap = median over 128 envs of the MuJoCo–Isaac wrist distance, mm, at ticks 0 / 1 / 2 / 5 / 10 / 25 / 49 (tick k ends at (k+1)·20 ms). Scripts `output/vla/q34/{c_hold.sh,c_settle.sh}`, traces and logs in `output/vla/q34/hold/`.

| Comparison | t0 | t1 | t2 | t5 | t10 | t25 | t49 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuJoCo vs Isaac (encoder start) | 10.7 | 19.1 | 26.0 | 24.1 | 25.7 | 13.1 | 7.8 |
| … Isaac solver iterations 32/16 | 10.7 | 19.1 | 26.0 | 24.0 | 25.0 | 16.0 | 11.5 |
| … Isaac body damping 0/0 | 10.7 | 19.1 | 26.0 | 24.1 | 25.7 | 13.1 | 7.7 |
| … Isaac self-collision on | 10.7 | 19.1 | 26.0 | 24.1 | 25.7 | 13.1 | 8.1 |
| … MuJoCo 50 solver iterations | 10.7 | 19.1 | 26.0 | 24.1 | 25.7 | 13.1 | 7.9 |
| … MuJoCo Euler integrator | 10.7 | 19.3 | 26.8 | 24.5 | 33.7 | 70.3 | 202 (unstable, robot falls) |
| … both settled 0.5 s first, same arm target | 18.7 | 21.9 | 24.4 | 22.9 | 17.9 | 11.0 | 8.2 |

- Repeats are exact in both engines for this test (0.00 mm between two identical runs), so every gap above is systematic.
- **Body properties identical.** New `--dump_props` in both runners: all 44 robot bodies have the same mass, COM (< 1 mm) and inertia eigenvalues (< 5%, in fact equal to the printed precision) in MuJoCo and PhysX. Gains, armature, joint damping and friction were already shown equal. The USD carries no PhysxRigidBodyAPI damping on the robot links at the queried paths; setting damping 0 changed nothing.
- **Landing at spawn.** The 31B.2 start state is the reset state, about 4–5 mm above the robot's resting height. MuJoCo's soft contacts let the robot drop over 20–40 ms (root −4.0 mm by tick 1, pelvis pitch rate −0.33 rad/s at tick 2), swinging the arm by about 0.03 rad. Isaac absorbs the drop during its 2 ms settle step (root −0.35 mm afterwards; first observation already has joint velocities up to 2 rad/s). New opt-in `--presettle S` in both runners (physics only, legs at default, arm at its start pose, hand open; MuJoCo then resets action and observation buffers and writes the start file after the settle together with the arm target it held; Isaac settles again from that file with the same arm target). Settling changes the gap only slightly (mean over ticks 1–9: 22.4 → 21.8 mm). The two engines rest at slightly different states (root 3.7 mm apart, arm 0.019 rad), and the controller's first command (encoder reading under load, as on the robot) makes both arms sag again at different speeds.
- **Thumb on the hip in arm-down starts.** A new MuJoCo `--dump_contacts` lists contact pairs at the last step. In all 54 of 128 layouts whose arm starts hanging down, MuJoCo's right thumb tip rests on the right hip roll link; Isaac shows no such contact even with self-collision on. The 1 s wrist gap is 26 mm in those layouts and 6 mm in ready-pose starts (joints within 0.001 rad), correlation of the gap with the start shoulder roll 0.82. Also seen in MuJoCo at start: hip yaw link touching the table (9–11 layouts), fingers touching the table, cube or plate (up to 10 ready-pose layouts).
- **Does the start-pose contact drive the outcome disagreement? No.** Splitting 34B (b5 vs Isaac) by start pose: topple excess arm-down / ready = +25.0 / +23.0 (46×70), +15.3 / +18.8 (46×58), +20.9 / +32.4 (54×58), +23.0 / +24.3 (box); stable finish +5.9 / +12.5, +7.5 / +11.6, +23.1 / +22.8, +14.8 / +14.1. Ready-pose starts, where the hold converges to 6 mm, disagree as much or more.
- **Isaac exit codes.** `scripts/isaac/run.sh` returned 0 for a run that crashed on a missing file. Queues and analyses therefore check that each trace exists instead of trusting exit codes.

**34C interim conclusion.** The early arm and body response differs between the engines for identical commands and identical body, joint and actuator parameters. It is not removed by more solver iterations, link damping, MuJoCo iterations, self-collision or a settled start. Two concrete start-up effects exist (landing drop, thumb–hip contact in arm-down starts), but neither explains the outcome disagreement. Running now: a direct outcome test with settled starts in both engines (`output/vla/q34/c_settle_grasp.sh`, cyl 46×70 and 54×58, 3 + 3 runs, analysis `scripts/vla/q24/analyze_q34c.py`). Locating the remaining dynamics difference would need single-joint tests outside the task environment (fixed base, one joint stepped), proposed as 34D.

**34C outcome test · settled start (finished 15:45).** `output/vla/q34/c_settle_grasp.sh 0`, traces `output/vla/q34/settle/`, [report](output/vla/q34/report_c/report.md) (`scripts/vla/q24/analyze_q34c.py`). v17b, seed-1 layouts, MuJoCo b5 + `--presettle 0.5` (3 runs) vs Isaac `--presettle 0.5 --start_arm_from_encoder` from the settled MuJoCo start file (3 runs), compared with the unsettled 34B pair (10 + 10). During MuJoCo's settle the object in layout 98 of cyl 46×70 was disturbed by 1.7 cm (kept in the analysis); none in cyl 54×58.

| Object | Outcome | Rate MJ / IS, usual start | Rate MJ / IS, settled | Excess, usual | Excess, settled | Change |
|---|---|---|---|---|---|---|
| cyl 46×70 | topple | 57.6 / 62.4 | 59.6 / 69.3 | +23.8 | +16.8 | −7.0 [−15.2, +1.2] |
| cyl 46×70 | kept | 19.9 / 31.2 | 14.6 / 28.1 | +10.3 | +11.3 | +1.0 [−3.9, +6.1] |
| cyl 46×70 | stable | 21.2 / 26.1 | 17.7 / 26.8 | +9.7 | +12.8 | +3.1 [−2.2, +8.7] |
| cyl 54×58 | topple | 24.7 / 36.6 | 30.5 / 38.8 | +27.6 | +24.9 | −2.7 [−11.5, +6.2] |
| cyl 54×58 | kept | 52.2 / 60.3 | 42.7 / 64.1 | +20.2 | +27.4 | +7.3 [−0.9, +15.9] |
| cyl 54×58 | stable | 53.6 / 53.4 | 47.4 / 53.9 | +22.9 | +23.8 | +0.9 [−7.2, +8.0] |

A settled start does not reduce per-trial disagreement (all intervals include 0). It lowers MuJoCo's own kept and stable rates, so the aggregate gap grows. The landing transient is not the cause. Settle stays an opt-in diagnostic; the standard protocol is unchanged.

##### Step 34E results · Do MuJoCo and Isaac agree on which change helps? (finished 16:32)

120/120 traces (`output/vla/q34/e/`, queue `output/vla/q34/e_queue.sh`, four lanes 14:10–16:32), start files identical across all conditions (max difference 0.0), none missing. [Report](output/vla/q34/report_e/report.md), `scripts/vla/q24/analyze_q34e.py --boot 2000` (bootstrap seed 3402). Fresh layouts (seed 2), 128 per object, 3 runs per condition and engine. Effects = condition minus base, pp, pooled = equal-weight mean of 4 objects, 95% paired layout bootstrap.

**Primary outcome, common stable finish.** Rates MuJoCo / Isaac, pooled: base 39.8 / 42.7, V19c 40.7 / 46.4, slow 41.9 / 50.3, grip ×0.7 35.2 / 35.9, grip ×1.3 36.5 / 48.2.

| Change vs base | MuJoCo effect | Isaac effect | MuJoCo − Isaac | Registered rule |
|---|---:|---:|---:|---|
| V19c | +0.9 [−2.6, +4.6] | +3.7 [−0.8, +7.9] | −2.8 [−7.9, +2.5] | agree |
| arm speed 0.5 | +2.1 [−1.6, +6.0] | +7.6 [+3.3, +11.5] | −5.5 [−10.5, −0.1] | **disagree** (same sign, size differs) |
| grip rate ×0.7 | −4.6 [−8.1, −0.9] | −6.8 [−10.6, −3.3] | +2.3 [−2.5, +7.4] | agree (both harmful) |
| grip rate ×1.3 | −3.3 [−6.3, −0.2] | +5.5 [+1.8, +9.1] | −8.7 [−13.5, −4.1] | **disagree, opposite signs** |

Per object, disagreements: grip ×1.3 on cyl 46×70 (MuJoCo −6.8, Isaac +9.4, difference −16.1 [−24.2, −8.3]) and cyl 54×58 (−2.3 vs +8.3, −10.7 [−20.8, −1.3]); slow on cyl 46×70 (−3.9 vs +6.0, −9.9 [−19.8, −0.3]). The same pattern holds on native kept (grip ×1.3 pooled −5.1 vs +4.6, difference −9.7 [−14.4, −5.2]; slow −3.3 vs +2.3, −5.6 [−11.4, −0.1]) and on topple (grip ×1.3 +1.2 vs −8.2, difference +9.4 [+4.1, +15.4]; per object also slow on cyl 46×58 +5.2 vs −13.8 and grip ×0.7 on cyl 46×58 / 54×58 in opposite directions).

**Selection regret (stable finish).** Pooled, both engines pick "slow": regret 0.0 [0.0, 8.7] (MuJoCo's pick judged in Isaac) and 0.0 [0.0, 6.4] (reverse). Per object: cyl 46×70 MuJoCo picks V19c while Isaac's best is grip ×1.3, regret in Isaac 6.0 [0.5, 13.8] and in MuJoCo 9.1 [0.8, 14.8]; cyl 54×58 1.6 / 7.6; box 0.0 / 2.3; cyl 46×58 both pick slow. On kept, pooled picks differ (MuJoCo V19c, Isaac grip ×1.3): regret 2.0 [0, 9.0] in Isaac, 6.0 [0, 9.2] in MuJoCo; cyl 46×70 7.3 [1.6, 15.1] and 9.4 [4.2, 16.1].

**Fresh-layout replication of 34B (base, 3 runs).** Per-trial excess, stable finish: +8.7, +4.8, +19.1, +16.8 (cyl 46×70, 46×58, 54×58, box; all lower bounds > 0); topple +23.8, +16.8, +18.9, +18.9; kept +10.3, +4.9, +16.3, +21.6.

**v15 default-path recheck after all Step 34 Isaac flags.** Last two queue jobs (run while 34E Isaac jobs shared the GPUs): seed 0 51/64, seed 1 54/64 = 105/128, below 109–110. Repeated at 16:40 on idle GPUs (`pp_q34v0/1`, `output/isaac/q34e2_repro_v15_s{0,1}.json`): 54 + 55 = **109/128**, falls 1 + 0, identical to the 34A, 31B.3 and original results. PASS; the 105 reflects Isaac run-to-run variation under load. `scripts/isaac/run_policy.py` can be committed.

**Verdict against the registered rules.** The engines disagree on the effect of two of four changes on the task outcome: a faster grip closing (×1.3) is harmful in MuJoCo and helpful in Isaac (opposite signs, pooled and on two objects), and the benefit of a slower arm is about 3.6 times larger in Isaac. V19c and a slower grip closing get the same verdict in both. The pooled best choice is the same (slow arm) so pooled regret is 0 and the "practically misleading" rule (pooled regret ≥ 5 pp with lower bound > 0) is not met; per object, the tall narrow cylinder gives a 6–9 pp regret with lower bounds above 0 in both directions. The stop rule is not triggered (effects disagree). Per-trial disagreement replicates on fresh layouts. Caveats: one policy family (v17b and its fine-tune V19c), five options, four objects, one layout seed, 3 runs per cell; MuJoCo with the 34B matched flags; several comparisons (no correction for multiplicity, the grip ×1.3 pooled result is the clearest at about 3.7 standard errors).

<a id="step34"></a>

#### Step 34A/B · Do MuJoCo-only evaluation differences explain the engine disagreement? · Dec 19, 2026

**Why.** The [Step 33 review](#step33-review) and the reviewer's follow-up found three MuJoCo-only differences in the Step 33 evaluation: the training finger offset (±0.05 rad per joint per episode, identical across repeats of a layout because the seed is fixed), the emulated balance feedback on the legs (random ankle/hip gains and 0–5 step delay), and the 5 cm cube inertia on every object. Isaac has none of these. Question: how much of the cross-engine disagreement do they cause? Frozen v17b 5400 only, no training, simulator state only for offline labels. The user approved using both GPUs (Dec 19).

**34A · v15 default-path check (PASS).** `scripts/isaac/run_policy.py` with all opt-in options off (`output/vla/q34/repro_v15.sh`): seed 0 52/64, seed 1 57/64, **109/128**, identical to the 31B.3 check (109) and the original reproduction (110). Results `output/isaac/q34_repro_v15_g{0,1}.json`. The shared Isaac script can be committed.

**Code (opt-in, default path unchanged).** `scripts/vla/q24/mj_grasp_q31b.py`: `--no_finger_offset`, `--plain_hold` (balance gains and delay set to 0; the RNG draws stay, so layouts are identical), `--obj_inertia` (solid inertia of the actual object, same 0.101 kg mass, written in place to the shared `body_inertia` row, read back from Warp), `--foff_seed` (finger offsets from an own generator, new per repeat), and diagnostics `--hold` (arm command = start encoders, hand open, as Isaac `--hold`) and `--seconds`. Checks: default run = Step 33 (start files identical, thumb offset median 0.0256 / max 0.050 rad as the reviewer measured, kept 26 within the 17–33 range of 9 earlier repeats); all 6 new start files identical to 31B.2; foff offsets uncorrelated across runs (r = 0.007). Backup of the previous script on denver `/tmp/mj_grasp_q31b.py.pre34`.

**34B · Result: removing the three differences does not reduce the disagreement.** 10 same-start runs per group, 128 layouts (`output/vla/q34/b`, 60 runs; [report](output/vla/q34/report/report.md), `scripts/vla/q24/analyze_q34.py`). The b0 numbers reproduce the reviewer's Step 33 excess exactly. Excess = cross-engine run-pair disagreement minus mean within-engine disagreement, pp, 95% layout bootstrap.

| Outcome | Object | Excess vs Isaac, Step 33 MuJoCo (b0) | Excess, all three fixed (b5) | Change b5 − b0 |
|---|---|---:|---:|---:|
| topple | cyl 46×70 | +21.5 [16.2, 27.1] | +23.8 [18.1, 29.9] | +2.3 [−3.5, +8.3] |
| topple | cyl 46×58 | +12.3 [8.4, 16.2] | +17.3 [12.4, 22.5] | +5.0 [+0.1, +10.1] |
| topple | cyl 54×58 | +28.3 [21.8, 34.6] | +27.6 [21.8, 33.7] | −0.7 [−6.1, +4.3] |
| topple | box 46×46×70 | +29.7 [22.6, 36.7] | +23.7 [17.7, 30.4] | −5.9 [−13.4, +1.5] |
| stable finish | cyl 46×70 / 46×58 / 54×58 / box | +9.7 / +8.7 / +19.2 / +12.4 | +9.7 / +9.9 / +22.9 / +14.4 | 0.0 / +1.1 / +3.7 / +2.0 (all CIs include 0) |

- The fixes do change MuJoCo's own per-layout outcomes (b5 vs b0 excess +10 to +14 pp on topple, +2.5 to +10 on stable finish), but not towards Isaac. Aggregate rates move by a few points only.
- **Calibration sensitivity (reviewer's coupling concern, confirmed).** Redrawing the ±0.05 rad finger offsets per run raises within-MuJoCo topple disagreement from 20–21% to 32–34% and lowers the repeat AUC from 0.92 to 0.78 (46×70) and 0.87 to 0.71 (46×58); stable finish 0.83 → 0.65 and 0.65 → 0.57. A fixed per-layout calibration draw inflated the Step 33 repeat AUCs. Sub-degree finger calibration alone changes many individual outcomes. Cross-engine disagreement in % is unchanged (39.8 vs 41.5); the lower excess with foff only reflects the larger within-MuJoCo spread.
- **Before contact, without any policy.** The early wrist gap to Isaac is about 30 mm at tick 10 for b0, b5 and foff alike. Holding the start pose for 1 s with no policy (`output/vla/q34/hold.sh`; Isaac `--hold`, MuJoCo `--hold`, same starts) gives a wrist gap of 20–27 mm between 0.02 and 0.2 s, falling to about 8 mm at 1 s. Arm joints differ by up to 0.04 rad at 0.1 s; Isaac's shoulder roll overshoots within 0.1 s while MuJoCo's arm sags slowly; root height differs by 2–5 mm. Isaac `--start_arm_from_encoder` changes this by only about 2 mm (the start interpolation from the default pose makes the elbow dip about 0.045 rad in the first 20 ms, a small part). The compiled MuJoCo model and Isaac's props agree on all checked parameters (kp, kd, armature, joint damping and friction 0, effort limits, total mass 34.394 kg; integrator implicitfast, 2 ms). Candidates not yet checked: link inertia tensors after USD conversion, PhysX body damping defaults and solver iterations (8/4), solver and integrator differences.

**Interpretation.** The engine disagreement on individual grasps is robust to the three known evaluation differences. Its earliest visible source is a different arm and body response to identical commands with identical nominal parameters, present before contact and without a policy. Separately, individual outcomes are sensitive to calibration at the 0.05 rad level, which limits per-trial agreement between any two slightly different models. This shifts weight to the intervention level (do the engines agree on which change helps?) as the meaningful question, while per-trial disagreement remains a measured property.

**Next (proposed).** 34C: controlled no-contact response tests (hold and slow arm moves from identical starts, 500 Hz targets) with opt-in PhysX settings (solver iterations, body damping) and an inertia-tensor comparison, to locate the dynamics difference. 34E: intervention comparison on fresh layouts in both engines with existing options (v17b vs V19c, arm speed, grip closing rate), reporting effect agreement and selection regret. No PPO or GR00T training.

##### Step 34A/B · Full details (what was run, in order, and every check)

**Timeline (Dec 19, Berlin).** 13:15 v15 check started on both GPUs (`pp_q34r0`, `pp_q34r1`), finished 13:19 / 13:20. 13:16–13:24 MuJoCo flags added and tested. 13:24 34B queue started, four lanes (`pp_q34b_00/01/10/11`, two per GPU), 60 jobs, finished 13:40. 13:26 hold diagnostics (`pp_q34h_mj`, `pp_q34h_is`). All sessions closed; GPUs idle afterwards.

**Commands.**
- v15 check: `bash output/vla/q34/repro_v15.sh <gpu>` runs `scripts/isaac/run.sh scripts/isaac/run_policy.py --export logs/rsl_rl/g1_pick_place/2026-12-11_14-03-05_v15_bodysafe/export --num_envs 64 --push_level 4 --self_collision --seed <gpu> --appearance_from logs/rsl_rl/g1_pick_place/2026-12-05_08-58-09_v11b/export/deploy_spec.json --name q34_repro_v15_g<gpu>`. It refuses to overwrite an existing result.
- 34B: `bash output/vla/q34/b_queue.sh make`, then `bash output/vla/q34/b_queue.sh <gpu> <lane>`. Each job: `uv run python scripts/vla/q24/mj_grasp_q31b.py --run logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real --checkpoint model_5400.pt --object <obj> --num_envs 128 --seed 1 <flags> --out output/vla/q34/b/mj_<cond>_v17b_<obj>_s1_r<r>`, with b5 = `--no_finger_offset --plain_hold --obj_inertia` and foff = `--plain_hold --obj_inertia --foff_seed <r>`. Run 1 keeps its start file for the layout check; later start files are deleted.
- Hold: `bash output/vla/q34/hold.sh mj` (MuJoCo `--hold --seconds 1`, default and b5) and `bash output/vla/q34/hold.sh is` (Isaac `--hold --seconds 1 --init_from output/vla/q31b2/runs/mj_v17b_cyl46x70_s1_init.npz --object cyl:0.046x0.070 --no_delay --latency 2 --frame_period 2 --nominal_colors`, with and without `--start_arm_from_encoder`). Traces in `output/vla/q34/hold/`, Isaac JSONs `output/isaac/q34_hold_{def,enc}.json`.
- Analysis: `.venv/bin/python -B scripts/vla/q24/analyze_q34.py --boot 2000` writes `output/vla/q34/report/{report.md,summary.json}`. It uses `analyze_q31b2.load` (drops the MuJoCo terminal sample), the Step 33 topple label (tilt > 45° before the first 3 cm rise, live horizon), native kept, and `analyze_q31b3.score` stable finish at 4 cm with the initial plate centre. Groups: mj_b0 = 31B.2 main + rep + 32A r1–8; is = 31B.2 main + rep + Step 33 r1–8; mj_b5 / mj_foff = r1–10. Bootstrap seed 3401, layouts resampled with all runs kept together.

**v15 check, all runs on file (success of 64, falls).**

| Run | seed 0 | seed 1 | Pooled |
|---|---:|---:|---:|
| Original (Dec 11) | 57, 1 | 52, 2 | 109 |
| Reproduction (Dec 11) | 53, 2 | 57, 0 | 110 |
| 31B.2 check | 54, 0 | 55, 2 | 109 |
| 31B.3 check | 54, 1 | 55, 0 | 109 |
| **Step 34A** | **52, 2** | **57, 2** | **109** |

**How the flags work (all opt-in; the default path is unchanged).**
- `--no_finger_offset` sets `finger_offset = 0` in the grasp action. `torch.rand` is still drawn and multiplied by 0, so the RNG stream and the layouts stay the same.
- `--plain_hold` sets the five balance-gain ranges and `delay_steps` to (0, 0). The draws still happen; the feedback term is exactly 0, so leg targets = default − encoder bias (bias 0 here). This is the Isaac behaviour (held joints at default targets). Setting `balance=False` instead would skip the RNG draws and change the layouts, so it was not used.
- `--obj_inertia`: the object body (id 47, mass 0.101 kg in MuJoCo; Isaac uses the spec mass 0.1 kg) gets the solid inertia of its shape. Cylinder 46×70: old (cube) [4.17, 4.17, 4.17]e−5, new [5.46, 5.46, 2.67]e−5 kg m². The field `body_inertia` is not expanded per env: it is one row broadcast with stride 0. The first attempt (`bi[..., b, :] = ...`) failed with "more than one element of the written-to tensor refers to a single memory location". The fix writes row 0 (`bi[0, b] = ...`), synchronises, calls `recompute_constants(set_const_0)` and reads the value back from both the bridge and `wp_model.body_inertia` (identical). The body COM offset is asserted to be 0.
- `--foff_seed r` wraps `GraspSynergyAction.reset`: the original reset runs (its RNG draws are kept), then the offsets are replaced from an own CUDA generator seeded 200003 + r, uniform ±0.05 rad, and saved in the trace (`foff`). Check: thumb_0 target at step 1 equals the stored offset (difference 0); runs 1 and 2 correlation 0.007, mean |difference| 0.033 rad.
- `--hold` replaces the action by `(q_arm_start − default) / scale` for the 9 arm joints and −1 for the grip, as Isaac `--hold`. `--seconds` shortens the episode.

**Verification of the MuJoCo changes.** The default run (cyl 46×70, seed 1) had start files identical to 31B.2 (max difference 0.0), observations equal to the 32A repeat 1 at the first sample (3e−5), thumb_0 offset median 0.0256 and max 0.0500 rad (same as repeat 1 and as the reviewer measured), and kept 26 vs 17–33 in 9 earlier repeats. The all-fixes run had identical start files and thumb_0 target 0 everywhere. All six run-1 start files of the queue (b5 four objects, foff two) are identical to 31B.2.

**34B, all numbers (v17b, 128 layouts, 10 runs per group; rate %, within-group run-pair disagreement %, repeat leave-one-run-out AUC, excess vs Isaac in pp).**

| Outcome | Object | mj_b0 rate / within / AUC | mj_b5 | mj_foff | Isaac | Excess b0 → b5 → foff |
|---|---|---|---|---|---|---|
| topple | cyl 46×70 | 64.2 / 21.2 / 0.897 | 57.6 / 20.3 / 0.919 | 59.2 / 34.0 / 0.782 | 62.4 / 14.9 / 0.949 | +21.5 → +23.8 → +15.4 |
| topple | cyl 46×58 | 72.4 / 20.5 / 0.880 | 73.8 / 21.5 / 0.865 | 73.7 / 32.1 / 0.705 | 72.0 / 19.7 / 0.905 | +12.3 → +17.3 → +8.9 |
| topple | cyl 54×58 | 25.5 / 15.0 / 0.925 | 24.7 / 14.1 / 0.942 | – | 36.6 / 15.7 / 0.940 | +28.3 → +27.6 |
| topple | box 46×46×70 | 34.8 / 8.1 / 0.978 | 30.3 / 8.7 / 0.969 | – | 24.8 / 7.8 / 0.962 | +29.7 → +23.7 |
| kept | cyl 46×70 | 18.0 / 21.0 / 0.764 | 19.9 / 24.8 / 0.749 | 21.0 / 29.9 / 0.657 | 31.2 / 27.0 / 0.812 | +11.3 → +10.3 → +8.3 |
| kept | cyl 46×58 | 11.7 / 18.2 / 0.659 | 11.6 / 19.2 / 0.626 | 11.3 / 20.0 / 0.515 | 31.6 / 33.5 / 0.713 | +9.6 → +8.9 → +8.6 |
| kept | cyl 54×58 | 56.8 / 27.3 / 0.855 | 52.2 / 25.6 / 0.871 | – | 60.3 / 28.9 / 0.839 | +18.6 → +20.2 |
| kept | box | 78.5 / 21.4 / 0.831 | 75.3 / 22.3 / 0.829 | – | 69.2 / 26.6 / 0.823 | +11.1 → +16.1 |
| stable | cyl 46×70 | 20.1 / 22.3 / 0.792 | 21.3 / 22.4 / 0.825 | 22.6 / 31.4 / 0.645 | 26.1 / 22.7 / 0.853 | +9.7 → +9.7 → +6.7 |
| stable | cyl 46×58 | 10.7 / 15.8 / 0.707 | 9.4 / 15.1 / 0.649 | 9.5 / 16.6 / 0.568 | 25.5 / 26.0 / 0.786 | +8.7 → +9.9 → +8.1 |
| stable | cyl 54×58 | 56.3 / 26.0 / 0.869 | 53.6 / 23.2 / 0.895 | – | 53.4 / 27.5 / 0.858 | +19.2 → +22.9 |
| stable | box | 75.2 / 22.7 / 0.840 | 72.7 / 23.9 / 0.823 | – | 77.8 / 19.7 / 0.852 | +12.4 → +14.4 |

Paired change in excess, b5 − b0 [95%]. Topple: +2.3 [−3.5, 8.3], +5.0 [0.1, 10.1], −0.7 [−6.1, 4.3], −5.9 [−13.4, 1.5]. Kept: −1.1 [−4.2, 2.2], −0.8 [−3.1, 1.9], +1.6 [−3.3, 6.4], +5.0 [1.0, 9.1]. Stable: 0.0 [−3.5, 3.5], +1.1 [−1.2, 4.0], +3.7 [−1.5, 8.5], +2.0 [−1.8, 6.0] (order cyl 46×70, 46×58, 54×58, box). Within MuJoCo, b5 vs b0 excess is +13.6, +10.9, +9.6, +17.7 pp on topple. The fixes change many individual MuJoCo outcomes without moving them towards Isaac.

**Investigation of the pre-contact gap (in the order done).**
1. Early wrist distance to Isaac (median mm at ticks 1 / 5 / 10 / 25) is about 10.7 / 28.5 / 30–32 / 26–29 for b0, b5 and foff on all objects. The fixes do not touch it.
2. At the first sample (tick 0) MuJoCo and Isaac observations are identical (median difference 0) and the first actions are identical (last-action at tick 1 equal). After one 20 ms control period the joints differ already (median max 0.028 rad; env 0 elbow 1.211 vs 1.088 rad, joint velocities up to 4 rad/s apart).
3. Per arm joint, the movement in that first period vs the commanded change: MuJoCo moves 5–10% of the command (PD lag, as expected); Isaac moves 2–4 times more and in directions unrelated to the command (elbow mean −0.040 rad).
4. Isaac's first observation already has joint velocities (90th percentile up to 0.5 rad/s, max 2.0) after the single 2 ms settle step that `run_policy.py` runs before the loop; MuJoCo starts at exactly 0. Root height: Isaac −5.3 mm at tick 0, MuJoCo −2.2 mm (both about −5.4 mm from tick 5 on).
5. Isaac's arm interpolation in the first control period starts from the default pose (elbow 0) unless `--start_arm_from_encoder`. The 31B.3 traces (`output/vla/q31b3/start/q31b3_{default,encoder}_g{0,1}.npz`, reused without new runs) give a first-period joint gap of 0.028 vs 0.026 rad: a small part.
6. Hold test without a policy, MuJoCo b5 vs Isaac (median mm): wrist 11.0 / 19.7 / 26.8 / 25.0 / 25.0 / 13.0 / 8.3 at ticks 0 / 1 / 2 / 5 / 10 / 25 / 49; wrist relative to the root similar (9.0 → 28.1 → 7.8); root 1.3–5.1. Isaac encoder start vs Isaac default: 2.1 / 2.0 / 2.2 / 1.7 / 1.4 / 1.4 / 0.5 mm. MuJoCo default vs b5: 0.0 → 4.3 mm. Mean joint angles relative to default: Isaac elbow dips 0.540 → 0.496 → 0.546 in the first two ticks; Isaac shoulder roll 0.111 → 0.165 at tick 5 → 0.150, MuJoCo 0.112 → 0.123 → 0.128. Arm drift from start after 1 s is similar in both (e.g. shoulder roll 0.045 vs 0.042, wrist pitch 0.041 vs 0.024 rad).
7. Compiled MuJoCo model (mjlab env, startup DR removed) vs `output/isaac/props_isaac.json`. Waist, right arm, thumb, knee and ankle joints: kp, kd, armature and effort limit identical; MuJoCo joint damping and frictionloss 0, Isaac joint friction 0; Warp copies equal to the C model; total mass 34.394 kg in both, no body mass mismatch. MuJoCo `implicitfast`, 2 ms, 10 iterations, pyramidal cone. Isaac: PhysX, solver position/velocity iterations 8/4, `max_depenetration_velocity` 1.0, other rigid body properties from the USD.

**Mistakes and fixes during the work.** (a) Shared `body_inertia` write error, fixed as above. (b) My first check looked for the MuJoCo v17b repeats in `output/vla/q33/reps`; they are in `output/vla/q32a/reps` (q33 holds Isaac v17b and both V19c). (c) A `tail -2` over several files failed; harmless. No data were lost or overwritten; the earlier Isaac JSONs and 31B.3 traces were only read.

**Files.** New: `scripts/vla/q24/analyze_q34.py`, `output/vla/q34/{repro_v15.sh,b_queue.sh,hold.sh}`, logs `output/vla/q34/{b_lane*.log,hold_*.out,repro_*.out,q34_repro_v15_g*.log}`, report `output/vla/q34/report/`, traces `output/vla/q34/b/` (60 × 25 MB, 1.5 GB) and `output/vla/q34/hold/`. Changed: `scripts/vla/q24/mj_grasp_q31b.py` (flags above). `scripts/isaac/run_policy.py` unchanged in 34A/B.

<a id="step33"></a>

#### Step 33 · How predictable is a grasp outcome, and do the two engines agree on which grasps fail? (Claude, Dec 19 ~05:40)

**Read the [independent review](#step33-review) before using the claims below.** The original report is preserved for traceability. The review supersedes the interpretation of a ceiling, the four-object probe description and the claim that transfer calibration is solved.

Follows from [Step 32A](#step32a), at the user's request (Dec 18, evening): test the two candidate ideas overnight,
(A) a predictability ceiling and (B) monitor transfer across engines. Offline only: frozen v17b 5400 and V19c 6199, no
training. Simulator state is used only for labels, the ceiling and an offline reference predictor. Robot-side
predictors use only the Step 32A robot features (own camera mask and depth shape features, encoders, own commands,
estimate). All results are exploratory (not registered).

**Runs (226 + 32, all finished, none failed)**
- Isaac same-start replicates: 8 more per object for v17b on 4 objects, and 9 for V19c on 2 narrow cylinders. They use
  the 31B.2 MuJoCo init files, giving 10 runs per layout × 128 layouts in each engine.
- MuJoCo V19c replicates: r1–8.
- Start-shift sweep (MuJoCo, v17b): object start moved by δ = 1, 2, 5, 10, 20, 40 mm in a random direction, 8 shifts
  per δ, 4 objects. This uses the new opt-in flag `mj_grasp_q31b.py --obj_jitter_mm --jitter_seed`. It intercepts the
  pose written by `reset_layout`, so the rest of the layout is identical. Checked: a 10 mm shift gave exactly 10 mm,
  with robot, table and joints unchanged.
- A first version of the sweep had a shell-quoting bug: the three cylinders shared file names. It was deleted and fully
  rerun.

**1. The replicate ceiling holds in both engines and for both policies.** Leave-one-run-out AUC, 95% CI over layouts.

| | topple | lifted | kept |
|---|---|---|---|
| MuJoCo v17b | 0.88–0.98 | 0.69–0.92 | 0.66–0.85 |
| Isaac v17b | 0.90–0.96 | 0.71–0.93 | 0.71–0.84 |
| V19c (both engines, narrow cylinders) | 0.89–0.94 | 0.72–0.82 | 0.69–0.80 |

- CIs are about ±0.02–0.06. With 5 runs instead of 10 the estimates are 0.02–0.07 lower, so R = 10 is close to
  converged.
- **Correction to 31B.2.** Replicates are not identical until contact. Float-level differences (10⁻⁵ in the
  observation at 0.1 s) grow through the closed loop and reach 1 mm of wrist difference a median of 0.04–0.10 s before
  the first contact. In 34–50% of layouts this happens more than 0.1 s before contact, but at sub-mm level.

**2. How the ceiling drops when the start is known less precisely (MuJoCo, v17b).**
- Setup: each shifted run is scored by the outcome rate of the unshifted replicates of its layout. This is an ideal
  predictor that knows the nominal start but not the shift. The policy re-aims, so the pinch point relative to the
  object moves by only 5 / 11–12 / 18–19 mm for δ = 5 / 20 / 40 mm.

| object | topple δ = 0 / 5 / 20 / 40 mm | kept δ = 0 / 5 / 20 / 40 mm |
|---|---|---|
| cyl46x70 | 0.90 / 0.82 / 0.77 / 0.71 | 0.76 / 0.72 / 0.67 / 0.63 |
| cyl46x58 | 0.88 / 0.80 / 0.76 / 0.74 | 0.66 / 0.61 / 0.62 / 0.62 |
| cyl54x58 | 0.93 / 0.80 / 0.74 / 0.64 | 0.85 / 0.75 / 0.72 / 0.66 |
| box46x46x70 | 0.98 / 0.90 / 0.81 / 0.71 | 0.83 / 0.75 / 0.69 / 0.61 |

- The decline is gradual, not a cliff.
- The robot's camera error before contact is about 1–2 cm (Step 32A). At that precision the attainable topple AUC
  before contact is about 0.74–0.81.
- The robot-side probe at `t_close` reaches 0.63 (MuJoCo) / 0.74 (Isaac). So it is within about 0.0–0.15 of the bound
  set by its own perception precision.

**3. Where the information appears (fresh layouts; train on seed 1, test on seed 2).**

| decision time | robot topple AUC (mj / is) | full sim state, offline (mj / is) | pooled replicate ceiling (mj / is) |
|---|---|---|---|
| t_close | 0.63 / 0.74 | 0.63–0.69 / 0.69–0.71 | 0.94 / 0.95 |
| t_close + 0.2 s | 0.63 / 0.74 | 0.83 / 0.88 | |
| t_close + 0.4 s | 0.83 / 0.89 | 0.94 / 0.96 | |

- "Full sim state" is a logistic or small MLP model on simulator state; it is an offline reference only.
- Even full-state simple models do not reach the pre-contact ceiling: the deciding detail is finer than hand–object
  pose features.
- After contact, the full state reaches the ceiling by +0.4 s. The robot is then 0.07–0.11 below it.
- For "not kept" all predictors stay at 0.55–0.80.

**4. MuJoCo vs Isaac on matched starts: same rates, different grasps fail.**
- Aggregate rates agree. The global shift explains at most 0.04 of the squared difference, except kept on narrow
  cylinders: 0.12 vs 0.32 (46×58) and 0.18 vs 0.31 (46×70).
- Per layout they barely agree:
  - noise-corrected correlation of the per-layout rates: −0.07 to 0.52 (topple −0.01 to 0.39);
  - predicting Isaac outcomes from the MuJoCo rate of the same layout: AUC 0.47–0.67, against an Isaac ceiling of
    0.71–0.96;
  - run-pair disagreement for topple: MuJoCo–Isaac 0.32–0.44 vs within-engine 0.08–0.21.
- The hand arrives 17–24 mm differently between engines (pinch point relative to the object at contact), against
  0.2–0.8 mm between replicates.
- A comparable arrival shift inside MuJoCo (δ = 40 mm, 18–19 mm) still allows topple AUC 0.64–0.74 from the exact
  start, against cross-engine 0.47–0.65. So the engine gap is at least as large as a 2 cm arrival change, probably
  larger.
- Caveat: the engine offset is systematic (mean about −8, −5, −3 mm), while the sweep shift is random in direction.

**5. Robot-side monitor transfer between engines, with label-free re-standardisation.**
- Method: re-standardise each feature with the mean and std of unlabeled target-engine robot data. No target outcome
  is used.
- Topple at +0.4 s, false alarms on kept grasps (target 10%), across four engine/seed splits:
  - plain transfer: 30% / 32% / 24% / 9%;
  - with re-standardisation: 10% / 10% / 8% / 10%.
- AUC rises 0.74 → 0.79 and 0.60 → 0.75 on the s1 → s2 split, but is flat on s2 → s1 (0.82 → 0.83, 0.73 → 0.74).
  Within-engine AUC: 0.78–0.89.
- For "not kept", false alarms go from 25–35% to 18–24% with no AUC gain.
- So it reliably fixes calibration, not ranking.

**Verdict.** Both ideas are feasible, and the literature checks (Dec 18 and 19) found no paper that measures them:
- (A) a per-start predictability ceiling for contact-rich grasping with a learned policy, and how it falls with
  start-state uncertainty;
- (B) per-instance disagreement between physics engines on matched starts despite equal aggregate rates, and its
  effect on failure-monitor transfer.

Closest works:
- chaos in RL returns (arXiv 2605.30160) and divergence of RL control in NeurIPS 2024 robustness work;
- grasp success under pose perturbation for analytic or open-loop grasps (IPC-GraspSim 2111.01391, 2403.10874);
- conformal and label-free monitors (FIPER 2510.09459, FAIL-Detect 2503.08558, Sentinel CoRL 2024);
- detector transfer across simulators for sim-to-real adaptation triggers (Neural Fidelity Calibration 2504.08604);
- PAC-Bayes bounds on predictor error (RSS 2022, 2202.05894).

These are new analyses, not a new controller. Reference unchanged: v17b 5400 + `look_raise_abs` + `--done_hold`.

**Files**
- `scripts/vla/q24/predictability_q33.py` (all parts).
- `mj_grasp_q31b.py` (opt-in `--obj_jitter_mm --jitter_seed`; default path unchanged).
- `output/vla/q33/{queue.sh,jit_queue.sh}`, report `output/vla/q33/report/{report.md,summary.json}`.
- Traces: `output/vla/q33/reps` (1.6 GB) and `output/vla/q33/jit` (4.5 GB; only labels and arrival are used, so it can
  be slimmed). Isaac JSONs: `output/isaac/q33_*`.

<a id="step33-review"></a>

#### Dec 19 · Independent Step 33 review · Which failures transfer, and is the warning early enough?

**Decision.** I would pursue the matched-start simulator comparison (idea B), using repeated starts (idea A) to measure the variation we must account for. Keep v17b 5400 + `look_raise_abs` + `--done_hold` unchanged. The overnight work advances the evaluation. It has not improved task completion or established an upper bound on what a robot can predict. No new simulation, policy optimization, export, deletion, commit or push in this review. The previous default-path v15 check predates the new Isaac changes. Re-run it before committing those changes, keep the old results and write the new check to a separate destination.

**Proposed question.** When two simulators agree on average, can we trust them to identify the same risky grasps and to choose the same intervention? Can signals available on the robot tell us *before* failure when a warning will transfer? This connects the research problem directly to the reason V19c looked promising in MuJoCo but failed its Isaac promotion test. A tightly controlled answer to the first question would be useful even if no intervention works.

##### 1. What I verified against the files

I used CPU-only checks on Denver. I independently decoded the 120 same-start traces (12 engine × checkpoint × geometry groups of 10 runs, counting each combination once) and 192 shifted traces (4 geometries × 6 distances × 8 runs). This includes earlier [31B.2](#step31b2-addendum) and [32A](#step32a) recordings. The overnight 258 new jobs comprise 66 repeat files plus 192 shifts. The repeated starts reuse **128 nominal layouts**. They are not 1,280 independent layouts per group. I reproduced the three outcome base rates and leave-one-run-out AUCs, cross-engine disagreement, excess disagreement and transfer AUCs, and all 72 unshifted-to-shifted AUCs in the [summary](output/vla/q33/report/summary.json). The monitor checks below use the 24 upright v17b Step 32A traces, including six geometries per engine and seed. All findings here are retrospective. I did not validate every logged physical quantity or retrain the MLPs.

**Most convincing evidence.** The event is tilt above 45° at any time before the first 3 cm rise, through the live horizon for no-rise cases. Step 31B.2 also used a 30° definition elsewhere. Never combine those rates. Within-engine disagreement compares two distinct runs on the same nominal layout. Cross-engine disagreement averages all MuJoCo–Isaac pairings of repeats for that layout. The excess subtracts the mean of the two within-engine disagreement rates. Brackets below are my descriptive paired 95% layout bootstrap intervals, 10,000 resamples, RNG seed 3319, keeping all 10 repeats together.

| Checkpoint and object in mm | Topple rate MJ / Isaac | Disagree within MJ / Isaac | Disagree across | Excess in pp [95%] |
|---|---:|---:|---:|---:|
| v17b cylinder 46 × 58 | 72.4 / 72.0% | 20.5 / 19.7% | 32.4% | **+12.3 [8.5, 16.6]** |
| v17b cylinder 46 × 70 | 64.2 / 62.4% | 21.2 / 14.9% | 39.6% | **+21.5 [16.1, 27.2]** |
| v17b cylinder 54 × 58 | 25.5 / 36.6% | 15.0 / 15.7% | 43.7% | +28.3 [22.3, 34.9] |
| v17b block 46 × 46 × 70 | 34.8 / 24.8% | 8.1 / 7.8% | 37.6% | +29.7 [22.9, 36.6] |
| V19c cylinder 46 × 58 | 66.9 / 74.3% | 21.1 / 17.7% | 35.6% | +16.2 [11.4, 21.3] |
| V19c cylinder 46 × 70 | 53.8 / 63.8% | 21.0 / 15.6% | 40.3% | +21.9 [16.0, 28.1] |

The first two rows are strong examples of close totals. The other rows show that **average rates can also differ**, particularly native kept on narrow cylinders. Avoid claiming general equivalence of the engines. For the 46 × 58 v17b cylinder, 71/128 MuJoCo layouts and 63/128 Isaac layouts have both toppling and non-toppling repeats. High repeat-based AUC and mixed outcomes are perfectly compatible.

**A check beyond tipping.** I applied the common [31B.3 stable finish](#step31b3-results) proxy across *all ten repeats* using the original plate centre, 4 cm radius, alive masks, a rise >3 cm with grasp distance <6 cm, withdrawal, low height, and 200 ms settling. The original plate centre is a limitation if the plate moves. For v17b on the 54 × 58 cylinder, stable finish was 56.3% vs 53.4%, yet cross-engine disagreement was 45.9%, with **+19.2 pp [14.4, 24.3]** excess. For the block it was 75.2% vs 77.8%, with **+12.4 [8.7, 16.5]** excess. The effect survives a common task criterion, reducing the concern that different native success functions alone explain it.

**More important for choosing a controller.** On the same nominal layouts I subtracted v17b's rate from V19c's for each engine, then compared those changes across engines. Negative is desirable for toppling. This holds the geometry fixed. The two checkpoints differ in training, so this is not a causal estimate of the reward term.

| Cylinder | Change in topple MJ | Change in topple Isaac | Difference between changes, MJ minus Isaac | Corresponding difference for stable finish |
|---|---:|---:|---:|---:|
| 46 × 58 | −5.5 pp | +2.3 pp | **−7.9 [−14.8, −0.8]** | +4.6 [−0.9, +10.2] |
| 46 × 70 | −10.5 pp | +1.4 pp | **−11.9 [−19.7, −4.2]** | +2.9 [−3.5, +9.5] |

The apparent anti-toppling benefit changed substantially with simulator. Neither stable-finish contrast establishes a change in the winner. Both are related checkpoints, with one layout seed and several exploratory comparisons. This is a reason for prospective replication. It does not show that Isaac is closer to hardware or that simulator choice alone caused the difference. Contact sensing definitions, initial dynamics, camera pipeline and actuation all need controls. The reported “arrival” uses the first of thumb, fingers **or palm**, and link origins. It is not a measurement of opposing fingertip pads. Similar median offsets under different perturbations do not isolate a cause.

##### 2. What the repeat and shift studies can establish

- The [Step 33 analysis](scripts/vla/q24/predictability_q33.py) ranks each trial by how often the other nine trials **on the same known layout** produced the event. This is useful repeatability evidence. AUC is ranking performance, not the percentage of outcomes predetermined. The score uses finite repeated outcomes unavailable on a new start. Ten observed identical outcomes do not prove determinism. A different predictor could use additional observations or generalize across similar layouts. I would retire “deterministic”, “ceiling” and “a better model cannot help” as scientific conclusions.
- Physically translating the object at a fixed radius with random direction changes the task, observed pixels, actions and contact trajectory. The controller can see and react to the displacement. Corrupting the camera estimate while leaving the physical object fixed is a different experiment. The shift sweep measures how a score learned at a nominal layout survives physical displacement. A 20 mm physical shift is not equivalent to a camera with about 1–2 cm estimation error. There is no demonstrated sensor bound of 0.75–0.80.
- The [report](output/vla/q33/report/report.md) describes four upright geometries for the time probes. The probe loader actually includes **six**, adding the 54 × 70 cylinder and 54 × 54 × 58 block. Only four enter the pooled repeat score. Also the repeat estimate uses seed 1 while the probe test uses seed 2 and a changing pre-rise subset. On the four shared geometries alone I refitted the same logistic probe on seed 1 and evaluated seed 2. At closure the AUCs change from 0.627/0.739 to **0.586/0.673** (MJ/Isaac), and at +0.4 s from 0.834/0.886 to **0.812/0.863**. Even this does not equalize the repeated and test populations.
- The offline simulator feature vector is a selected reference, not full physical state. It even includes the maximum tilt through the decision index. Once a topple has occurred this directly describes part of the outcome. It cannot establish an early-warning limit. No simulator-only input was found in the deployed actor in this review. The conditioning of the offline monitor comparison requires a separate correction below.

##### 3. Warning, detection and deployment

I reproduced the logistic monitor results using [the Step 32A features](scripts/vla/q24/feas_q32a_shape.py), split 1 → 2. The historical label asks whether a topple occurred at **any** time before rise, including before the decision. For each trace I located the first >45° crossing strictly before the first >3 cm rise, stopping at the last live sample. For an alarm at index k, a crossing at an index < k is already past. The conservative lead screen below requires first crossing at index ≥ k + 5 (five logged intervals at 50 Hz). This is an offline timing convention, not a measured robot reaction time. The actor observation and post-step simulator pose at one index have different timestamps. The threshold is deliberately illustrative.

| At closure + 0.4 s, seed 2, original pre-rise subset | MuJoCo | Isaac |
|---|---:|---:|
| Eligible decisions | 579 | 525 |
| Positive topples | 280 | 293 |
| First crossing already before decision | 159 (56.8%) | 170 (58.0%) |
| First crossing ≥5 ticks later | 66 | 87 |
| Reported logistic AUC | 0.834 | 0.886 |
| Same scores on future ≥5-tick positives vs never-toppled negatives | 0.763 | 0.832 |

These final AUCs are retrospective conditional diagnostics. Removing late cases by outcome is not a deployable alarm rule. There is still a signal worth testing. AUC alone does not tell us how many failures we could prevent. Early timing relative to lift can still be late relative to toppling.

**Sensor-boundary finding.** `sel()` requires `pre@tau`, which uses the simulator's true rise time. This is legitimate for an offline subset description. It also selects the target rows for recalculating the feature mean and standard deviation. Thus the original “label-free” test had access to a simulator-defined eligibility condition. It avoided target outcome labels in normalization but did not demonstrate a fully robot-only pipeline. The actor remained frozen. The term “false alarm” here means an alarm on a kept trial. Some kept trials genuinely toppled, so call this the **alarm rate on successful trials**, not the conventional false-positive rate for topple.

**Sensitivity check without the true-rise condition.** I refitted each source logistic model, set its threshold at the 90th percentile among source kept examples, and recomputed target normalization and test scores after removing `pre@tau` in all three sets. Retained the original extractor's valid logged closure, trace-length and available-feature requirements. The target statistics use the source training seed in the other simulator. No target outcome is used to calculate them. This is still a retrospective check with matched calibration layouts, no unmatched-domain guarantee. Scores below refer to +0.4 s on six upright v17b geometries.

| Train → test | Target rows | Alarm on kept, raw → rescaled | Topple AUC, raw → rescaled | Alarms ≥5 ticks before a topple on a lost trial, raw → rescaled / eligible lost |
|---|---:|---:|---:|---:|
| MJ 1 → Isaac 2 | 758 | 24.3 → 11.1% | 0.802 → 0.827 | 36 → 19 / 70 |
| Isaac 1 → MJ 2 | 758 | 29.1 → 13.4% | 0.677 → 0.802 | 29 → 17 / 61 |
| MJ 2 → Isaac 1 | 757 | 14.7 → 7.8% | 0.865 → 0.860 | 23 → 16 / 46 |
| Isaac 2 → MJ 1 | 759 | 21.6 → 11.6% | 0.727 → 0.754 | 32 → 21 / 70 |

Across those four test sets the number of alarms on successful trials falls from **358 to 175 of 1,612**, but timely alarms on lost trials with a future topple also fall from **120 to 73 of 247**. These are counts of warnings, never counts of prevented losses. Re-standardization is promising for controlling workload. It does not guarantee 10%, probability calibration, or more useful warnings at a fixed cost. Compare against merely adjusting the score threshold or matching a target alarm quantile before attributing any gain to feature normalization. The original model training and threshold calibration also share source rows. Separate them in confirmation.

##### 4. Novelty, next experiment and stop rule

A close precedent appeared on December 16. [TwinTrial](https://arxiv.org/abs/2612.26425) compares paired real trials and world-model evaluations against real repeat agreement, showing that strong aggregate rankings can hide weak trial agreement. [SCAPE](https://arxiv.org/abs/2608.19425) estimates scenario-specific policy performance with paired simulation and real data. [FIPER](https://arxiv.org/abs/2510.09459) studies runtime failure prediction, and [Neural Fidelity Calibration](https://arxiv.org/abs/2504.08604) studies online calibration of simulator fidelity. These papers weaken a broad priority claim. They do not settle whether a repeated-start analysis across **two physics engines** can identify which intervention effects and actionable warning rates transfer for a frozen humanoid. This is a promising question for CoRL, still far from an established contribution. A possible working title is *Do Simulators Agree on Which Grasps Fail and Which Interventions Help?*

**Recommended order, proposed only.**

1. Reproduce v15 with all new options off using section 2g before committing the modified runner. Preserve the 31B.3 run as a separate comparator. Keep the 4.5 GB shift traces until a compact archive can regenerate the results, including the first-crossing times and perturbation checks. Do not delete the only copy.
2. Freeze a common scorer and protocol before fresh runs. Primary test on new matched layouts with v17b and V19c, two narrow heights and a block control. Use independent layout seeds and balanced execution order. Save actual initial post-settle differences, camera exposure and delivery times, commanded and measured hand positions, common link frames, plate pose and first movement, and effective control delays. A shared file initializer alone cannot guarantee identical physical starts. Keep both full task success and a common stable-finish comparison. Report pooled estimates and each object, checkpoint and seed separately. Use the same robot-side features in both engines.
3. **Primary scientific endpoint** should be excess cross-engine disagreement on the common stable finish, with paired bootstrap over layout families and a seed-level sensitivity. A proposed meaningful threshold is ≥5 pp with a positive lower 95% bound on fresh layouts. Also report differences in policy effects with intervals. Label differences in the proxy outcome alone as mechanism evidence. If an engine consistently favors the same interventions, report that honestly even when trial agreement is poor. Add an independent policy or controller family before generalizing beyond these closely related checkpoints.
4. **For a practical contribution**, separate physical shifts from observation errors with a small crossed test. Hold the scene fixed for a delivered-camera-only perturbation, and hold the observation model fixed for physical shifts. For online decisions use only RGB-D, encoder/IMU history, commands, calibration and timestamps. Separate training, source threshold fitting, unlabeled target statistics and final test layouts. Compare raw scores, a score-quantile baseline and feature re-standardization at matched alarm budgets. Count all requests, including missing triggers and no valid estimates. Measure the first alert relative to the first topple, with realistic end-to-end delay. Preselect a lead requirement from measured intervention time. Never use simulator rise, tilt, contacts, true positions, layout identity or episode outcomes to decide which frames to process or when to act.
5. If normalization cannot improve timely warnings at a matched cost, stop the method claim. If no tested corrective action improves task completion, keep the monitor diagnostic. Do not restart PPO, GR00T or selective regrasp training on the strength of these AUCs. Any promotion still requires an end-to-end comparison with the frozen reference on both instructions, strict success, falls and time.

**Reproduction detail.** These were in-memory CPU audits. No generated reports or earlier scripts were overwritten. For each object, engine and checkpoint use `rep_files()` in [predictability_q33.py](scripts/vla/q24/predictability_q33.py), mask the MuJoCo reset sample, and compute a per-layout rate p over R = 10. Distinct-repeat disagreement is 2p(1−p)R/(R−1). Cross-engine disagreement is p + q − 2pq. Average the paired differences over layouts. The finite-sample excess equals the mean squared observed rate difference less both estimated rate variances. It estimates the underlying mean squared difference under independent repeats. For stable finish use `check_starts()` and `finish()` from [analyze_q31b3.py](scripts/vla/q24/analyze_q31b3.py) on the first 599 samples with radius 0.04. For the timing table call `one_file()` on each upright v17b trace, keep `P@0.4`, define k = t_close + 20, and find the first >45° index in the live pre-rise prefix. Score the `SP` features with `fitw()` and `score()`. For the last table remove only the `pre@0.4` condition from the three selections in part 4. The timely lost count is flagged AND not kept AND a finite crossing at least five indices later. Same layouts across objects and reciprocal transfers introduce dependence. The pooled warning counts are descriptive.

<a id="step31b3"></a>

#### Step 31B.3 · Where does the narrow-cylinder performance gap arise? · Dec 18, 2026

**Protocol before running the new analysis.** The user authorized proceeding while preserving what works. This is a retrospective diagnostic using known 31B.2 results. It does not reopen the early-warning action test or qualify a new policy for deployment. No change to v17b, V19c, the selector, the hold, the simulator runners or any saved run. No external publication. All simulator fields, including object size, contact, and true positions, are for offline evaluation only. No robot decision receives them.

**What finished.** [31B.2 protocol](#step31b2) and [full report](output/vla/q31b2/report/report.md). Both main lanes finished by 15:16 Berlin. There are 42 main traces, each with 128 environments. Another 16 MuJoCo traces test arm speed, with the 0.75 baseline reused from the main runs. The speed sweep was exploratory. Slowing from 0.75 to 0.5 on 46 × 70 mm v17b reduced early tips from 210 to 189 of 256 but also reduced lifts from 176 to 143 and native kept from 45 to 38. Leave speed unchanged. The crossed cylinders implicated diameter more strongly than height. The raw kept definitions differ across engines. Both of these facts motivate the analysis below.

**Camera correction.** The v2 note above incorrectly equates estimate age with time since capture. The tracker resets age when a frame is accepted after delivery. Looking up capture pixels at now minus age can therefore read a future delivery. Drop mask area from the offline predictor altogether. Reproduce v2 with the ten remaining signals, the same grouped folds, timing and candidate definition. Preserve the existing v2 files and write v3 separately. The +3 pp screen still needs at least 31 repairable pairs per 1,024 assuming no regressions. The score thresholds are descriptive, calibrated on pooled out-of-fold lift scores. No online predictor is being trained for deployment.

**Question and primary comparison.** Freeze v17b at speed 0.75. Contrast 54 mm with 46 mm diameter at each of 58 and 70 mm height in each engine, weight both heights equally and average the two repeats. Pair by initial layout after checking that the starts actually match. Resample whole layout IDs, keeping heights, widths, engines and repeats together, for descriptive 95% intervals. V19c and the blocks are separate checks. One seed, single objects and clean cameras limit generalization. These runs lack the paired language scenes and done hold. Do not mix these scores with both-kept.

**Common offline measures.** Keep every assigned trial in the denominator. Cut each trajectory at termination and remove the MuJoCo reset pose. Use a common endpoint and an explicit shared proxy because the traces contain only the initial plate pose. Count a rise >3 cm above the initial centre with grasp site within 6 cm, entry within 4 cm horizontally of the initial plate centre after such a lift, and stable finish near that centre with hand withdrawn >8 cm, object near table height and little motion in the last 0.2 s. Early terminations cannot pass. Vary radius to 3 and 5 cm. Distinguish no lift, lift without entry, entry followed by loss, and stable finish. This cannot certify contact with the actual moving plate. Report native kept alongside it.

**Mechanism checks.** Compare finger spacing and hand joint error at first detected contact and shortly after lift. Measure rotation and loss of hand proximity before arrival, including failed attempts. Do not infer slip or actual pad contact from link centres alone. Compare wrist, root-relative wrist, encoders, previous action and camera estimates before first contact against within-engine repeats. Exclude missing history instead of substituting step zero. Check timestamps and initial state alignment. No new actor inputs.

**Decision.** For a useful common diameter effect, require ≥10 pp advantage in stable finish for the wider cylinder in both engines, with the same direction at both heights and at 3 and 5 cm. Decompose the absolute gap using unconditional failure counts. If losses after lift explain over half the gap in both engines, prioritize carry and release over a new closure predictor. If acquisition dominates in both, prioritize approach and geometry. If the engines disagree or scoring drives the result, stop controller changes and isolate the discrepancy first. A diagnostic result alone does not authorize promotion. Preserve the [balanced view test](#review-28b-yaw) as the separate research direction.

##### Step 31B.3 · Additional startup control before launching Isaac

I found a concrete difference in the two runners during code review. MuJoCo seeds the arm command and its previous value from encoders. Isaac seeds the command from encoders but interpolates the first 10 physics steps from the default pose. This can cause an artificial initial motion whenever the actual arm is elsewhere. Test this before attributing the early wrist gap to the physics engines. The only intervention is opt-in `--start_arm_from_encoder` in the standalone Isaac runner. It uses the same measured arm vector already available to the controller, including waist, and leaves the rest of the command unchanged. The selector, training code and reference deployment are untouched.

**Short test.** v17b, 128 matched starts from the original 46 × 70 mm file, 1 s only, clean 31B.2 settings. Two Isaac runs per arm, reversal of order across GPUs. The primary metric is the median across layouts of the repeat-averaged Euclidean distance between recorded wrist positions in Isaac and MuJoCo after the first policy tick. Require at least 50% reduction and the same direction on both GPUs to call this an important startup confound. Check an early pre-contact tick, held-out later instants within the same rollouts and camera availability. Short runs have no interpretable success score. There is no promotion or automatic training. Reproduce v15 in Isaac on seeds 0 and 1 with the new flag off. Separate all outputs from the previous runs.

<a id="step31b3-results"></a>

#### Step 31B.3 results · Dec 18, 2026 · Independent review and decision

**Decision.** Keep v17b 5400 + `look_raise_abs` + `--done_hold` unchanged. The diameter effect reproduced on a common measure. The two simulators split the losses differently, so the registered rule stops any immediate controller change. The startup experiment also missed its threshold. Leave the encoder-start switch **off**. No PPO, GR00T, V19c promotion or policy export. [Protocol](#step31b3) · [Results and detailed tables](output/vla/q31b3/report.md) · [Per-trial data](output/vla/q31b3/trials.csv) · [Paired intervals and initial differences](output/vla/q31b3/summary.json).

##### 1. Camera timing and the earlier warning hypothesis

The [v3 check](output/vla/q31b1_v3/report.md) uses the original 64 repeat-0 traces. In `src/g1pp/perception.py`, `EstimateTracker.update` sets age to zero upon acceptance. The v2 lookup therefore could select a capture newer than the one the robot had received. I removed the mask-area feature entirely in `scripts/vla/q24/feas_q31b.py`, excluded post-termination observations and corrected the reopening window for episodes already disturbed at the first closing command. Missing trace files now fail explicitly. The v2 output directory remains untouched. The archived v2 note has a correction. The diagnosis never fed back into a deployed controller.

- 436 eligible requests, 316 lifted and 120 failed to lift. There were 134 vs 104 early tips respectively. A decrease in the grip command before disturbance occurred in 224/436. This is a different criterion from fully returning below −0.9.
- Grouped AUC from delivered observations only was 0.637 [0.536, 0.732] at 20 cm and 0.671 [0.568, 0.764] at the 10 cm closing event. The latter requires a valid delivered estimate and increasing grip command. Labels and handover checks are offline only.
- With a nominal 10% false-alarm target the closing-event predictor flagged 7/43 in time at 100 ms and 2/43 at 200 ms. Even the most permissive tested condition reached just 13/43. The earlier floor for +3 pp was 31/1,024 assuming no regressions. A flag is only a potential intervention. This rejects the tested approach on these samples, without a general claim that all predictors are impossible.

##### 2. A shared comparison across physics engines

The original v17b MuJoCo evaluator required opposing contacts for a carried object, calculated support height using orientation and checked release with no contact and grasp distance >5 cm. Isaac used proximity, nominal half height and >8 cm withdrawal. For this comparison both use a rise >30 mm above the initial centre with grasp-site distance <60 mm, followed by horizontal entry into a circle around the initial plate centre. The stable-finish proxy requires survival, final centre inside 40 mm, centre 10–65 mm above the table, grasp site >80 mm away and centre staying within 5 mm of its endpoint over the last 200 ms. The shared horizon is 599 ticks at 50 Hz to avoid the final MuJoCo auto-reset sample. Each earlier reset pose is censored too. The original plate centre is the only one available in both traces. Plate motion, rotation and actual contact on the plate remain unresolved. Entry alone includes flying over the goal.

All 5,376 trial rows were scored, including 3,072 primary v17b trials and 2,304 diagnostic V19c trials. Each v17b cylinder row below pools two heights × two repeats × 128 starts. Initial XY, joints, root, table, plate and orientations match across geometry files to 1e−5. Results use 128 layout IDs for resampling, never 512 independent layouts. The four outcome columns after N are mutually exclusive. Native kept is a separate check.

| v17b | Diameter | N | No common lift | Lift but no goal entry | Entered but no stable finish | Stable finish | Native kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuJoCo | 46 mm | 512 | 144 | 32 | 261 | 75 (14.6%) | 77 |
| MuJoCo | 54 mm | 512 | 61 | 17 | 141 | 293 (57.2%) | 284 |
| Isaac | 46 mm | 512 | 160 | 35 | 185 | 132 (25.8%) | 161 |
| Isaac | 54 mm | 512 | 81 | 16 | 140 | 275 (53.7%) | 310 |

**Wider minus narrower, percentage points.** Descriptive 95% paired bootstrap intervals over layouts (20,000 draws, RNG seed 31203). Known data, one layout seed, same fixed expert. These results do not estimate the expected gain of a policy change or hardware performance.

| Difference | MuJoCo | Isaac |
|---|---:|---:|
| Stable finish | +42.58 [36.72, 48.44] | +27.93 [20.70, 35.16] |
| Lift | +16.21 [11.72, 20.70] | +15.43 [10.16, 20.70] |
| Remaining gap after lift | +26.37 [20.12, 32.62] | +12.50 [6.05, 18.75] |
| Later gap minus acquisition gap | +10.16 [0.98, 19.34] | −2.93 [−12.11, 6.25] |
| Native kept | +40.43 [34.38, 46.29] | +29.10 [22.07, 36.13] |

Both heights individually favor wider cylinders at each radius. At 3 and 5 cm, the pooled gaps are +35.94 and +43.55 in MuJoCo, +24.61 and +27.73 in Isaac. V19c shows the same direction at 4 cm (+40.82 and +28.91). After-lift losses account for 135/218 of the v17b difference in MuJoCo and 64/143 in Isaac. This is an accounting identity across all assigned trials. Neither the 62% nor the 45% establishes what would happen after fixing a particular failure. The engines straddle the 50% decision boundary. Isaac allows either stage to dominate within uncertainty.

##### 3. What seems most informative about the hand

On first detected contact, the spacing between thumb and finger link origins was about 110–112 mm at both diameters. At the common lift the median gap was 92.7 vs 89.8 mm in MuJoCo and 95.5 vs 93.5 in Isaac (46 vs 54). The lateral offset between object centre and link midpoint was 12.2 vs 9.5 mm and 15.1 vs 10.0 mm. Joint tracking error at lift was 0.339 vs 0.268 rad and 0.409 vs 0.337 rad (seven-joint Euclidean norm). The links are not the finger pads. These measurements do not identify a slipping contact or prove a limitation of the synergy.

**The strongest shared observation is orientation at lift.** Median tilt at first lift was 49.6° vs 19.5° in MuJoCo and 49.5° vs 20.3° in Isaac. After 100 ms the narrow medians were approximately 56° in both engines. In exploratory subgroups, the 46 mm cylinder finished stably in only 5/155 MuJoCo and 26/148 Isaac lifts when its axis was within 30° of horizontal at lift, compared with 70/213 and 106/204 on other lifts. Both sets condition on a successful lift. Geometry, approach and difficulty may drive both orientation and failure. Never use true tilt as a runtime intervention trigger.

**Entry is not release.** Among 261 narrow-cylinder entry losses in MuJoCo, 94 never had a sample low at goal with the hand withdrawn, and 167 did. In Isaac these counts were 66 and 119. Only 37 and 35 respectively in the latter groups survived and ended outside the 4 cm circle. Do not describe every loss as rolling away or claim the objects tipped on the plate. See the report for the separate withdrawal and terminal criteria.

##### 4. Startup hypothesis and limits on attribution

I added the opt-in flag `--start_arm_from_encoder` to `scripts/isaac/run_policy.py`. Only the initial arm interpolation origin changes, using the existing encoder command in actuator coordinates. No new sensor, model, observation column or simulator input. The original 31B.2 recordings show a median cross-engine wrist gap of 25.13 mm 500 ms before the earlier contact among the **71/128** starts with sufficient history. The old 13.3 mm calculation substituted step zero when that much history was unavailable.

The two GPUs ran opposite orders from 18:44 to 18:46 Berlin. The primary first-tick median across all 128 starts went from 10.712 to 10.331 mm (3.6% smaller). Both GPUs agreed on the direction, but the required 50% reduction was missed. For live pre-contact samples the 200 ms gap on GPU 0 was 31.50 vs 32.14 mm. There is no basis to switch the reference or claim task improvement. A substantial wrist difference is visible before a valid RGB-D detection, even though first-tick encoder observations agree and the first actions nearly coincide. Verify link conventions, initial dynamics and actuation before assigning the entire difference to rendering or contacts. The startup test cannot isolate those causes. The four one-second Isaac result JSONs are diagnostics only.

##### 5. Reproduction and follow-up

**Default-path check.** All six Isaac jobs completed, both lanes exited 0 by 18:49:30 Berlin. With the new flag off, v15 clean L4 with self-collision and v11b colours reached success in 54/64 and 55/64, or **109/128 = 85.2%**. This matches the earlier 31B.2 rerun on each seed. The new at-end count was 106/128 vs 108/128 previously and falls were 1/128 vs 2/128. These are aggregate checks on noisy episodes. The opt-in branch was not applied to v15. All startup outcomes and the full frozen reference are separate from the 5,376-trial breakdown.

- New files are `scripts/vla/q24/analyze_q31b3.py`, `scripts/vla/q24/test_q31b3.py`, `scripts/vla/q24/run_q31b3_start.sh`, `output/vla/q31b1_v3/`, `output/vla/q31b3/` and `output/isaac/q31b3_*.json`. Updated only the offline feasibility script, the opt-in Isaac runner branch and this note. Kept the prior local Step 31B.2 files and all checkpoints in place. The existing working tree already contained uncommitted changes. No commit, push or external upload.
- On Denver from the project root, use `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B scripts/vla/q24/feas_q31b.py --out <new-directory>` to repeat the offline timing check. For the retention analysis use `.venv/bin/python -B scripts/vla/q24/analyze_q31b3.py --startup`. This regenerates the analysis in `output/vla/q31b3/`. Omitting `--startup` skips the new Isaac comparison. To verify the current source, 42 full traces, 24 initializations and four probe traces before regeneration use `sha256sum -c output/vla/q31b3/inputs.sha256`. Raw NPZ files stay on Denver under the existing Git ignore rule. The aggregate JSON, report and per-trial CSV can be read without them.
- To reproduce the GPU work on a fresh output tree with both GPUs available, run `bash scripts/vla/q24/run_q31b3_start.sh 0` and `bash scripts/vla/q24/run_q31b3_start.sh 1` from the root. The script refuses existing named logs or results. The original sessions were `pp_start31_0` and `pp_start31_1`. See `output/vla/q31b3/start/lane{0,1}.log`. The two last jobs are full 12 s v15 checks with the flag off, separate from the short probes.
- Validation on Denver passed 16 tests via `.venv/bin/python -B -m unittest scripts.vla.q24.test_q31b3 tests/test_camera_timing.py tests/test_safety.py` and four more via `.venv/bin/python -B scripts/vla/q24/test_done_trigger.py`. Synthetic checks cover chronology, terminal resets, paired resampling, radius, withdrawal and stability. Verified all 5,376 trial keys are unique and outcome partitions exhaustive, the 512 v3 rows exclude raw mask area, and the frozen export manifests still match. Checked the 71-entry analysis manifest after regeneration.

**Recommendation for the next review.** Keep the main research question about deciding when another observation or action improves task completion. For grasping, the strongest repeatable clue is object orientation at lift, while the largest loss stage differs by engine. Before a new policy run, separate measurement and physics. Log current plate poses, link-frame conventions, hand command history and synchronized object motion throughout release using opt-in evaluation instrumentation. Compare the same physical scoring rule in both engines, with a direct rerun on fresh layouts. Only consider a corrective action if delivered RGB-D or finger tracking can distinguish deteriorating holds early enough while preserving successful carries. True orientation may label evaluation outcomes only. Do not prescribe a lower pinch, alter speed or use a simulator-based trigger from these correlations. If the goal is a publishable general result, I would prioritize [28B's matched stationary and fixed-turn controls](#review-28b-yaw) over a new training sweep. No further experiment is queued.

<a id="view-value-review"></a>

#### Dec 18 · Research review after 31B.3 · Which instruction is worth a second look?

**Decision.** Continue with a small simulation feasibility test of the existing research direction. Keep **v17b 5400 + learned selector + look_raise_abs + done_hold** unchanged. No promotion, simulator run, GPU training, checkpoint deletion or new runtime signal in this review. [Full review, prior work, evidence and proposed design](docs/ACTIVE_PERCEPTION_REVIEW.md) · [analysis](scripts/vla/q24/view_value_review.py) · [counts and intervals](output/vla/view_value_review/audit.json) · [264 input hashes](output/vla/view_value_review/inputs.sha256).

**One question to carry forward.** When moving to see also changes the robot's pose and can disturb the scene, can the instruction and delivered sensors tell the robot when to act, wait for a stationary recheck, or move for a better view? A clear block beside a hidden cylinder illustrates the point. In the very same scene a turn can be useful for the cylinder request and costly for the block request. Test the decision through the end of the task. The first experiment asks whether assigning the same available motion to the right instruction actually matters.

**Why narrow it.** [Value of Assistance](https://icaps24.icaps-conference.org/program/workshops/planrob/ICAPS_WS_PlanRob-24_2.pdf) already evaluates observations by downstream grasp success. [Eye, Robot](https://proceedings.mlr.press/v305/kerr25a.html) learns gaze for action. [ActiveAlign](https://arxiv.org/abs/2610.23378) already studies how moving for a view changes the downstream starting state, including matched-state camera controls. [I-Perceive](https://arxiv.org/abs/2603.00600) conditions viewpoints on language. [RoboInF](https://arxiv.org/abs/2611.30555) and [LIBERO-CF](https://arxiv.org/abs/2602.17659) vary instructions at fixed starts. None of those ingredients alone justifies a new-method claim. The potential contribution is testing the value of connecting language specifically to a physical sensing decision while controlling motion budget, measuring disturbance, and preserving the correct manipulation instruction in every arm. This is a targeted literature review, including recent preprints. Priority remains open.

##### What I checked offline

This was a retrospective analysis of known results. It has no prospective pass or promotion status. A uses four arms on 10800–10807, A2 seven on 10900–10907, 3 repeats, 32 paired layouts per seed, 16,896 episode records. There are 256 layouts per archive. Every instruction gets its own reset. The code checks matching instructions, objects, plate, target and position across arms and repeats, matched pair geometry and opposite targets. It reproduces the logged look triggers and checks published pair totals. The groups below use the first delivered scores of an independent reference arm (`look_raise` in A, `none` in A2), chosen before looking at either arm's final success for that request. The score is p(cylinder) for a cylinder request and 1 − p(cylinder) for block, maximized over candidates. Confidence threshold 0.5. Whole layouts, including all requests and repeats, are resampled together 10,000 times for descriptive 95% intervals.

The comparison is an actual turn (`always`) versus a stationary recheck (`hold`), time matched in distribution, with the same absolute rule on the second view. **Neither arm clears the arm or has the later done hold.** Strict means kept at end without the logged other-object movement. The incomplete pre-handoff displacement field is unused. These are exploratory request-level strict differences in percentage points.

| First view | A | A2 |
|---|---:|---:|
| One candidate contradicts the noun | +51.8 [42.0, 61.8] | +43.4 [32.8, 53.6] |
| Two candidates, neither reaches 0.5 | +25.0 [8.3, 41.4] | +21.6 [7.2, 36.5] |
| One candidate agrees | −13.6 [−23.7, −3.5] | −13.9 [−23.8, −4.3] |
| Two candidates, best agrees | +1.4 [−3.5, 6.5] | 0.0 [−5.5, 5.2] |

A2 lone match, 287 requests, turning vs waiting. Kept 198 vs 209, strict 161 vs 201, other moved 84 vs 33. Under rank on both views the strict difference is still −12.2 pp. Lone contradiction, 279 requests, abstentions 25 vs 231 under the original recheck. More views often make it possible to act at all. The change in movement could occur at any stage. It cannot all be attributed to the waist turn. In A, clearing before unconditional turning reduced movement on lone matches from 71 to 30 while kept also declined from 186 to 157. The deployed conditional rule generally avoids this unnecessary motion already.

##### New test using existing outcomes

For each paired reset, keep the same total number of turns called for by `abs`. When exactly one instruction would turn, combine its measured turn outcome with its partner's measured stationary outcome. Reverse the assignment, then average the two products for the exact expected score of a fair random assignment. The manipulator always follows the requested instruction. This calculation never gives a real controller the partner's outcome.

| Both strict | A | A2 | A2 rank recheck |
|---|---:|---:|---:|
| Exactly one turn requested, pair-repeats | 369 | 394 | 394 |
| Assign by requested noun | 177 | 187 | 195 |
| Reverse the assignment | 47 | 57 | 69 |
| Random, expected | 112 | 122 | 132 |
| Always turn for cylinder / block | 120 / 104 | 120 / 124 | 129 / 135 |
| Difference vs random on this subset | +17.6 pp | +16.5 pp | +16.0 pp |
| Difference on all 768 pair-repeats, zero or two turns unchanged | +7.4 [4.4, 10.4] | +8.5 [5.6, 11.4] | +9.8 [7.1, 12.5] |

The 394 A2 pair-repeats come from **133 distinct layouts**. With two detected candidates on both resets, A2 still shows +9.1 pp [2.3, 16.0] in 121 eligible pair-repeats. With a single detection on each reset the difference is +19.6 in 260. The remaining 13 have different detection counts. The paired control tests assignment at equal turn count. It cannot guarantee equal physical effort, identical first images, or matched handover posture. Products of outcomes from separate runs do not establish closed-loop performance. These findings do not add 8.5 points to the current reference.

**Is there evidence for replacing the rule?** Weak. A CPU ridge diagnostic fitted on A alone and scored on A2 changed 30/1,536 decisions using only candidate count, scores and noun. Both strict was 359 vs 355/768 for the reconstructed absolute rule, +0.52 pp [−0.13, +1.30]. Adding the chosen RGB centre and quadratic terms changed 99 decisions and gave 353, −0.26 [−1.95, +1.43]. The actual A2 `look_raise_abs` achieved 397 on its own pathway. As an unavailable diagnostic, using two other repeats of exactly the same layouts to allocate the same number of turns gives +4.72 and +6.44 pp in A and A2. A misleading same-trial hindsight choice gives +17.45 in A2. Persistent variation exists, but repeated-layout IDs and outcomes are forbidden online. Those numbers provide no guarantee that a sensor-only policy can recover it. The audit fitted no deployable policy.

##### Next decision, proposed only

1. **28B.0 feasibility.** Register before launch. Use 64 fresh layouts across clear, clipped, arm-obscured and close-distractor families, two reset instructions and two GPU/order-balanced repeats. Independently balance size, noun, side and seed. Include separate absent-target trials. Log delivered RGB-D hashes and timestamps, encoder and command histories, classifier scores, first-drive markers and disturbance through handover. Check that the instruction does not change pre-decision motion. Keep every failure. The [yaw audit](#review-28b-yaw) rules out claiming left/right balance from yaw alone. Keep fixed recentering unless the same initial yaw supports different useful directions.
2. **28B.1 mechanism.** Use the correct noun everywhere except in a randomized control for the turn decision alone. A preassigned fair coin either exchanges the two noun labels for the decision or leaves them intact. It never uses the true object, partner state or a simulator mask. Compare actual turns and stationary rechecks under the same evidence and timing rules, plus fixed recentering and a calibrated scene-only rule. Retain the current arm clearance on turns and the final hold. Check realized turn rate, motion and latency. Pilot continuation proposal requires ≥16/64 layouts with different noun decisions on a common first view, ≥5 pp estimated both-strict gain over the randomized control, no directional both-kept loss and plausible effects in two families. Resolve any turn-rate mismatch above 2 pp before claiming an equal-budget result. This is a feasibility decision only.
3. **Deployment comparison.** Keep both kept as the project endpoint. Include the unchanged full reference with immediate action available. A new policy would need a useful gain over that reference with strict success, falls, wrong lifts and time protected. Power from pilot variability before confirming on untouched layouts. The historical paired variance suggests roughly 1,000–2,050 layouts for a 3 pp effect in two example comparisons. Repeats alone do not provide that many distinct scenes.
4. **Only if warranted**, hold motion and timing constant and switch identity refresh on/off among usable first tracks. Use measured RGB-D and noisy encoder reprojection in both branches. Report lost tracks and no-first-track cases separately. Test the physical value of another view with a cheap command/FK swept-arm distance to observed clutter before training any larger selector. Retire that extension if existing clearance leaves too few potentially avoidable failures. A later second domain could test the same trade-off on identifying and reading similar simulated gauges. This is speculative and carries no company or hardware claim.

**Integrity and reproduction.** On Denver run `sha256sum --quiet -c output/vla/view_value_review/inputs.sha256` and `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B scripts/vla/q24/view_value_review.py` from the root. All 264 hashes checked. Two generations of audit.json had identical SHA-256, `eb58253671a2def9a4c8b25607c0c39e536eb5f5df7ecd4d2a397584fc95d85c`. A separate direct counting implementation reproduced the eligible, assigned, reversed, both-turn and both-stationary strict counts for all three comparisons. No use of simulator state in a runtime decision. This supersedes the older direction-balancing proposal as a research recommendation only. No experiment queued.

<a id="step28b-geometry"></a>

#### Step 28B preparation · "Where to look" on this robot: geometry first (Claude, Dec 16 ~16:45; nothing launched)

**Verification of the reviewer's 28A2 correction.** It is correct: all 186 lone/lone hold_rank rejections have agreement < 0.5 in both views (first-view median 0.00158, max 0.351; second-view median 0.00052, max 0.406; none ≥ 0.5 in the first view). My threshold-flip explanation was wrong. I had not checked the scores: under `hold` the first view is never tested against the threshold. The V19 MuJoCo screen belongs to the reviewer's `pp_v19_eval` queue; I start nothing there.

**Camera footprint vs reach** (nominal calibration, `g1pp.perception` FK + pinhole 456×256, fovy 42°; object centre 2.5 cm above the pelvis; pelvis yaw 0):

| waist yaw | visible y at x = 0.31 | at x = 0.40 |
|---|---|---|
| 0.00 (start) | −0.327 … +0.362 | −0.368 … +0.403 |
| −0.35 (current look) | −0.543 … +0.179 | −0.633 … +0.232 |
| +0.35 | −0.179 … +0.588 | −0.200 … +0.678 |
| −0.70 | … +0.011 | … +0.096 |
| +0.70 | −0.011 … | −0.063 … |

The nearest visible x at y = 0 is 0.23 (0.21 with waist pitch +0.2).

- **Reach:** v17b's workspace (training `cube_y` −0.38 … +0.10, `cube_x` 0.25 … 0.45) is only reachable by the right arm.
- **From the start pose, a reachable object can only be hidden at the right edge** (y < −0.33). The left image edge (+0.36) is 0.26 m beyond the reach limit, and the bottom edge (x 0.23) lies just outside the reach (x ≥ 0.25).
- **A balanced left/right "where to look" test therefore needs a varied start waist yaw.**
  - Starting turned left (+0.35) hides reachable objects at y < −0.18 on the right.
  - Starting turned right (about −0.6 to −0.7) hides reachable objects at y > 0.0–0.1 on the left.
  - Occlusion by another object cannot be undone by a waist turn: the camera sits only ~6 cm off the yaw axis, so there is almost no parallax.
- **Code:** opt-in `scene_look.py --start_yaw Y` sets the start waist yaw (±0.02 noise from its own generator; every other scene draw unchanged).

**Correction (Dec 16 ~19:00, after the [reviewer's geometry review](#review-28b-yaw)).** My table reported only the y-range in view, and I wrongly attributed the cut-off at negative start yaw to the left image edge. Recomputed per image border on the same 3,977-point reachable grid, I get the reviewer's counts exactly:

| start yaw | outside left | outside right | outside vertically only |
|---|---|---|---|
| +0.35 | 0 | 1,524 | 243 |
| 0 | 0 | 307 | 0 |
| −0.65 | 0 | 0 | 371 |

- Starting at −0.65 hides reachable objects below the image, not to the left. Start-yaw balancing does not create a left/right benchmark.
- The current controller's absolute look target (−0.35) would turn opposite ways from the two start yaws without any visual reasoning.
- The proposal below is therefore withdrawn as written. A direction claim must beat an encoder-only and a fixed re-centring controller (review); otherwise the claim stays "when to look again and when to abstain".

**Proposed 28B** (for review; the 15% allocation; nothing launched).
1. **Feasibility dev check first** (2–3 runs once the GPUs are free): v17b with `--look none` on fully visible layouts, started at waist yaw +0.35 and −0.65, against 0.
   - Can the expert still act from a turned start? It already hands over at −0.35 after a look.
   - If it cannot, the balanced design needs a "return to yaw 0 before handover" step. Step 28A showed returning loses the track, so that would come first.
2. **Scene families,** balanced per layout from their own RNG:
   - start yaw ∈ {+0.35, 0, −0.65} × target side (hidden right / hidden left / visible);
   - both objects fully visible;
   - target absent;
   - crowded (three objects);
   - all positions inside the reach.
3. **Controllers at a matched observation budget:**
   - none;
   - stationary recheck;
   - fixed right turn;
   - fixed left turn;
   - **turn-away** (equal magnitude, away from the hidden side);
   - an image-evidence direction rule: turn toward the border the noun-coloured candidate touches, or toward the unseen side of the start view if none (camera + encoders only).
4. **Endpoints:**
   - primary: both kept, evidence rule vs fixed right;
   - mechanism: turn direction vs hidden side;
   - also wrong-object lifts, abstention on target-absent scenes, disturbance.

<a id="review-28b-yaw"></a>

##### Independent review of 28B · Start yaw is a useful stress test, with two confounds

**My answer is yes for feasibility and no for claiming balanced left/right evidence yet.** I ran a CPU-only projection check with the project's `g1pp.perception` waist kinematics, camera mount and pinhole intrinsics. See `scripts/vla/q24/check_q28b_fov.py`. The grid uses 41 × 97 points at 5 mm spacing in x = 0.25–0.45 m and y = −0.38–0.10 m, z = +25 mm in pelvis coordinates. Nominal roll and pitch are zero, with a 456 × 256 camera and 42° vertical field of view. Each row partitions the 3,977 grid centres into in-frame, beyond a horizontal edge, and outside vertically with u still in range.

| Waist yaw in radians | In frame | Beyond left | Beyond right | Vertical miss only |
|---|---|---|---|---|
| +0.35 | 2,210 | 0 | 1,524 | 243 |
| 0 | 3,670 | 0 | 307 | 0 |
| −0.65 | 3,606 | 0 | 0 | 371 |
| −0.70 | 3,489 | 30 | 0 | 458 |
| −0.35 | 3,913 | 0 | 0 | 64 |

1. **Workspace side and image border differ.** At −0.65 the 371 missing nominal centres are all below the frame. For example, x = 0.31, y = +0.08 projects to (45.8, 279.7) pixels. The image ends at row 255. A point on the left of the workspace can leave through the bottom of the image. At −0.70 there are only 30 centres beyond the left border. Actual jitter, pitch, object extent, the hand, other occluders and detector failures can change the observed pattern. These counts describe the nominal grid, not production episode frequencies or completed grasps.
2. **The existing command can already turn in both directions.** In `look_q28.py` the turn target is the absolute `LOOK_YAW = −0.35`. From +0.35 the change is −0.70, while from −0.65 the change is +0.30. A fixed endpoint can appear to choose the right direction without using image evidence. In this geometry the −0.35 view would bring all 1,767 missing centres from +0.35 and 307/371 from −0.65 into the frame. The start encoder alone could also predict the direction. This is a strong inexpensive control for the scientific claim.

**Proposed revision before spending GPU time.**

- First use a dev set of shared visible layouts across starts. The intersection of the three start views contains 1,849 nominal centres. Check full masks and clearances in delivered renders, camera estimate freshness, first drive, both kept, strict, falls and disturbance. Use the same layout draws including the plate. Compare the old endpoint to a no-turn baseline at each start. A large start-dependent manipulation loss undermines a visual comparison. Test a matched final posture and track reacquisition before expanding.
- Label **offline** which evidence was actually missing on the common first image. Report horizontal clipping, bottom clipping, arm occlusion, other occlusion, no detection and full visibility separately. Keep the requested noun balanced within start bins. Missing-side truth, grid membership and scene IDs must never enter runtime logic. A controller that turns away based on the simulator's hidden target would violate the rule. Use prespecified signed turns or an independently randomized direction, then classify toward/away offline.
- Compare absolute −0.35 recentering, an encoder-only direction rule, fixed signed relative turns, a stationary recheck and an image-plus-encoder rule. Match observation time and allowed yaw excursion, and report actual angle moved, target reacquisition, disturbance and time separately. Include absent-target requests as a separate rejection test. Keep both kept on target-present paired layouts as the main endpoint.
- Before a full study, ask whether multiple useful actions are actually possible **at the same encoder yaw**. If the image cannot contribute beyond a yaw-only rule, focus the claim on **when to look and when to abstain**. If both directions occur within matched start bins, require an advantage over the stronger prespecified recentering and yaw-only baselines on held-out layouts before claiming visual direction selection. There is no reason to train a direction network yet.
- Only the geometry audit ran here. No Isaac or 28B policy experiment was launched. Both GPUs are assigned to the higher-priority V19c/d comparison.

#### CoRL research direction and decision rule

**My view.** This is a credible simulation research question. The present two-shape system alone is too narrow for a strong CoRL submission. The most interesting result would be reliable transfer of a previously redundant word into action under partial observability, with the robot deciding when a second view is worth the time and risk. A useful negative result would be that an inexpensive contour statistic explains the entire gain. If so, report it and shift the contribution toward the visibility and intervention study.

There is substantial related work. [CLIPort](https://proceedings.mlr.press/v164/shridhar22a.html) separates semantics and spatial precision. [MOO](https://arxiv.org/abs/2303.00905) uses object localization to condition manipulation. [RoboGround](https://arxiv.org/abs/2504.21530) studies masks as an interface to control. [LIBERO-CF](https://arxiv.org/abs/2602.17659) studies alternative instructions on plausible layouts, and [ActiveVLA](https://arxiv.org/abs/2601.08325) already explores active viewpoint selection. Hierarchy, grounding masks, paired instructions and moving the camera are each established ideas. No priority claim is warranted. Our specific test is whether redundant language in existing demonstrations can supervise a reusable, uncertainty-aware target selector without object annotations or privileged observations, and whether it preserves task completion when the shortcut is removed.

**Order of work after this queue.** No additional training or automatic deletion follows Step 23.

1. Audit raw camera failures with the same sensor path. Save what the head camera sees and the predicted masks, including dropped frames. Cross initial side, distance and occlusion independently. Add single-object and three-object scenes so there is no implicit assumption that a second object exists. Test equal-colour, equal-shape pairs with a different distinguishing word. Include instructions whose correct response is to abstain. Give each method the same time and sensing budget. Keep all trials in the denominator.
2. Compare always act, abstain on conflicting evidence, fixed scan, and an evidence-dependent second view. Use only instruction, observation history, measured encoder changes, known calibration and time. Simulate feasible waist movement with the existing controller and measured-rate limits. Do not reposition a virtual camera independently of the body. Evaluate whether the same identity is retained after a view change using RGB-D and encoder-based reprojection. Global coordinates, hidden candidates and true camera transforms must stay outside the selector. Set the thresholds on development scenes. Count both-instruction strict completion, wrong lifts per request, abstentions, time to completion and falls. A reduction in wrong lifts accompanied by lower coverage needs its full trade-off curve.
3. For an end-to-end comparison, use a small auxiliary region-ranking loss on matched prompts where changing just one noun changes the target. Obtain weak region labels from unambiguous colour phrases or the observed final hand approach via encoder FK and RGB-D. Reject uncertain labels. Include a text-blind control, shuffled nouns and an equal-budget continuation. Keep the low-level timing identical. Compare at least three independent training seeds before claiming a small recipe improvement.
4. Broaden beyond this one generator. Use held-out shapes and dimensions, materials, lighting, clutter, paraphrases, reversed correlations, camera calibration errors, streamed timing and independent camera noise repeats. Test a second renderer such as MuJoCo using the same camera code, an additional manipulation task, a strong pretrained detector and a controller matched for inputs. Freeze the final evaluation split before tuning. Report training variability separately from scene variability. Results on Isaac alone cannot support any claim of physical transfer.

#### Reproduction and supervision

All new files are in `scripts/vla/q22/` and `output/vla/q22/` on Denver. The prior 16–21 source, models and reports remain untouched. `pilot.sh` used GPU 0 and GPU 1 for the two Step 22 batches. `scene.py` is an isolated adaptation of the earlier evaluator. The size-matching generator branch was finalized after the pilot launched and is disabled for pilot reproduction. `queue22.py` runs the 28 validation batches in two workers, persists each checked job as a .ok file, then calls `analyze.py 23 --publish`. This replaces only the Step 23 block in this note. A concurrent edit detected during publication leaves the independent report on disk. A successful run logs STEP 23 COMPLETE. A missing tmux session alone is insufficient. The status at the top describes launch and points to this log. If a batch fails, inspect the traceback and preserve any partial result before retrying. A PAUSE file in the q22 output directory stops at a batch boundary. No automatic hardware action, scheduled future training or model promotion.

```bash
ssh denver
cd ~/Mohammad/pick_place
R=output/vla/q22
tail -15 "$R/queue.log"
nvidia-smi
.venv/bin/python -B scripts/vla/q22/audit.py
CUDA_VISIBLE_DEVICES="" ../isaaclab_ws/env_isaaclab/bin/python -B scripts/vla/q22/check.py
.venv/bin/python -B scripts/vla/q22/visibility.py
.venv/bin/python -B scripts/vla/q22/analyze.py 22 | diff -u "$R/step22.md" -
sha256sum --quiet -c "$R/step22.sha256"
# After Step 23 completes
.venv/bin/python -B scripts/vla/q22/analyze.py 23 | diff -u "$R/step23.md" -
sha256sum --quiet -c "$R/step23.sha256"
```

The scorer can be rebuilt in a separate project copy with empty q22 outputs using Isaac's Python, `extract.py` with CUDA disabled and `train.py` on one free GPU. The scripts refuse to overwrite the crops or weights. `shape.pt` is 92,954 bytes, with 21,377 parameters. The batch-of-64 initial selection calls took roughly 350–363 ms including cold initialization. This is neither a batch-one latency measurement nor part of the controller delay model. A separate live camera test remains necessary later. `check.py` covers synthetic components, instruction reversal, frame loss, motion association, a static-window control and manifest consistency.


### Denver queue for Steps 16–21, launched Dec 14 at 19:16 Berlin

#### FULL REPORT, Steps 16–21 (Claude, 2026-12-15 06:10; queue ended ALL_SIM_STAGES_DONE 05:52)

**Bottom line.** None of the six steps improved the VLA. v8 (v7 + thin-cylinder + recovery data) is **not better
than v7**: main test 42.4% vs 44.3% (50/57, p = 0.56), and lower in every family except shape; pooled over all
five Step 21 families v8 lost 133 and won 96 paired scenes (p = 0.017, post-hoc pooling). Following the user's rule
("if we didn't get better, stop"), nothing new was started. **v7 with 2 denoising steps and controller A remains the
VLA reference (about 42–44% under simulated delay and noise).** Every report was recomputed independently from the
raw JSONs; all counts, falls, win/loss and p-values matched (details under each step's result block).

**Rule check (no simulator in the policy).** In all six steps the VLA read only head RGB (with noise), encoder
positions and wrist FK, the instruction and its own previous commands. The simulator was used only to generate
scenes and instructions, to score, and to run the expert teacher (v17b, whose actor itself uses only camera-derived
estimates; the "lower pinch" uses only the camera-estimated height). No step broke the rule.

| Step | Question | Result (paired, same scenes) | Verdict |
|---|---|---|---|
| 16 | Does handling the delay better help (commit 4/5/6 ticks, raw vs rate-limited prefix)? | All within ±2 pp of A (best C +1.8, p = 0.53); removing overruns (198/222 → 0) gave nothing | No gain; keep A |
| 17 | How much do noise and v7's training matter? | Noise −3.1 pp (p = 0.30); v7 vs v5 at 2 steps +2.6 (p = 0.41); 4→2 denoising steps +7–8 pp for both models (p ≤ 0.014) | Speed matters, v7's training adds little, noise small |
| 18 | Does v7 follow language? Does a relay help? | Colour: never wrong (0/128). **Shape: ignored** (same object for different shape words in 39/49 pairs). Plates: partly. Relay +7 pp (n.s.), colour rule + expert 91–97% | Colour yes, shape no; motion is the weak part |
| 19 | Can the expert make thin-cylinder and recovery data? | Expert on thin cylinder 15.0%, lower pinch 20.8% (+5.8, p = 0.0014); recovery takeovers 60.2% | 179 thin + 214 recovery clips |
| 20 | Train v8 (3000 steps from v7) | Trained cleanly after a queue bug fix (missing `stats.json`); loss 0.026 | Done |
| 21 | Is v8 better than v7? | Main −1.8 (50/57, p = 0.56); thin −3.9 (14/24, p = 0.14); colour −7.8 (11/21, p = 0.11); shape +0.8; plate −8.6 (11/22, p = 0.08) | **Failed; v8 not promoted** |

**What we learned, most important first.**
1. **The VLA's own motion skill is the main limit.** Even with no delay, v5 managed only 55%. About 3/4 of failures are
   reach, grasp or transport errors. For colour instructions a simple colour-name rule plus the RL expert reaches 91–97%
   on the same scenes where v7 gets 63–71%.
2. **Delay costs about 10 points, and only faster inference recovers it.** Controller tricks (commit length, preview,
   overrun fixes, Step 12's blend and RTC) recover nothing measurable; 4→2 denoising steps gave +7–8 pp to both v5 and v7.
3. **Most of the gain from Step 12 to Step 15 came from inference speed, not from v7's prefix training** (v7 vs v5 at
   matched settings +2.6 pp, CI −2.9 to +8.1).
4. **v7 does not understand shape words.** It chooses by colour (and probably position). The training data likely never
   needed shape to tell objects apart.
5. **Small targeted data does not fix the motion.** 393 new clips (8% thin, 8% recovery in sampling) did not help and
   probably hurt slightly. The expert itself is poor on the thin cylinder (≤ 21%), so it cannot teach it well.
6. **Sensor and image noise costs only about 3 points.**
7. **Lower pinch** (8 mm below the camera-estimated top) helps the expert on thin objects. This is a real-robot-compatible
   improvement to v17b worth keeping in mind.

**Why v8 might be worse (not isolated; the protocol called Step 20 a combined experiment).** (a) Recovery clips start
mid-episode in v7-driven states, which may teach corrections that conflict with the main demos. (b) Two grasp heights
for the same thin object (normal and lower pinch) give conflicting targets. (c) The prefix sampler changed (v7 trained on
lengths 0 / 8 / 6–12; v8 on 0 / 4 / 4–6). (d) 3000 more steps on a slightly shifted mix may cause mild forgetting.
(e) Plain training-run variance: we have never retrained the same recipe twice, so a −1.8 pp main-test difference may be
within run-to-run noise. Only the pooled result (p = 0.017) suggests a real, small degradation.

**Incidents.** (1) Step 20 stopped once on a queue bug (`train.sh` omits `generate_stats`); fixed without editing queue
files and restarted at 01:38 (details below the Step 19 block). (2) Disk: `~/Mohammad/isaaclab_ws/NEURA` (184 GB,
separate project, verified unused) deleted with the user's approval; 150 GB test allocation now succeeds.

**Files.** v8: `~/Mohammad/vla/runs/v8` (6.9 GB, `output/vla/q16/v8.sha256` verified), dataset
`~/Mohammad/vla/datasets/g1_pickplace_v8`, raw clips `~/Mohammad/vla/raw/q16` (~0.7 GB). v8 not promoted; keep until the
reviewer has looked, then delete with the user's OK (user preference: remove what is not useful).

**Options for the next decision (nothing started; user and reviewer to decide).**
1. **Hierarchical system (my recommendation for the real robot).** Language and vision choose the target, the RL expert
   v17b moves. The colour rule already gets 91–97%; it needs a selector that also handles shape and other words (e.g. an
   open-vocabulary detector or VLM on the head image, with camera-only inputs). This uses the part that works (v17b's
   motion) and the part the VLA does fairly well (colour grounding).
2. **If end-to-end VLA must continue:** first retrain the v7 recipe once with another seed to measure run-to-run variance
   (about 4 h on both A40s); without that we cannot judge any data change below about 5 points. Then, in order: faster
   inference (the only lever that worked), shape-disambiguation scenes in the data, and more expert demos at scale rather
   than small targeted sets.
3. **Improve the expert on thin objects first** (lower pinch +5.8 pp, but still ≤ 21%) before recording more thin demos.
4. **Hardware timing** is still pending (no deployment computer or D435 trace yet). Every delay number so far is a
   Denver A40 proxy.

**Message for the reviewer.**
> Steps 16–21 are finished; all reports were recomputed from raw JSONs and match. Summary: (16) delay handling
> (commit 4/5/6, raw vs rate-limited prefix) changes nothing; overruns 198/222 → 0 with no gain. (17) Noise costs about
> 3 pp; v7 vs v5 at matched 2-step settings is +2.6 pp (CI −2.9 to +8.1); 4→2 denoising steps gives +7–8 pp to both
> models, so most of the earlier gain was inference speed, confirming your Step 13 caution. (18) v7 follows colour
> words (0/128 wrong) but ignores shape words (same object for different shape instructions in 39/49 pairs). A
> colour-name rule plus the RL expert gets 91–97%; the one-query relay is not better than v7. (19) The expert itself
> reaches only 15–21% on the thin cylinder; a lower pinch from the camera height helps (+5.8 pp, p = 0.0014). (20) v8
> trained after one queue fix (missing `stats.json`). (21) v8 failed: main 42.4 vs 44.3% (50/57, p = 0.56), worse in
> four of five families, pooled 96/133 (p = 0.017). Per the user's rule we stopped; v7 2-step with controller A stays
> the reference. Questions: (1) Is the v8 drop real or training variance? Should we retrain the v7 recipe once to measure
> it? (2) Which v8 ingredient do you suspect most: recovery clips, the two thin grasp heights, the prefix-sampler change,
> or the extra steps? (3) Do you agree that the evidence now favours a hierarchical system (camera-only target selection
> plus v17b for motion) for the real robot over more end-to-end VLA data? (4) If end-to-end continues, how would you
> add shape grounding?


**Disk cleanup 20:00 (user-authorised):** deleted `~/Mohammad/isaaclab_ws/NEURA` (184 GB, a separate MAiRA 7M
world-model project, last note 2026-11-11). Checked first: not referenced by pick_place, vla, the Isaac env (.pth,
activate scripts), crontab or .bashrc; no symlinks into it; no GPU job used it. Two orphaned 38-day-old bash polling loops
(PIDs 281450, 302558; read-only watchers waiting for NEURA PPO checkpoints) still have it as cwd. They are harmless
(sleep 60 forever), left running, and can be killed. Nothing in our project deleted (v4 and the v3 dataset kept).
Quota test after deletion: fallocate 150 GB succeeded (was 7-8 GB). This removes the disk risk for Step 20 (it needs 7.1 GB).

**Claude check 06:10:** queue finished 05:52 (ALL_SIM_STAGES_DONE). Step 21 verified; v8 failed. Full report above. Stopped per the user's rule; nothing new started.

**Claude check 05:51:** Step 21 30/32 batches. Raw v8 vs v7: main 163 vs 170 /384, thin 26 vs 36 /256, object pairs 75 vs 85, shape 57 vs 56 /128; v8 plate pairs running (last 2 batches); no errors.

**Claude check 05:21:** Step 21 healthy, 24 batches. Raw so far: **v8 main 163/384 = 42.4% vs v7 170/384 = 44.3%** (same scenes, paired test pending); v8 thin 17/128 vs v7 24/128 on seeds 9600-9601; no errors; quota ok.

**Claude check 04:51:** Step 21 healthy, 16 batches: v7 language object 85/128, shape 56/128, plate 91/128 (raw); v8 main test started 04:44; no errors; quota ok.

**Claude check 04:21:** Step 21 healthy, 10 batches done: v7 main 170/384 = 44.3%, v7 thin 36/256 = 14.1% (raw); v7 language pairs running, v8 batches after; no errors; quota ok.

**Claude check 03:51:** Step 21 healthy: 2 batches done (v7test 31, 26 /64), GPUs 77%, no errors, quota ok.

**Claude check 03:40:** Step 20 COMPLETE 03:36: v8 saved (3000 steps, 1 h 57 min, mean train loss 0.0258 vs v7 0.0269 over its 6000 steps; 6.91 GB; `v8.sha256` re-verified OK; `g1_prefix_rtc` true; v7 files unchanged since Dec 14 13:46). Step 21 (v7 vs v8, seeds 9300-9305) started 03:36; ETA ~06:00-06:30.

**Claude check 03:21:** v8 training healthy: step 2608/3000, loss 0.022-0.024, LR decaying, no NaN/OOM, GPUs 99%; ETA ~03:36; quota ok.

**Claude check 02:51:** v8 training healthy: step 1834/3000, 2.32 s/it, loss 0.023-0.025, no NaN/OOM, GPUs 99-100%; ETA ~03:36; quota ok.

**Claude check 02:21:** v8 training healthy: step 1061/3000, 2.33 s/it, loss 0.024-0.031, grad norm 0.16-0.32, no NaN/OOM, GPUs 100%; ETA ~03:36; quota ok.

**Claude check 01:51:** v8 training healthy: step 291/3000, 2.35 s/it, loss 0.026-0.029 (v7 final avg 0.027), grad norm 0.2-0.3, no NaN/OOM, both GPUs 100%; ETA ~03:37; quota ok.

**Claude check 01:45:** Step 19 COMPLETE 01:30 (verified). Step 20 STOPPED 01:30 on a missing `stats.json` (queue bug), fixed and restarted 01:38 (details below the Step 19 block); v8 training running, 2.47 s/it, ETA ~03:45.

**Claude check 01:21:** healthy. Step 19 23/26: thin 96/640 = 15.0%, lower 133/640 = 20.8% (raw); recovery recording 43, 39, 44 /64 so far; raw/q16 611 MB; GPUs active; no errors; quota ok.

**Claude check 00:51:** healthy. Step 19 15/26: thin teacher 96/640 = 15.0% kept; 'lower' teacher (grasp 8 mm lower) 71/320 = 22.2% so far (raw); raw/q16 124 MB; GPUs active; no errors; quota ok.

**Claude check 00:21:** healthy. Step 19 thin-cylinder recording 2/26 batches (expert teacher on 22x80 mm cylinder: 9/64, 12/64 kept; raw/q16 14 MB so far); GPUs 70-77%; no errors; quota ok.

**Claude check 00:20:** Step 18 COMPLETE 00:13 (verified; reading below the Step 18 block); Step 19 started 00:13 (allocation check 7.37 GB passed).

**Claude check 23:50:** healthy. Step 18 16/24 (raw kept /128, shape pairs): v7 60, swap 59, repeat 65; plate pairs running (bridge logs current, GPUs bursty to 55-77%); no errors; quota ok.

**Claude check 23:20:** healthy. Step 18 10/24 (raw kept /128, object pairs): relay 91, v7 82, swap 89, repeat 88, text rule baseline 124; shape pairs running; GPUs 59-73%; no errors; quota ok.

**Claude check 22:51:** healthy. Step 18: object-pair relay (v7 plan picks the hue, v17b executes, clean) 47 + 44 = 91/128 kept (raw); plain v7 object pairs running; GPUs 61-69%; no errors; quota ok.

**Claude check 22:50:** Step 17 COMPLETE 22:43 (verified; reading below the Step 17 block); Step 18 running.

**User request 22:30 (pending):** keep checking; add every finding to this note; when the queue ends (Step 21, ~07:30-08:00 Dec 15) write a full report of Steps 16-21 here plus a message for the reviewer.

**Claude check 22:20:** healthy. Step 17 6/12: clean v7 178/384 = 46.4% (raw; same scenes as Step 15 noisy v7d2 166/384 = 43.2%), v5 two-step running; GPUs 44-69%; no errors; quota ok.

**Claude check 22:00:** Step 16 COMPLETE 21:52 (verified, null result, A kept; reading below the Step 16 block); Step 17 running.

**Claude check 21:50:** healthy. 34/36 done; A 42.2, D 40.6, B 40.4, C 44.0, E 157/384 = 40.9% (raw), F running (26, 26, 25, 26 = 103/256); last DONE 21:43; no errors; quota ok.

**Claude check 21:20:** healthy. 28/36 done; A 42.2%, D 40.6%, B 40.4%, C 169/384 = 44.0% (raw), E running (24, 25, 29, 25 = 103/256), F pending; GPUs active (bursty, bridge logs current); no errors; quota ok.

**Claude check 20:50:** healthy. 20/36 done; A 42.2%, D 40.6%, B 155/384 = 40.4% (raw), C running (25, 28); GPUs 76-90%; no errors; quota ok.

**Claude check 20:20:** healthy. 14/36 done; A 162/384 = 42.2%, D 156/384 = 40.6% (raw counts, no paired test yet), B running (30, 24); GPUs 56-88%; no errors; quota ok (10 GB).

**Claude check 19:52:** healthy. Step 16 8/36 batches done (A complete: 31,27,23,28,29,24 = 162/384 = 42.2%; D running: 29, 27), both GPUs 67-79%, no STOP/FAILED/Traceback, quota fine after the NEURA cleanup (10 GB test ok).

**Claude check 19:45:** queue healthy (Step 16, 4/36 batches validated: A 31, 27, 23, 28 of 64; both GPUs busy;
no errors). Half-hourly checks + an alert on every stage COMPLETE/STOP are set. Two open points for the user:
(1) disk: about 7-7.6 GB free now; Step 19 writes new raw clips first (estimate 0.3-0.7 GB from dagger1 at ~1.3 MB
and v2full at ~1.8 MB per clip), and Step 20 requires 7.1 GB free before training, so the training stage may stop
at its capacity check (safe stop, nothing corrupted, but no v8 until space is freed; v4 is the only other
deletable run, not touched without the user's OK). (2) Rule: this queue continues after negative or inconclusive
results ("neither a negative result nor an inconclusive one cancels the later work"), while the user's earlier
rule was "continue only on improvement, otherwise stop". The queue was authorized by the user; flagged so the user
can decide whether to pause before Step 20 (create `output/vla/q16/PAUSE`).

**The user authorized the full simulation sequence, including training.** The status above older VLA entries supersedes their waiting messages. The working reference is v7 with two denoising steps and a raw four-tick prefix. Step 15 got 166/384 under simulated noise. This is a research baseline. No model in this queue has been approved for physical deployment.

**Live record.** On Denver the project is `~/Mohammad/pick_place` and the GR00T workspace is `~/Mohammad/vla`. The queue runs in tmux `pp_vla_q16` from the project directory. Steps run in order. Within each evaluation, GPU 0 and GPU 1 take alternating 64-environment batches. Training uses both together. The first pair took about nine minutes including startup. Budget roughly half a day for the chain. Contention, rendering, conversion and training can change that estimate.

```bash
ssh denver
cd ~/Mohammad/pick_place
R=output/vla/q16
tmux has-session -t pp_vla_q16
tail -25 "$R/queue.log"
ls "$R"/done* "$R"/*.ok 2>/dev/null | tail
nvidia-smi
```

The log is authoritative. BEGIN names a batch and GPU. DONE follows result validation. COMPLETE follows publication. STOP requires inspection. ALL_SIM_STAGES_DONE means the simulation chain ended. A missing tmux session alone says nothing about success. Batch plans are in `jobs16.json`, then `jobs17.json` through `jobs21.json` as stages start, with `jobsrelay.json` for the one-query test. Step 20 uses dataset and training manifests instead. `scripts/vla/q16/stages.py` defines future plans. `choice.json` freezes the carry-forward setting. Neither a negative result nor an inconclusive one cancels the later work.

**Evidence and verification.** Code is isolated under `scripts/vla/q16/`. Each batch has `<tag>.json`, `<tag>.ok`, `isaac_<tag>.log` and, for GR00T, `bridge_<tag>.log`. The .ok file holds the job parameters. The runner checks seed, 64 unique ordered rows, valid layouts, totals, noise and pairing, model and sampler log, query count, delay ticks and preview residual where applicable. Reports recheck episode outcomes and scene identity for paired comparisons. Each completed stage writes a Markdown report, a SHA256 manifest and a `doneN` file. The report replaces only its delimited block below. Concurrent edits detected during publication stop publication and leave the report on disk. Keep the markers intact.

```bash
# From the project on Denver. Replace 16 with a completed stage.
N=16
sha256sum --quiet -c "$R/step$N.sha256"
.venv/bin/python -B scripts/vla/q16/report.py "$N" | diff -u "$R/step$N.md" -
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/vla/q16/check.py
# For v8 after Step 20
(cd ../vla/runs/v8 && sha256sum --check ../../../pick_place/output/vla/q16/v8.sha256)
```

The first two A batches passed at 19:25 with 31 and 27 kept. Both had zero preview residual. These are partial reference counts only. CPU checks covered generated scenes, colour parsing, the candidate selector, the limiter, prefix sampling and a recount of the first results. See `cpu.log`. The GR00T command parser, v7 processor load, the existing causal-history and prefix tests, and conversion of one prior recording to a temporary episode also passed. Later GPU stages are pending until their own evidence appears.

**Metrics.** Kept means the scripted final placement and withdrawal test passed. Strict is the subset with no other object's final XY displacement over 3 cm. It cannot catch an object that moved and came back. Each failure appears once, in the evaluator's priority order of lost after success, fell before a placement, wrong object first, lifted without placing, reached without lifting, or never reached. Any fall is a separate overlapping safety count. Results show exact two-sided paired binomial tests on discordant episodes. Pair rows and runs sharing a seed can be correlated. Treat secondary contrasts as descriptive. A matched comparison checks object and plate attributes, instruction, target, positions and environment order. A seed does not guarantee bit-identical physics.

**Input contract.** The VLA reads its head RGB history, encoder positions, encoder FK, instruction and optional own cached commands. Commitment is configured before the next delay draw. No future measurements, sampled delay, actor-side simulator masks, object IDs, poses, rewards, success flags or takeover labels enter the VLA. The baseline harness also computes unused expert diagnostics. Their scene labels are disconnected from VLA actions. All new expert-controlled runs in `extra.py` use text-derived colour thresholds or a sensor-only selection, camera RGB-D, encoders, IMU and controller history. The simulator scores outcomes, generates scenes and selects successful recordings offline. The dataset includes no simulator pose or object metadata as policy features. See `docs/DESIGN.md`.

**Additional verification at launch.** `plans_by_choice.json` lists the later batches for every possible Step 16 selection. Training is a single two-GPU stage between collection and confirmation. `launch.sha256` records the queue source, timing distribution, plans and existing evaluation entry points. Run `sha256sum --quiet -c "$R/launch.sha256"` for a drift check. An early preflight in `preflight.log` failed before launching a job because the file was named queue.py, hiding Python's queue module. Renaming it to runner.py fixed that. The live runner started before relay support was added to the validator. Step 18 starts that subpass in a fresh stages.py process which loads the relay-aware version. The original process handles the standard jobs only. A temporary copy of the note passed all six result-marker checks and a simulated tie kept A. A separate CPU test reconstructed all 53 action channels from an existing recording for each commitment length.

#### Step 16 · Command timing and controller preview

36 batches, 384 episodes per condition. v7 two steps, seed 9100–9105, action seed 160000–160005, sensor and RGB noise, eight 25 Hz ticks between observations, frozen prefix only. Timing draws come from `output/vla/step14/d2_timing.json`. This is a batch-one A40 proxy. The controller waits at least the commitment and then starts the new plan at its elapsed index. A cold start waits stationary. All settings keep both arm and hand rate limits.

| Setting | Committed ticks | Prefix supplied |
|---|---:|---|
| A | 4 | Raw plan, current baseline |
| D | 5 | Preview of rate-limited targets |
| B | 5 | Raw plan |
| C | 4 | Preview of rate-limited targets |
| E | 6 | Raw plan |
| F | 6 | Preview of rate-limited targets |

`commit.py` previews two 50 Hz updates per tick from the last issued command. It samples the first half-step to match recording. `bridge.py` reconstructs the wrist FK and action channels from these commands for limited runs. After issue, `scene.py` checks all 16 commanded channels against the preview with a tolerance of 1e-5 rad. This verifies commands before actuator lag, not physical joint tracking. A preview is also checked in raw runs. A request overrun means the robot had to use more of the old plan than the model was given.

D vs A is the main test. B and C separate the timing and preview changes. E and F test the longer wait. For carry-forward require positive net wins, exact p ≤ .05 for D or ≤ .01 for another candidate, at least as many strict successes and no more falls than A. Choose the most net wins among eligible settings, breaking ties by descending letter. Otherwise keep A. This is a development selection with several comparisons. Step 21 repeats a selected change on unused scenes.

<!-- Q16_RESULTS_16 -->

| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 162/384 (42.2%) | 131 | 59 | 51 | 79 | 20 | 10 | 3 | 3 |
| D | 156/384 (40.6%) | 127 | 63 | 57 | 78 | 14 | 11 | 5 | 5 |
| B | 155/384 (40.4%) | 126 | 73 | 50 | 82 | 11 | 10 | 3 | 3 |
| C | 169/384 (44.0%) | 137 | 52 | 48 | 80 | 16 | 16 | 3 | 3 |
| E | 157/384 (40.9%) | 129 | 68 | 51 | 80 | 16 | 8 | 4 | 4 |
| F | 154/384 (40.1%) | 132 | 55 | 62 | 76 | 14 | 18 | 5 | 6 |

- A kept by seed [31, 27, 23, 28, 29, 24]. Mean wait 197.1 ms. Overruns 198/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- D kept by seed [29, 27, 23, 26, 29, 22]. Mean wait 201.4 ms. Overruns 8/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- B kept by seed [30, 24, 28, 21, 24, 28]. Mean wait 201.4 ms. Overruns 8/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- C kept by seed [25, 28, 30, 29, 29, 28]. Mean wait 197.1 ms. Overruns 198/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- E kept by seed [24, 25, 29, 25, 29, 25]. Mean wait 240.0 ms. Overruns 0/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- F kept by seed [26, 26, 25, 26, 28, 23]. Mean wait 240.0 ms. Overruns 0/222. Limiter changed 100.0% of preview rows. Max replay residual 0 rad.
- D vs A -1.56 pp, 49 wins / 55 losses, exact p = 0.6241. Strict 36/40, p = 0.731.
- B vs A -1.82 pp, 41 wins / 48 losses, exact p = 0.525. Strict 30/35, p = 0.6201.
- C vs A +1.82 pp, 49 wins / 42 losses, exact p = 0.5296. Strict 38/32, p = 0.5504.
- E vs A -1.30 pp, 45 wins / 50 losses, exact p = 0.6817. Strict 36/38, p = 0.9076.
- F vs A -2.08 pp, 47 wins / 55 losses, exact p = 0.4884. Strict 42/41, p = 1.
- D vs B +0.26 pp, 56 wins / 55 losses, exact p = 1. Strict 40/39, p = 1.
- D vs C -3.39 pp, 39 wins / 52 losses, exact p = 0.2082. Strict 28/38, p = 0.2678.
- F vs E -0.78 pp, 38 wins / 41 losses, exact p = 0.8221. Strict 32/29, p = 0.7982.
- Carry forward A for later experiments. This is a development choice.

<!-- END_Q16_RESULTS_16 -->

**Step 16 — Claude's independent check and reading (22:00).** Recomputed from the 36 raw JSONs (64 episodes each):
kept counts, falls, all eight paired win/loss counts and exact p-values match `step16.md` exactly; target, plate and
instruction are identical across all six settings for every (seed, episode). Reading:
1. **Null result.** No controller change beats A (best: C +1.8 pp, 49/42, p = 0.53; worst F −2.1 pp). Selection rule
   correctly kept A. By the user's rule this step is "not better".
2. **The overrun is not the bottleneck** (see the correction in the Step 17 reading: the delay amount still matters). The reviewer's Step 15 finding (prefix 4 vs actual delay, overruns) is real
   (A: 198/222 requests overran), but removing it does not help: 5 ticks cuts overruns to 8/222 (B, D) and 6 ticks to
   0/222 (E, F), with equal or slightly lower success. So the 4-tick mismatch costs little or nothing measurable.
3. **Previewing the rate-limited command does not help either** (C vs A +1.8, D vs B +0.3, F vs E −0.8; all p > 0.5).
4. **A reproduces on fresh seeds:** 42.2% on 9100–9105 vs 43.2% for the same setting (v7d2) on 9000–9005 in Step 15.
5. **Where the losses are (A, exclusive):** 59 never reached, 51 reached but no lift, 79 lifted but not placed, 20
   placed then lost, 10 wrong object, 3 falls. About 3/4 of failures are reach/grasp/transport quality, not timing.
   The remaining gain must come from the policy itself (data, thin-object grasps, recovery), which is what Steps 19–20 target.
6. Queue continues with A (by its design, user-authorised launch); Step 17 started 21:52.
7. **Why this null result matters (as told to the user).** (a) It rules out the delay/overrun as the main cause:
   since Step 12 the delay looked like the main loss (sync 55% vs 29-37% with delay), and the obvious bug the
   reviewer found (prefix shorter than the real delay 87% of the time) was fixed completely here with no gain.
   (b) It points the work at policy skill (reach/grasp/transport), i.e. data and training, not the controller.
   (c) For the real robot: success is flat across 4/5/6 committed ticks and raw vs preview prefixes, so hardware
   can use the simple controller A without careful tuning. (d) A is stable on fresh scenes (42.2 vs 43.2%), so the
   baseline is trustworthy. (e) With the controller unchanged, any v8 gain in Step 21 is attributable to data/training.
   User's view: results not good. My expectation for v8: modest gain at best (a few points), mainly thin objects and
   recovery; no big jump.

#### Step 17 · Noise and checkpoint controls

12 batches. Replay 9000–9005 and action seeds 150000–150005 with two denoising steps, four raw ticks and the Step 15 timing draws. Compare clean v7 against the six saved noisy v7d2 batches. Then compare a new noisy v5 two-step run against that same noisy v7 reference. Verify identical layouts and delay sequences. This measures the combined effect of sensor and image corruption under this setup. It also checks whether v5 benefits from the faster sampler. The model contrast still includes differences in the clean-timestep handling and training history. Do not infer the effect of one training change.

<!-- Q16_RESULTS_17 -->

| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 178/384 (46.4%) | 146 | 55 | 35 | 71 | 28 | 12 | 5 | 5 |
| v5two | 156/384 (40.6%) | 137 | 64 | 43 | 96 | 13 | 10 | 2 | 3 |
| noisy15 | 166/384 (43.2%) | 139 | 57 | 48 | 77 | 21 | 11 | 4 | 4 |

- clean vs noisy15 +3.12 pp, 62 wins / 50 losses, exact p = 0.2986. Strict 52/45, p = 0.5426.
- noisy15 vs v5two +2.60 pp, 64 wins / 54 losses, exact p = 0.4075. Strict 48/46, p = 0.9179.

<!-- END_Q16_RESULTS_17 -->

**Step 17 — Claude's independent check and reading (22:50).** Recomputed from the raw JSONs (q16 clean/v5two and
Step 15 v7d2/v5pre/v7d4, seeds 9000–9005, identical target/plate/instruction per episode): all counts, falls,
win/loss and p-values match `step17.md`. Extra paired comparisons on the same scenes:
| Comparison | Diff | Wins/losses | exact p | 95% CI |
|---|---:|---:|---:|---:|
| clean v7 vs noisy v7 (noise cost) | +3.1 pp | 62/50 | 0.30 | −2.3 to +8.5 |
| v7 vs v5, both 2-step, noisy (training effect) | +2.6 pp | 64/54 | 0.41 | −2.9 to +8.1 |
| v5 2-step vs v5 4-step (Step 15 v5pre) | +7.8 pp | 72/42 | **0.0064** | |
| v7 2-step vs v7 4-step (Step 15) | +7.3 pp | 75/47 | **0.014** | |
Reading:
1. **Sensor + image noise costs about 3 points**, not significant. It is not a main loss.
2. **v7's training adds little over v5 at matched settings** (+2.6 pp, CI −2.9 to +8.1). The faster sampler
   (2 steps, shorter delay) gives the same ~+7–8 pp to both models. So most of the progress from Step 12 to Step 15
   came from inference speed, not from v7's prefix training. This confirms the reviewer's caution on Step 13.
3. **Correction to my Step 16 reading.** I wrote "timing is not the bottleneck". More precise: *how the controller
   handles the delay* (commit length, raw vs preview prefix, overruns) makes no measurable difference, but *the
   amount of delay/sampler cost* does: going from 4 to 2 denoising steps (~251 → ~197 ms) gave +7–8 pp for both models,
   and Step 12 v5 with no delay was 55.2% (different seeds and model, so only indicative). Ranking of losses now:
   (i) policy skill: even with no delay about 45% of episodes fail; (ii) delay: roughly 10 points, recoverable only
   by faster inference, not controller tricks; (iii) noise: about 3 points.

#### Step 18 · Language, position and a fast controller

24 batches including the relay. Two clean seeds 9200–9201 per setting give 64 paired scenes. Each pair has identical layouts and starting poses. Candidates are inside the trained workspace. Object pairs have two same-shaped blocks of different colours. Shape pairs have a block and cylinder of the same colour. Plate pairs have one object and two equal-size plates. Target side is randomized. Each family has a second pass with exchanged candidate positions and a same-instruction control. The same row receives the same action seed across passes. Within a pair the two rows draw their own action noise. The repeat control measures that variation. Both-in-pair success requires both final placements. The choice proxy is correct first lift for both object instructions or ever placing on each requested plate for a plate pair. An unsuccessful reach need not imply misunderstanding.

`challenges.py` supplies the three generators. On object and plate pairs, a rule baseline parses the two named colours, thresholds camera pixels and uses v17b at 50 Hz. On object pairs a separate relay requests one initial v7 plan while stationary. It projects the predicted wrist poses to the grasp point and selects the nearest visible RGB-D colour centroid along the first 30 predicted ticks, excluding the named plate hue. It abstains on an empty candidate set. v17b then moves using that hue and the named plate colour. The report measures this selector separately from task success. This is a constrained hue-based interface, with no shape disambiguation, no replanning by GR00T and no claim about open-vocabulary grounding. It can fail if the plan is inaccurate or a colour is missed. These clean tests cannot establish robustness to real lighting.

<!-- Q16_RESULTS_18 -->

| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| objectRelay | 91/128 (71.1%) | 89 | 3 | 1 | 1 | 1 | 30 | 1 | 2 |
| object | 82/128 (64.1%) | 81 | 19 | 10 | 10 | 5 | 0 | 2 | 2 |
| objectSwap | 89/128 (69.5%) | 88 | 21 | 5 | 6 | 4 | 0 | 3 | 3 |
| objectRepeat | 88/128 (68.8%) | 88 | 12 | 5 | 11 | 7 | 0 | 5 | 5 |
| objectText | 124/128 (96.9%) | 121 | 1 | 2 | 1 | 0 | 0 | 0 | 0 |
| shape | 60/128 (46.9%) | 60 | 12 | 4 | 6 | 4 | 40 | 2 | 2 |
| shapeSwap | 59/128 (46.1%) | 57 | 9 | 8 | 9 | 3 | 36 | 4 | 4 |
| shapeRepeat | 65/128 (50.8%) | 62 | 10 | 3 | 5 | 7 | 35 | 3 | 3 |
| plate | 80/128 (62.5%) | 80 | 2 | 7 | 29 | 8 | 0 | 2 | 2 |
| plateSwap | 83/128 (64.8%) | 83 | 0 | 3 | 30 | 11 | 0 | 1 | 1 |
| plateRepeat | 78/128 (60.9%) | 78 | 3 | 8 | 30 | 7 | 0 | 2 | 2 |
| plateText | 117/128 (91.4%) | 117 | 1 | 0 | 7 | 3 | 0 | 0 | 2 |

- objectRelay 29/64 kept both, 30 chose both.
- Relay selector matched the requested hue in 95/128. Abstained in 0.
- object 22/64 kept both, 35 chose both.
- objectSwap 30/64 kept both, 36 chose both.
- objectRepeat 36/64 kept both, 51 chose both.
- objectText 60/64 kept both, 62 chose both.
- shape 6/64 kept both, 10 chose both.
- shapeSwap 4/64 kept both, 13 chose both.
- shapeRepeat 27/64 kept both, 35 chose both.
- plate 24/64 kept both, 33 chose both.
- plateSwap 27/64 kept both, 41 chose both.
- plateRepeat 29/64 kept both, 40 chose both.
- plateText 53/64 kept both, 58 chose both.
- objectRelay vs objectText -25.78 pp, 2 wins / 35 losses, exact p = 1.024e-08. Strict 4/36, p = 1.857e-07.
- objectRelay vs object +7.03 pp, 25 wins / 16 losses, exact p = 0.211. Strict 24/16, p = 0.2682.
- plateText vs plate +28.91 pp, 44 wins / 7 losses, exact p = 1.212e-07. Strict 44/7, p = 1.212e-07.

<!-- END_Q16_RESULTS_18 -->

**Step 18 — Claude's independent check and reading (00:20).** Recomputed from the 24 raw JSONs (seeds 9200–9201,
64 pairs per setting): kept counts, kept-both, chose-both and the three paired tests match `step18.md`. (My "wrong first
lift" counts include episodes that later succeeded, so they are 0–1 higher than the report's exclusive "Wrong" column.)
Extra measure: in pairs where both rows lifted something, how often the *same* object was lifted although the two
instructions asked for different objects (repeat = same instruction twice, the control).

| Family | v7 kept /128 | v7 wrong first | same object lifted, different instructions | repeat control | Text rule + v17b |
|---|---:|---:|---:|---:|---:|
| Colour (object pairs) | 82 | 0 | 0/35 | 51/51 | 124 (96.9%) |
| Shape (block vs cylinder, same colour) | 60 | 40 | **39/49** | 51/54 | n/a |
| Plate (two plates) | 80 | n/a | n/a | n/a | 117 (91.4%) |

Reading:
1. **Colour words are understood.** v7 never lifted the wrong colour (0/128), and never lifted the same block for two
   different colour instructions. Its colour-pair losses are motion losses (19 missed, 10 no lift, 10 not placed).
2. **Shape words are ignored.** With a same-colour block and cylinder, v7 lifted the same object for both instructions in
   39/49 pairs (80%), as often as when the instruction was identical (51/54). It kept both rows in only 6/64 pairs
   (repeat control 27/64). So v7 selects by colour (and probably position), not by shape. Likely cause: training
   instructions rarely needed shape to disambiguate (to check in the v5 dataset).
3. **Plate words are partly followed.** v7 reached the requested plate in both rows in 33/64 pairs (repeat 40/64);
   its main plate failure is "lifted but not placed" (29).
4. **The relay does not help.** It projects v7's first plan onto the nearest colour, then v17b moves. Its selector
   matched the requested hue only 95/128, so it lifted the wrong object first 31 times, while v7 itself did 0 times.
   Kept 91 vs v7 82 (+7.0 pp, p = 0.21, n.s.) because v17b moves better, but far below the text rule (−25.8 pp,
   2/35, p = 1e-8). v7's early plan is not a reliable pointer to its target.
5. **A colour-name rule + the RL expert reaches 91–97%** on these clean pairs (plateText vs v7 +28.9 pp, 44/7,
   p = 1e-7). For colour instructions, language is not the hard part; v7's motion is. This matches Steps 16–17.
   Caveat: the rule baseline only handles colour vocabulary and clean lighting; it is not a general language model.
6. Clean scenes, inside the trained workspace, 128 episodes per setting: language findings are robust in direction
   (0 vs 40 wrong, 0/35 vs 39/49), the relay comparison is underpowered.

#### Step 19 · Thin-cylinder coverage and recovery data

26 batches. Seeds 9400–9409, 640 attempts per teacher setting, force a target of radius 22 mm and height 80 mm while retaining other objects. Both teachers use the same frozen v17b weights. The second subtracts 8 mm from a valid camera-estimated object height to test a lower pinch. This is a fixed offset for the whole setting. No simulator shape or dimension is sent to the controller. Compare kept, strict and falls. Keep successful demonstrations, preferring the unmodified controller when both succeed on a scene. This is targeted collection, with success-selection bias still present.

Recovery uses 384 noisy scenes, seeds 9500–9505. The selected v7 controller drives until a sampled 0.30–2.00 s takeover rounded down to the recording grid. The expert tracks the scene throughout. Its hand command is rate-limited from the actually issued command at takeover. The recorder saves 25 Hz encoder and issued target pairs, the learner's corrupted camera stream and up to 20 context frames before takeover. Reject already successful takeovers and clips with fewer than 40 expert frames. Keep up to two seconds past first success. The post-takeover VLA output is ignored. The normal preview check is omitted for these mixed-control trials. Thin expert clips use the rendered high-resolution RGB for recording and the expert's own noisy perception for control.

Raw clips go under `../vla/raw/q16/<tag>/`. Each has MP4, NPZ and JSON. Check `first_frame + loss_start == round(25 * dagger_switch_s)` for recovery. No samples begin in learner-controlled context. This is the second DAgger-style round, with early correction and successful recoveries only.

<!-- Q16_RESULTS_19 -->

| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| thin | 96/640 (15.0%) | 84 | 42 | 181 | 265 | 33 | 14 | 9 | 24 |
| lower | 133/640 (20.8%) | 112 | 39 | 154 | 266 | 22 | 18 | 8 | 10 |
| recover | 231/384 (60.2%) | 181 | 23 | 28 | 60 | 28 | 9 | 5 | 17 |

- Successful clips before de-duplication {'thin': 96, 'lower': 133, 'recover': 214}.
- lower vs thin +5.78 pp, 83 wins / 46 losses, exact p = 0.001429. Strict 67/39, p = 0.008417.

<!-- END_Q16_RESULTS_19 -->

**Step 19 — Claude's independent check and reading (01:45).** Recomputed from the raw JSONs (thin/lower 9400–9409,
recover 9500–9505): kept 96/640, 133/640, 231/384, falls 24/10/17, lower vs thin 83/46 (p = 0.0014) all match `step19.md`.
1. **A lower pinch helps the expert on the thin cylinder:** 8 mm below the camera-estimated height raises success
   15.0% → 20.8% (+5.8 pp, p = 0.0014, strict p = 0.008) and cuts falls 24 → 10. Only camera-estimated height is used
   (no sim dimension), so this is a real-robot-compatible change to the expert itself, worth keeping in mind for v17b.
   The expert is still weak on this object (≤ 21%), so the thin demos are few and success-selected.
2. **Recovery data:** with v7 driving for 0.3–2.0 s and the expert taking over, 60.2% succeed; 214 clips kept after
   rejecting already-successful takeovers and short clips.
3. **v8 dataset:** 5102 episodes / 493,788 frames = v5 + 96 thin + 83 lower-pinch (only where the normal teacher failed)
   + 214 recovery clips; sampler targets 8% thin and 8% recovery windows.

**Step 20 incident and fix (Claude, 01:30–01:39).** STOP 20 at 01:30:57: `train.sh` runs `fast_rel_stats.py`, whose
GR00T loader asserts that `meta/stats.json` exists, but the q16 dataset builder never creates it. The earlier chains
(`chain_v5.sh`, `chain_v7.sh`) ran `generate_stats` first; `train.sh` omits that line. Nothing was trained or written to
`runs/v8`; Steps 16–19 results were untouched. Fix, without editing any queue file: ran exactly the chain_v5/v7 command
`generate_stats(g1_pickplace_v8)` on CPU (log `output/vla/q16/genstats_v8.log`; v8 `stats.json` has the same keys as v5,
means within 0.012), checked no PAUSE / no `runs/v8` / no `train.log` / GPUs free, and restarted with the documented
command (`tmux new-session -d -s pp_vla_q16 '.venv/bin/python -Bu scripts/vla/q16/runner.py >>output/vla/q16/queue.log 2>&1'`)
at 01:38. Completed stages were skipped; relative stats written; training started 01:38:57 on both A40s, 2.47 s/it,
first loss 0.050, ETA ~03:45, then Step 21 (~2.5 h). Suggest to the developer: add the `generate_stats` line to `train.sh`.
(False alarm checked: `runs/v5` mtime 01:40 is Dec 14, its original save; untouched.)

#### Step 20 · Train a separate v8 on both A40s

`dataset.py` creates `../vla/datasets/g1_pickplace_v8`. Existing v5 parquet and video files are hardlinked and treated as immutable. Never edit a linked file in place. Metadata, new parquet and statistics belong to v8. The base has 4,709 episodes. New successful videos are linked from the raw clips. Validate duration, frame dimensions, arrays, command layout, sequence alignment and valid start counts. Original sampling weights stay unchanged. Target 8% thin and 8% recovery starts by expected weight, capped at four times the native window count for each family. Record actual expected shares in `dataset.json`. A zero weight excludes every start before takeover. Both new families must be nonempty.

`train.sh` uses GR00T's environment after explicitly setting the device list. The flat checkpoint view in `output/vla/q16/v7_base` links to v7 weights, config and its nested processor JSONs for training. No v7 files are rewritten. `train_entry.py` changes the prefix sampler in the two training processes only. The mix is 25% empty, 50% the selected length, 25% uniform over four to six. Supervise the unfrozen suffix, learn from issued commands and retain the corrected history lookup. This is a combined training experiment. A benefit cannot be attributed separately to sampling, additional steps or demos.

3,000 updates from v7, both A40s, global batch 32, LR 1e-5, seed 8 for data, vision tuning enabled, previous colour jitter. No intermediate model exports. Inspect `stats.log`, `train.log`, `gr00t.patch`, `trained.json` and `v8.sha256`. The new export is `../vla/runs/v8`. Existing exports or an incomplete dataset block overwrites. Disk allocation is checked before recording and again before training. No promise of completion if another job consumes shared quota.

<!-- Q16_RESULTS_20 -->

v8 exported after 3,000 updates with configuration A. Verified shard size totals 6,910,499,416 bytes. Checksums are in `v8.sha256`.
Training set contains 5,102 episodes and 493,788 frames. New clips by source {'thin': 96, 'lower': 83, 'recover': 214}. Valid new starts {'thin': 15032, 'recover': 10525}. Expected sampling shares {'thin': 0.07999999999999999, 'recover': 0.08}.

<!-- END_Q16_RESULTS_20 -->

#### Step 21 · Held-out confirmation and hardware readiness

32 batches plus six if Step 16 changed the baseline. Compare v7 and v8 with the same selected controller, two denoising steps and matched noise on 9300–9305. If the selected controller differs from A, repeat raw A with v7 for an independent matched comparison. Primary v8 criterion is more kept placements than selected v7, exact paired p ≤ .05, strict count no lower and falls no higher. Additional checks use four new thin seeds 9600–9603 and clean language pairs on 9700–9701. These are secondary checks. Keep v7 available even if v8 passes. No automatic promotion or robot deployment.

<!-- Q16_RESULTS_21 -->

| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v7test | 170/384 (44.3%) | 135 | 56 | 46 | 78 | 18 | 13 | 3 | 3 |
| v7thin | 36/256 (14.1%) | 31 | 50 | 95 | 59 | 5 | 10 | 1 | 1 |
| v7object | 85/128 (66.4%) | 82 | 21 | 7 | 10 | 4 | 0 | 1 | 1 |
| v7shape | 56/128 (43.8%) | 56 | 8 | 3 | 10 | 4 | 47 | 0 | 0 |
| v7plate | 91/128 (71.1%) | 91 | 1 | 8 | 22 | 6 | 0 | 0 | 0 |
| v8test | 163/384 (42.4%) | 141 | 60 | 43 | 91 | 12 | 13 | 2 | 2 |
| v8thin | 26/256 (10.2%) | 20 | 60 | 96 | 61 | 4 | 7 | 2 | 2 |
| v8object | 75/128 (58.6%) | 75 | 26 | 9 | 16 | 2 | 0 | 0 | 0 |
| v8shape | 57/128 (44.5%) | 56 | 6 | 1 | 9 | 3 | 52 | 0 | 0 |
| v8plate | 80/128 (62.5%) | 80 | 2 | 8 | 32 | 6 | 0 | 0 | 0 |

- v7object 26/64 kept both, 35 chose both.
- v7shape 2/64 kept both, 7 chose both.
- v7plate 33/64 kept both, 40 chose both.
- v8object 18/64 kept both, 33 chose both.
- v8shape 1/64 kept both, 7 chose both.
- v8plate 24/64 kept both, 32 chose both.
- v8test vs v7test -1.82 pp, 50 wins / 57 losses, exact p = 0.5621. Strict 44/38, p = 0.5811.
- Main v8 criterion did not pass. No automatic promotion.
- v8thin vs v7thin -3.91 pp, 14 wins / 24 losses, exact p = 0.1433. Strict 10/21, p = 0.07076.
- v8object vs v7object -7.81 pp, 11 wins / 21 losses, exact p = 0.1102. Strict 13/20, p = 0.2962.
- v8shape vs v7shape +0.78 pp, 10 wins / 9 losses, exact p = 1. Strict 10/10, p = 1.
- v8plate vs v7plate -8.59 pp, 11 wins / 22 losses, exact p = 0.08014. Strict 11/22, p = 0.08014.
Hardware timing pending. No deployment-host trace was supplied. No robot commands were sent.

<!-- END_Q16_RESULTS_21 -->

**Hardware remains pending.** There is no identified deployment computer or connected D435 available to this queue. Never substitute Denver timing for a G1 measurement. First collect a no-motion trace on the intended computer under normal load with command transport disabled. Use `scripts/real/record_d435.py` for camera timestamps and the stationary, moving-object, waist-motion and occlusion recordings. Confirm that clocks are aligned. Include preprocessing and the queue in a batch-one dry run. The camera logger alone does not produce this end-to-end trace. Supply warm requests in `output/vla/q16/hardware.csv` with header `capture,arrival,request,reply,would_send`, seconds on one host clock, at least 100 rows. `timing.py` is read-only. Step 21 also reads the trace if available. Inspect median, p95, p99 and inference overruns for each commitment. A would-send timestamp excludes transport and motor delay. Re-run matched simulation with deployment measurements before interpreting transfer. Before any powered rehearsal verify the runtime monitor, limits, stop path and self-collision coverage with the operator. Physical trials require a separate supervised session. This queue contains no hardware motion code.

**Disk and recovery.** Denver's available quota was initially under 1.3 GB. The complete superseded v6 run was copied to the workstation at `/home/mohammad/pick_place_archive/2026-12-14/v6`, checked against `v6.sha256` twice, and both Denver shards were checked again before removing those two files only. `../vla/runs/v6/ARCHIVED.txt` points to the archive. A temporary allocation of 7.65 GB succeeded after cleanup. Keep v4, v5, v7, v17b, all frozen models and previous results. To restore v6 when space permits, run `cd ~/pick_place_archive/2026-12-14 && sha256sum -c v6.sha256` on the workstation, copy the two verified model shards back into Denver's `~/Mohammad/vla/runs/v6/` and verify their hashes there before use.

To pause before the next batch or stage, create `output/vla/q16/PAUSE`. Active batches and training can finish. Inspect partial results before resuming. Preserve them outside the active tag if a rerun is necessary. A completed .ok job is revalidated within an unfinished stage. Completed stages are skipped. Do not start a second copy or overwrite a partial training directory. When the queue is stopped and the issue has been resolved, remove only the PAUSE marker if present and run from the project on Denver.

```bash
tmux new-session -d -s pp_vla_q16 '.venv/bin/python -Bu scripts/vla/q16/runner.py >>output/vla/q16/queue.log 2>&1'
```


### Earlier VLA record through Step 15

Goal: language-conditioned pick-and-place ("put the red cylinder in the bowl") among several objects, later shelf/drawer.
Original plan before queue authorization. 0 setup + memory test; 1 Isaac multi-object + bowl scene; 2 v17b (copy) as the
demonstrator, pointed at the instructed object by colour thresholding (the sim label of which object is the target is
used only to generate data); 3 GR00T-LeRobot dataset; 4 fine-tune action head on GPU 1; 5 closed-loop Isaac eval vs
v17b + correct object; 6 fix (LoRA on VLM / DAgger); 7 new destinations need new sim experts.
The VLA uses head RGB, encoder readings and the instruction. During asynchronous operation it may also reuse its own previous commands. See the input audit in docs/DESIGN.md.

### THE CURRENT PROBLEM, in plain words (2026-12-14)

**Step 14 started on both GPUs at 15:45.** Fewer denoising steps may let the hand correct its reach
sooner. The open question is whether the faster plan improves task success. See
[the timing results and live test](#vla-step-14).

**Step 13 is complete.** v7 with a frozen action prefix achieved 37.0% on the earlier delay test versus
28.6% for plain asynchronous v5. v5 with the same prefix length already reached 34.9%. The extra
benefit of training remains uncertain. See [the Step 13 report](#vla-step-13).
The following explanation describes the original v5 failure.

**What "thinking time" means.** Every 0.32 s the model gets a camera image + joint angles and answers with a plan for
the next 1.6 s (a 40-step "chunk"). Computing that answer takes about 0.3 s (measured: median 0.29 s per request on an
A40 GPU). Until now our tests paused the simulation during those 0.3 s, so the robot never moved while the model
was thinking. A real robot cannot pause: it keeps moving on the old plan, and the new plan arrives about 0.3-0.4 s late.

```
synchronous test (old):   photo -> [world frozen 0.3 s] -> new plan starts exactly where the photo was taken
real robot (Step 12):     photo -> [robot keeps moving 0.3-0.4 s on the old plan] -> new plan arrives, already late
```

**What goes wrong.** The model was trained only on expert demonstrations recorded without any delay: "photo at time
t -> actions from time t". At run time its actions are executed 0.3-0.4 s after the photo, when the hand is already
somewhere else. Far from the object this hardly matters, but close to the object, where small corrections decide
everything, each correction comes late and overshoots. The arm hovers and wobbles near the object instead of
closing in:
- "never reached the object": 12.5% (frozen test) -> 31% (with delay);
- falls: 0% -> 3-5%;
- success: 55.2% -> 28.6% (192 paired episodes, McNemar z = -5.9, so this is certain, not noise).
The same thing was already visible on 2026-12-13 with v2 (0.28 s delay: 45/50% -> 25/31%).

**What we tried (Step 12) and why it did not help.**
- Blending old and new plan for 0.16 s (31.2%): it smooths the switch, but the new plan itself is still late.
- GR00T's built-in RTC (26.0%): it glues the start of the new plan onto the old one; the plan is still made
  from a 0.3 s old photo, and the model was never trained to continue a given plan prefix.
Neither is significantly better than doing nothing (z = 0.64 and -0.63), so by the user's rule we stopped.

**A second, separate problem: a bug in our training data (found 2026-12-14 07:45).** The model sees two images: now
and 0.8 s ago. For the first 0.8 s of every training episode there is no "0.8 s ago", and GR00T's loader (setting
`allow_padding=false`) then read **a frame from the last 20 frames** instead. At t=0 it read row −20 and
at t=19 it read row −1. This affected 35% of the available v5 windows at the start of recordings.
In evaluation, the earliest available image is repeated. The timing mismatch occurs during approach
in full episodes and at the start of recovery in cropped demonstrations.
v7 trains with `allow_padding=true` so missing history becomes frame zero. Previous weights still reflect earlier training.

**Is any of this a simulator privilege?** No. The delay test makes the simulation *more* like the real robot. The
VLA still sees only the head camera, joint encoders and the instruction; RTC uses only the model's own previous plan.
The data bug is a leak of the future in training, and the fix removes it.

<a id="vla-step-13"></a>
### Step 13 • v7 training and delayed evaluation (2026-12-14)

**Question.** Can the VLA recover its reach when the robot keeps moving during inference? The Step 12
results establish sensitivity to delay. Stale corrections are a plausible explanation for the failures.
We have yet to separate that explanation from the image-history error, grasp difficulty or distribution shift.

**Launch and observation.** Denver tmux `pp_vla_v7` started at 09:53:10 Berlin time. Training started at
09:53:17. At 09:55 the first two logged losses were 0.0283 and 0.0267 with finite gradient norms of 0.226
and 0.240. Both A40s were busy at about 42,000 MiB each. Early speed was 2.3–2.4 s/update. Expected export
around 13:45–13:55 and tests roughly 40–60 minutes later if throughput holds. Estimates only.
The training and evaluation scripts run independently of this chat. No other training follows the tests.

Run the following read-only checks **on Denver** from the project directory. Training progress uses carriage
returns, so the first command shows the useful tail without dumping the entire log.

```bash
cd ~/Mohammad/pick_place
tail -c 2400 ../vla/step13_v7_train.log | tr '\r' '\n' | tail -12
tail -25 ../vla/step13.log
tmux has-session -t =pp_vla_v7
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
ls -lh output/vla/s13_*.json
```

A missing tmux session alone says nothing about success. Check for `TRAIN_EXIT 0`, `REPORT_DONE` and
`EXIT 0` in `../vla/step13.log`. A nonzero exit or missing report needs investigation. The trainer writes
`../vla/runs/v7/` once at the end. There is no intermediate recovery checkpoint. The two-GPU launcher
checks the export index and the saved `g1_prefix_rtc` flag before evaluation. No v4/v5/v6 weights were
removed. A temporary allocation test succeeded at 8 GB. A single export previously used about 6.91 GB.
**Do not run the superseded `chain_v9_full.sh` for this experiment.** It would remove v6 and train a
different recipe.

#### What changed and why

1. **Correct history at the beginning of every recording.** In the fast loader, both selected video rows
   and extracted observations now use `max(0,t−20)` and `t`. Negative indexing used to wrap through the
   last 20 frames, exposing future images in 93,088 of 265,456 unweighted windows. The actual fraction
   under phase weighting can differ. This also applies to the start of cropped takeover clips.
2. **Train for a moving robot.** At 25 Hz, the controller has about eight commands queued while a new
   plan is computed. Teach the model to continue those commands. A shifted target starting at t+8 and
   the existing elapsed-index skip of 8 would together select t+16. We keep the 40-step time origin at t.
   The first command eligible for use after eight ticks is index 8. At nine or ten ticks it is index 9 or 10.
   The first query uses no prior plan and the initial pose is held while waiting.
3. **Training objective.** For each example independently, sample an empty prefix with 25% probability,
   eight steps with 50%, or a uniform integer from 6 to 12 with 25% (also includes eight). The prefix
   consists of recorded commanded actions used to simulate the queue. Supply these clean to the action
   encoder and mask them out of both the numerator and denominator of the flow loss. The remaining
   actions use normal flow noise and the existing valid-dimension mask. The action encoder receives
   time 1000 on clean tokens and the sampled flow time on the rest. The transformer retains its global
   time. No additional learned parameters. This is a local adaptation of
   [Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964).
   Step 12 used inference-only conditioning. See also [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339).
4. **Inference.** The existing bridge shifts its own previous absolute plan to the observation tick and
   normalizes it relative to the latest encoder state using the training processor. With `--vla_rtc 0 3`,
   frozen steps = 8, extra overlap = 0. The ramp has no effect. Only the eight frozen rows are copied.
   A v7 checkpoint tags these as clean at every denoising step. Uncommitted rows start as noise.
   Prefix length is set before sampling jitter. The controller cannot know how long a future request
   will take. The actual delay still determines which new action it uses. The old plan contains proposed
   targets before rate limiting, so mismatch with the physical motion remains possible.
5. **Sampling.** Use the prepared phase weights computed offline from recorded hand commands.
   The approximate window mix is 25.5% approach, 30.7% grasp, 23.3% transport, 10.3% place and 10.2%
   post. Phase never enters inference. The log confirms 4,709 episodes and 265,490 sampled windows
   per shard schedule. Sampling with replacement can repeat windows.
6. **Sim-to-real boundary.** Only head RGB, encoder readings and derived wrist FK, instruction and the
   model's own plan are available at execution. The demonstration prefix is a training surrogate for queued
   commands. It contains no later images or later sensor readings. No expert query, target index, true pose,
   simulator contact, success time, realized future jitter or phase label is fed to the controller.
   The complete signal inventory is in [DESIGN.md](docs/DESIGN.md). No robot motion was requested.

#### Recipe, code and tests

- Entry point [train_v7.sh](scripts/vla/train_v7.sh). Start from `~/Mohammad/vla/runs/v5/checkpoint-4000`
  with a fresh optimizer and cosine schedule, LR 3e−5, 5% warmup, 6,000 updates × 32 samples, two GPUs,
  visual encoder tuned, eight loader workers. Dataset `g1_pickplace_v5`, seed 7, fixed history and
  `GR00T_PHASE_WEIGHTS` pointing to its `meta/phase_weights.json`. Training flag `GR00T_G1_PREFIX=1`.
  The log records checksums, upstream revision and the full local GR00T code diff in `../vla/step13_gr00t.patch`.
- Denver clone `~/Mohammad/vla/Isaac-GR00T/gr00t/`. Changes in `experiment/experiment.py` enable the
  prefix model flag and single export. `model/gr00t_n1d7/gr00t_n1d7.py` contains the objective and inference
  tag. `model/modules/embodiment_conditioned_mlp.py` accepts per-token times. Existing checkpoints without
  the flag retain the original scalar-time path. Use this patched clone for inference.
- [check_prefix.py](scripts/vla/check_prefix.py) passed at launch. CPU checks cover the real fast loader's
  frame selection and extraction on a numbered test episode, unshifted actions, prefix masks and time tags,
  encoder gradients, HF config round-trip, and four denoising steps with a small stand-in transformer.
  The actual closed-loop model is tested after export. To repeat the CPU checks on Denver, run
  `(source ~/Mohammad/vla/env.sh && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/check_prefix.py)`.
- Baseline verification from the saved Step 12 files reproduced 55/192 v5 async and 29 vs 34 discordant
  episodes for its old RTC setting versus async. This is a check of the report code.
- At 09:57 the run had reached 83/6,000 with a logged loss of 0.0274 at step 80, about 2.32 s per step.
  The new loss excludes the committed actions, so compare models by closed-loop performance.
  A temporary isolated dry run of the 12-batch evaluation using a mock runner and old data passed.
  It verified one-time note publication, preservation of unrelated text, refusal to overwrite existing
  run files and rejection of missing batches. No mock results were saved to the project.

#### Evaluation and decision set before results

[eval_v7.sh](scripts/vla/eval_v7.sh) schedules 12 new Isaac batches across two GPUs. Each condition
uses 64 environments per seed, seeds 8000–8002, clean camera, hand rate limit, execution horizon 8.
Success is evaluated at 12 s. Delay is 320 ms plus a discrete 0, 40 or 80 ms per request after startup.
The controller simulates a moving robot during that interval. This is a latency model based on earlier
batch-one timings. Full D435 capture-to-command timing and jitter still need hardware measurement.

| Condition | Files under output/vla | Purpose |
|---|---|---|
| v5 async | `dl_async_s*.json` | Historical reference, 55/192 (28.6%) |
| v7 prefix | `s13_v7prefix_s*.json` | Primary delayed test with eight frozen actions |
| v7 async | `s13_v7async_s*.json` | Same v7 weights without prior commands |
| v5 prefix | `s13_v5prefix_s*.json` | Same no-ramp settings on v5, separate from Step 12's eight extra ramp steps |
| v7 sync | `s13_v7sync_s*.json` | Diagnostic zero-delay score, compare against 106/192 for v5 |

Primary comparison is v7 prefix versus v5 async on the same scenes. Use the existing paired criterion
`z = (wins − losses) / sqrt(wins + losses) >= 1.96`. Also report exact two-sided McNemar p, falls, misses
and lost placements. A win warrants further validation on new seeds with noisy sensors and repeated
action draws. It is insufficient for automatic promotion. These are reused scenes and the model samples
fresh action noise. There is one training run and several changes together. An improvement alone cannot
identify which training change caused it. If the criterion fails, stop and inspect the controls before
further training. In particular, test reduced inference time if all delayed variants still fail.

The runner logs batch names in `../vla/step13.log`, simulator logs in `output/vla/run_s13_*.log`, and
bridge output in `../vla/bridge_561{7,8}.log`. [report_v7.py](scripts/vla/report_v7.py) checks every
seed, episode count, layout, instruction and timing condition. It writes `output/vla/step13_report.md`
and replaces the pending marker below on success. Recompute read-only with
`.venv/bin/python scripts/vla/report_v7.py` on Denver. Partial batches do not qualify as results.

#### Step 13 measured results

| Condition | End | Ever | Lost | Falls | Missed reach | Reached only | Lifted only | Wrong first |
|---|---|---|---|---|---|---|---|---|
| v5 async | 55/192 (28.6%) | 61 | 6 | 6 | 60 | 29 | 32 | 6 |
| v7 prefix | 71/192 (37.0%) | 79 | 8 | 3 | 50 | 17 | 39 | 4 |
| v7 async | 61/192 (31.8%) | 68 | 7 | 5 | 47 | 30 | 40 | 2 |
| v5 prefix | 67/192 (34.9%) | 74 | 7 | 5 | 46 | 33 | 33 | 1 |
| v7 sync | 95/192 (49.5%) | 105 | 10 | 1 | 20 | 24 | 40 | 2 |

Falls include every stage. The last four columns count mutually exclusive failures among episodes that never succeeded and did not fall.

- v7 prefix vs v5 async had 32 wins and 16 losses on discordant episodes (+8.3 points, z = 2.31, exact two-sided p = 0.0293).
- v7 prefix vs v7 async had 32 wins and 22 losses on discordant episodes (+5.2 points, z = 1.36, exact two-sided p = 0.2203).
- v7 prefix vs v5 prefix had 31 wins and 27 losses on discordant episodes (+2.1 points, z = 0.53, exact two-sided p = 0.694).
- v7 prefix vs v7 sync had 19 wins and 43 losses on discordant episodes (-12.5 points, z = -3.05, exact two-sided p = 0.003156).

The primary delayed comparison **passed** the Step 13 improvement criterion. The other comparisons are diagnostic. No automatic promotion or subsequent training.

Generated from the 15 validated result files on 2026-12-14T14:30+01:00.

#### Step 13 independent check and reading (2026-12-14 14:45, recomputed from the 24 JSON files)
All numbers above reproduced exactly (same episodes, instructions matched row by row). Extra splits and controls:

| Condition (192 clean eps, seeds 8000-8002) | Success | Block | Cylinder |
|---|---|---|---|
| v5 sync (no delay, Step 10) | 55.2% | 68.0 | 42.1 |
| v7 sync (no delay) | 49.5% | 63.9 | 34.7 |
| v5 async (delay, Step 12) | 28.6% | 35.1 | 22.1 |
| v5 async + blend (Step 12) | 31.2% | 36.1 | 26.3 |
| v5 + RTC frozen 8 + 8 ramp steps (Step 12) | 26.0% | 34.0 | 17.9 |
| v5 + frozen prefix 8, no ramp (Step 13) | 34.9% | 41.2 | 28.4 |
| v7 async (no prefix) | 31.8% | 42.3 | 21.1 |
| **v7 + frozen prefix 8 (primary)** | **37.0%** | 44.3 | 29.5 |

Paired McNemar (wins vs losses, z, exact p):
- v7 prefix vs v5 async: 32 vs 16, z = 2.31, p = 0.029 -> **pre-set criterion passed** (only test that was decisive).
- v5 prefix vs v5 async: 37 vs 25, z = 1.52, p = 0.16 (inference-side prefix alone, on the old model).
- v7 prefix vs v5 prefix: 31 vs 27, z = 0.53, p = 0.69 (v7's training on top of the same inference).
- v7 async vs v5 async: 29 vs 23, z = 0.83, p = 0.49 (training changes without prefix).
- v7 prefix vs v7 async: 32 vs 22, z = 1.36, p = 0.22 (prefix on the trained model).
- v7 sync vs v5 sync: 28 vs 39, z = -1.34, p = 0.22 (no-delay performance, lower, n.s.).
- v5 prefix vs Step 12 RTC (8 ramp steps): 39 vs 22, z = 2.18, p = 0.040.
- v7 prefix vs v5 blend (best Step 12 condition): 39 vs 28, z = 1.34, p = 0.22.

**Reading.**
1. Under realistic delay v7 + prefix is the best configuration measured so far (37.0%) and beats the
   realistic baseline significantly, with nothing from the simulator at execution (camera, encoders,
   instruction, own previous commands). By the user's rule this counts as an improvement.
2. The gain is not clearly due to v7's training. Each piece alone is below significance, and v5 with the same
   frozen-prefix inference reaches 34.9%. The honest summary is "frozen-prefix conditioning helps (~+6-8
   points); the training changes add at most a few points, not measurable with 192 episodes".
3. Correction to Step 12: there I concluded "RTC does not help". That was true only for the setting I tried
   (8 frozen + 8 ramp steps, 26.0%). Frozen-only conditioning on the same v5 gives 34.9% (z = 2.18 vs that
   setting). The ramp region hurt.
4. Without delay v7 is 5.7 points below v5 (n.s.). Cylinders lost most (42.1 -> 34.7). Possible causes:
   phase reweighting (post/place down-weighted), 25% of training with a clean prefix, or run-to-run noise.
   Not established.
5. Delay still costs a lot: v7 37.0% with delay vs 49.5% without (z = -3.05). The main remaining failure is
   still "never reached" (50/192 with prefix vs 20/192 sync).
6. Limits: one training run, three changes together; the same three clean seeds as Steps 10-12 (scenes reused
   for model choice); no sensor noise; one rollout per scene; Isaac runs are not bit-repeatable; jitter model
   is simulated, not measured on hardware.

**Open (nothing started; user decides):** confirm v7 prefix vs v5 prefix on fresh seeds (9000+) with sensor
noise and more episodes; ablate the training changes (history fix alone vs + phase weights vs + prefix);
investigate the synchronous drop on cylinders; lower inference latency (fewer denoising steps) to shrink the
remaining 12.5-point delay cost.

#### Reviewer's opinion on Step 13 (2026-12-14 ~15:00) and my response (Claude, 15:10)
**Reviewer, in short:** successful experiment, continue in this direction; execution matters a lot.
- Effects averaged over the 2x2 (v5/v7 x prefix/no prefix), paired bootstrap: prefix inference +5.7 pp (95% CI
  +0.3 to +11.2), v7 training +2.6 pp (CI -2.6 to +7.8). Agrees the evidence favours prefix inference; disagrees
  with my "training adds at most a few points": no upper bound that small is established.
- v7 prefix also differs from v5 prefix by the clean-timestep tag (v7 tags prefix tokens as clean, v5 cannot).
- Synchronous cylinders: v5 and v7 both placed 41/95 at least once; v7 then lost 8 (v5: 1). The whole cylinder
  regression is "placed, then lost". Post-placement windows were down-weighted 27.5% -> 10.2% by the phase sampler:
  plausible cause, not established. Inspect the 8 episodes first (7 of 8 without a recorded drop).
- Remaining delay cost is in the approach: never reached 20 (sync) vs 50 (delayed + prefix); the other stages
  are similar.
- Proposed order: (1) latency: 4/3/2/1 denoising steps, measured batch-1 latency, prefix length matched;
  (2) inspect the 8 lost cylinders; (3) fresh seeds 9000+, 384 eps, noise: v5 prefix, v7 prefix, best fast setting;
  (4) training ablations A history fix / B + phase / C + prefix, same start and budget; (5) more delay-aware
  training. No v8 yet. Later: hierarchical VLA (semantics) + fast controller (motion), robot-observable interface.

**My response.**
1. Agree with the reading and accept the correction: "training benefit unproven, CI -2.6 to +7.8", not "at
   most a few points". The clean-timestep difference is a fair point (it is part of v7's method).
2. Cylinder finding verified from the JSON files (sync: placed-ever 41 / 41, lost 1 / 8, 1 of the 8 with a drop).
   Two cautions: blocks lost ground too in sync, but by fewer placements (69 -> 64), not losses; and under delay
   the cylinder pattern reverses (v7 prefix lost 3 vs v5 prefix lost 6, 4 of them with drops). With 8 vs 1 events
   this may partly be noise. Inspecting the videos / per-step traces of the 8 episodes is cheap: agreed.
3. Latency first: agreed, with one addition. Measure where the 0.29 s goes before sweeping denoising steps: the
   VLM backbone (Qwen3-VL, two 456x256 frames) runs once per query, the 1.1 B DiT runs once per denoising step.
   If the backbone dominates, 4 -> 2 steps saves little and other levers matter more (torch.compile / CUDA graphs,
   bf16 everywhere, fewer image tokens; the last needs retraining). Also: the robot's own compute will differ from
   an A40, so the latency to train and test for must eventually be measured on the deployment hardware.
4. Fresh-seed validation: agreed. I would add the RL expert under the same 0.32 s observation delay as a reference
   (how delay-sensitive is the task itself; cheap, no bridge needed).
5. Ablations A/B/C: agreed in principle; cost about 3 x 4 h on both A40s, and the quota (~1-2 GB free) requires
   deleting models first (v6 = v5 is the candidate; ask the user).
6. Hierarchy: I would rate it higher than "later". The frozen expert v17b already uses only robot-observable
   inputs (camera colour thresholding + encoders) once it is told the target and plate colours. A VLA/VLM that
   outputs only that choice (from image + instruction) and lets v17b move would run the motion loop at 50 Hz with
   no 0.3 s model delay, and the expert reaches 66% where the VLA reaches 37% under delay. Limits: only the
   objects / plates the expert knows (drawers / shelves need new experts in either approach), and it is no longer
   end-to-end. A cheap first test: accuracy of the target choice alone.
The user authorized the next step on both GPUs. The following experiment tests inference speed before
spending more training or disk budget.

<a id="vla-step-14"></a>
### Step 14 • v7 inference latency and denoising sweep (2026-12-14)

**Status at 15:46 Berlin.** Both dedicated batch-one profiles finished. The two-GPU Isaac run started
at 15:45:16 in Denver tmux `pp_vla_step14`. GPU 0 started the four-step reference on seed 8000 and
GPU 1 started the two-step candidate on the same scenes. Both bridges completed repeated 64-environment
queries. Expect about 65–85 minutes total based on the previous batches, subject to rendering and shared
machine load. The scripts continue independently of the chat. The final validated table will appear
under this section. This step covers the inference experiment only. No model promotion, training, weight
deletion, expert modification or physical robot commands are scheduled.

#### What we measured first

The earlier 0.29 s estimate included a different runtime context. To isolate model speed we ran v7
simultaneously on both A40s, one independent batch-one bridge per GPU, without Isaac sharing either GPU.
The client sends two previously recorded RGB frames, encoder positions, the joint layout, instruction
and the bridge's own previous plan over localhost. It uses five v2full recordings for representative
inputs. The timing excludes reading videos, camera capture, robot networking and actuation. It includes
client serialization, IPC, preprocessing, FK, model inference, decoding and receiving the answer.
It is an A40 timing experiment. The robot's actual compute and camera-to-actuator timings remain unknown.

| Denoising steps | Median request ms | p95 ms | Backbone ms | Action head ms | DiT inside head ms | Frozen ticks for Isaac |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 210.9 | 263.4 | 56.5 | 92.1 | 86.4 | 6 |
| 3 | 197.9 | 233.5 | 54.6 | 71.1 | 66.6 | 5 |
| 2 | 163.1 | 177.4 | 55.0 | 49.3 | 45.3 | 4 |
| 1 | 139.1 | 144.0 | 61.5 | 27.6 | 24.6 | 4 |

- Each row pools 60 warm uninstrumented TCP round trips (30 per GPU). GPU 0 ran 4/3/2/1 then 1/2/3/4,
  GPU 1 in reverse order. Five initial warmups and one per group were excluded. First queries took
  1.17 and 1.11 s. Warm up before timing. The timing client uses eight frozen steps and no ramp across
  all model variants. The simulation adjusts that planned length according to the measured distribution.
- A separate 16 requests per setting (eight per GPU) measured the GPU stream intervals with CUDA events.
  The DiT time sums all denoising passes and is included in the head time. The profiler verifies the
  actual number of DiT calls. These medians come from separate samples and need not add to the wall time.
  The gap also contains CPU work and transfers. We have not assigned it all to any one component.
- Four to two steps saves 47.8 ms at the median (about 23%). The action head is a material part of the
  budget. The two-step wall time still includes the backbone and substantial work outside the denoiser.
  One step is faster but its actions may be worse. A second lever would be profiling image preparation
  and data movement before changing the vision model.
- The shorter measurement than Step 12 may reflect different hardware load, software path or inputs.
  Comparing new absolute success directly to 37.0% would confound this timing change with any benefit
  of reducing denoising. The new four-step reference is essential.

#### Closed-loop design fixed before outcomes

Use the same v7 export for every run. Only the in-memory action head step count changes, with timing and
prefix length matched to each setting. Six conditions × seeds 8000/8001/8002 × 64 clean environments =
1,152 trials over 192 repeated layouts. Each trial lasts 12 s. Keep the 40-action plan, execution horizon 8,
hand and arm rate limits, no blending, frozen prefix only, and the zero-delay initial query while standing
still. The maximum query cadence is unchanged. Earlier arrival can correct motion sooner even at this cadence.

| GPU | Order | Interpretation |
|---|---|---|
| 0 | d4, d1, stress2 | Measured four steps, measured one step, two steps under extra load |
| 1 | d2, d3, stress4 | Measured two steps, measured three steps, original four-step timing under extra load |

- For d4/d3/d2/d1, round each raw duration **up** to the next tick at 25 Hz. Draw from the sorted pooled
  samples with replacement for each request after startup. Counts by latency in ticks are d4 {6:49, 7:9,
  9:2}, d3 {5:30, 6:27, 7:2, 8:1}, d2 {4:6, 5:52, 6:2}, d1 {4:60}. Each request is shared across the batch.
  Set the frozen length once to the minimum observed ticks for that condition. This guarantees the controller
  never consumes a frozen row from a new plan. It cannot see future jitter. The controller still skips
  elapsed actions. Four- and five-tick prefixes are shorter than the nonempty 6–12 used in v7 training.
- The stress comparison holds on to the old 320/360/400 ms distribution at four steps. For two steps
  subtract one tick (the measured 47.8 ms median saving rounded down), giving 280/320/360 ms. This is a
  sensitivity check assuming the speedup persists under load. It is not a measurement of robot timing.
- The seed for action draws resets to 140000, 140001 or 140002 per bridge connection, paired across
  settings. The independent jitter stream uses seed + 31. Match draws by query number. Different delays
  can change the number and timing of queries. PhysX is not bit-repeatable. We reuse development scenes
  to screen variants. Fresh seeds 9000+ remain untouched for confirmation with sensor noise.
- **Primary decision** is end success d2 vs d4, paired on the same 192 scenes using the existing
  criterion z = (wins − losses) / sqrt(wins + losses) ≥ 1.96. Also report exact two-sided McNemar p.
  The 1- and 3-step comparisons and stress comparison are diagnostic. Check reach failures, falls,
  unintended displacement and target changes before considering any candidate. No automatic promotion.
- The bridge receives only robot-available data. Sampling seeds are local experimental controls.
  No geometry, contacts, scores, phase labels or realized future delays enter the actor. The only new
  command metric uses changes in the controller's own rate-limited arm, waist and hand joint targets.
  Delay samples drive the external evaluator. The frozen v17b expert does not control these episodes.

#### Runbook and artifacts

On Denver, from `~/Mohammad/pick_place`, inspect progress with these commands.

```bash
cd ~/Mohammad/pick_place
tmux has-session -t =pp_vla_step14
tail -20 output/vla/step14/run.log
ls output/vla/step14/*_s800?.json
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
```

- [profile_v7.py](scripts/vla/profile_v7.py) and [gr00t_bridge_server.py](scripts/vla/gr00t_bridge_server.py)
  implement profiling. The original bridge behaviour remains the default. For reproduction on a free
  machine, source `~/Mohammad/vla/env.sh`, set `CUDA_VISIBLE_DEVICES` to the GPU number, then run
  `uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/profile_v7.py GPU_NUMBER` on each GPU.
  Preserve the previous output directory before a new experiment. Profiles and server logs live in
  `output/vla/step14/profile{0,1}.json`, `profile{0,1}.log` and `profiler_bridge{0,1}.log`.
- [timing_v7.py](scripts/vla/timing_v7.py) builds the six timing JSONs.
  [eval_step14.sh](scripts/vla/eval_step14.sh) runs both workers and logs checksums.
  [isaac_vla_scene.py](scripts/vla/isaac_vla_scene.py) accepts optional `--vla_delay_samples`.
  Logs are `bridge_<setting>_s<seed>.log` and `isaac_<setting>_s<seed>.log`. The latter outputs
  `<setting>_s<seed>.json` with the sampled delays and per-episode outcomes. Batch-64 wall time
  is only test throughput. Never use it to configure batch-one latency.
- After all 18 batches, [report_step14.py](scripts/vla/report_step14.py) checks model settings,
  scene identity, timing draws, episode counts and scores before writing `output/vla/step14/report.md`
  and filling the pending marker here. Look for `REPORT_DONE` and `EXIT 0` in `run.log`.
  A failed or partial batch does not count. To recompute read-only after completion, run
  `.venv/bin/python scripts/vla/report_step14.py`. A retry of the launcher reuses nonempty JSONs.
  Inspect failures before retrying and keep this experiment separate from new settings.
- At 15:48 both live servers had completed at least nine 64-environment requests using the intended
  2- and 4-step heads and policy seed 140000. An isolated test of the reporter with 18 temporary
  fixtures passed. It checked the delay draws and matched layouts, preserved unrelated note text,
  prevented duplicate publication and rejected a missing batch. Those fixtures were discarded.

#### Step 14 measured closed-loop results

| Setting | End | Ever | Falls | Missed reach | Reached only | Lifted only | Wrong first | Success without other displacement | Mean delay ms | Δ command rad |
|---|---|---|---|---|---|---|---|---|---|---|
| d4 | 79/192 (41.1%) | 91 | 3 | 26 | 23 | 42 | 7 | 72 | 250.9 | 0.0530 |
| d3 | 85/192 (44.3%) | 92 | 1 | 35 | 25 | 34 | 5 | 71 | 224.9 | 0.0530 |
| d2 | 103/192 (53.6%) | 110 | 3 | 29 | 19 | 25 | 6 | 83 | 197.1 | 0.0530 |
| d1 | 90/192 (46.9%) | 98 | 1 | 44 | 20 | 27 | 2 | 76 | 160.0 | 0.0530 |
| stress4 | 72/192 (37.5%) | 82 | 4 | 39 | 25 | 37 | 5 | 62 | 364.3 | 0.0530 |
| stress2 | 79/192 (41.1%) | 89 | 3 | 41 | 25 | 28 | 6 | 69 | 325.1 | 0.0530 |

Delay is the mean simulated reply age after startup. Δ command is the mean of three seed-level 95th percentiles of the largest rate-limited joint target change per 20 ms tick. Other displacement means a distractor ended more than 3 cm from its start.

- d2 versus d4 had 40 wins and 16 losses, +12.5 points, paired z = 3.21, exact two-sided p = 0.001842.
- d3 versus d4 had 27 wins and 21 losses, +3.1 points, paired z = 0.87, exact two-sided p = 0.4709.
- d1 versus d4 had 40 wins and 29 losses, +5.7 points, paired z = 1.32, exact two-sided p = 0.2284.
- stress2 versus stress4 had 28 wins and 21 losses, +3.6 points, paired z = 1.00, exact two-sided p = 0.3916.

The primary d2 versus d4 comparison **passed** the improvement criterion. The other comparisons are diagnostic. No automatic promotion or training.

Validated 18 batches on 2026-12-14T17:01+01:00.

#### Step 14 independent check and reading (Claude, 2026-12-14 17:10, recomputed from the 18 JSON files)
All report numbers reproduced (scenes and instructions matched row by row). Extra splits and comparisons:

| Setting | Mean delay | Success | Block | Cylinder |
|---|---|---|---|---|
| d4 (4 steps, measured) | 251 ms | 41.1% | 51.5 | 30.5 |
| d3 | 225 ms | 44.3% | 59.8 | 28.4 |
| **d2 (2 steps, measured)** | **197 ms** | **53.6%** | **62.9** | **44.2** |
| d1 | 160 ms | 46.9% | 57.7 | 35.8 |
| stress4 (4 steps, old timing) | 364 ms | 37.5% | 44.3 | 30.5 |
| stress2 (2 steps, old timing) | 325 ms | 41.1% | 51.5 | 30.5 |

Paired McNemar: d2 vs d4 40 / 16, z = 3.21, p = 0.0018; d2 vs d3 31 / 13, z = 2.71, p = 0.0096; d2 vs d1 36 / 23,
z = 1.69, p = 0.12; d2 vs stress2 35 / 11, z = 3.54, p = 0.0005; d4 vs stress4 28 / 21, z = 1.00; stress2 vs stress4
28 / 21, z = 1.00.

**Reading.**
1. Pre-set criterion passed clearly (p = 0.0018 < 0.05 / 4 for the four planned comparisons). Under the user's rule
   this is an improvement. 53.6% under simulated A40 latency is the best realistic-timing result so far and about
   equal to v5 without any delay (55.2%). No simulator information at execution; no retraining.
2. stress4 (37.5%) reproduces Step 13's v7 + prefix (37.0%) at the same timing: a useful consistency check.
3. The 2-step gain depends on the delay. At ~200 ms it is +12.5 points; at the old 325-364 ms it is +3.6 (n.s.).
   The same 2-step model loses 12.5 points when its delay goes from 197 to 325 ms (z = 3.54), while 4 steps loses
   only 3.6 between 251 and 364 ms. So "fewer steps" is not simply "smoother actions"; d2 looks like a sweet spot
   between delay and plan quality (1 step: faster, but more missed reaches, 44 vs 29).
4. The gain is in grasping and placing more than in reaching: "lifted, not placed" 25 vs 42, cylinders 44.2 vs
   30.5%; "never reached" is similar (29 vs 26).
5. d2 stands out against all neighbours (d1, d3, d4, stress2), so a lucky draw is possible even with matched
   seeds (Isaac is not bit-repeatable). The command-change metric (0.0530 rad for every setting) is saturated by
   the rate limiter and says nothing.
6. Limits: dev seeds 8000-8002 reused again; clean sensors; one rollout per scene; latency measured on an idle A40
   (Step 12 measured 290-310 ms with Isaac on the same GPU), the robot's compute is unknown. CORRECTED (reviewer):
   41-54% is the simulated range across the tested delays, not a prediction for the physical robot.

**Next (nothing started; user decides):** confirm d2 vs d4 (and v5 + prefix) on fresh seeds 9000+ with sensor
noise and 384 episodes; then measure latency on the deployment compute; only then any training ablation.

**Reviewer on Step 14 (17:05):** agrees it is a meaningful improvement; +13 / +5 / +6 successes on seeds 8000 /
8001 / 8002 (consistent). Corrections: "41-54%" is a simulated range across the tested delays, not a prediction for
the physical robot (camera, calibration, actuators, friction, grasping can move it outside). Strict metric (success
and no other object moved > 3 cm): 37.5% vs 43.2%, p = 0.144, inconclusive; report both metrics from now on.
Recommends Step 15 below, plus a diagnostic that separates plan quality from delay.

### Step 15 (2026-12-14 17:05-): fresh-seed confirmation under noise (started after the reviewer's recommendation)
`scripts/vla/eval_step15.sh` (tmux `pp_vla_step15`), report `scripts/vla/report_step15.py` ->
`output/vla/step15/report.md`. Same mechanisms as Step 14 (measured delay samples, frozen prefix only, `--vla_rtc 0 3`,
action seed per connection 150000 + seed - 9000, matched across conditions). Seeds 9000-9005 (never used), 64 envs
each = 384 episodes per condition, `--noise --vla_img_noise` (corrected sensor RNG and camera lag), exec_h 8, hand
rate limit. Conditions: v7d2 (v7, 2 steps, 2-step timing), v7d4 (v7, 4 steps, 4-step timing), v5pre (v5, 4 steps,
4-step timing), v7d2at4 (v7, 2 steps with the 4-step timing and prefix length: plan quality at equal delay).
GPU 0: v7d2 then v5pre; GPU 1: v7d4 then v7d2at4 (the primary pair finishes first, ~18:00).
**Criterion fixed before results:** primary v7d2 vs v7d4, paired success, z >= 1.96 (also report exact p and the
strict metric). v7d2at4 vs v7d4 tells whether 2-step plans are better at the same delay; v7d2 vs v7d2at4 tells how
much the shorter delay adds. Nothing is chained after the report (user rule).

#### Step 15 primary result (2026-12-14 17:58, computed from the 12 JSON files; layouts / instructions matched)
| v7, seeds 9000-9005, noise on, 384 eps | Success | Strict (no other object moved > 3 cm) | Placed, then lost | Fell | Wrong object first | Lifted, not placed | Reached, not lifted | Not reached | Block | Cylinder |
|---|---|---|---|---|---|---|---|---|---|---|
| **2 steps (~200 ms delay)** | **166 (43.2%)** | **139 (36.2%)** | 21 | 4 | 11 | 77 | 48 | 57 | 51.6% | 34.9% |
| 4 steps (~250 ms delay) | 138 (35.9%) | 113 (29.4%) | 23 | 6 | 16 | 80 | 49 | 72 | 43.8% | 28.1% |
(Failure columns CORRECTED 19:40: the first version overlapped and mixed wrong-object episodes into other columns;
now mutually exclusive in the evaluator's order, summing to 384. Falls: 4 vs 6 counted over all episodes.)

- Success: 75 wins / 47 losses, z = 2.54, exact p = 0.014 -> **pre-set criterion passed on fresh seeds with noise**.
- Strict metric: 62 / 36, z = 2.63, p = 0.011 (in Step 14 it was inconclusive; now significant too).
- Per seed (successes, 2 vs 4 steps): 30/26, 21/21, 27/26, 29/21, 29/25, 30/19: never worse.
- Effect +7.3 points (Step 14 on dev seeds, clean: +12.5). Noise lowers both (Step 14 clean: 53.6 / 41.1%).
- Unlike Step 14, here the gain is mostly in reaching (not reached 57 vs 72, corrected counts) and both shapes improve.
- Limits: simulated latency (A40 measurements, not robot compute); one rollout per scene; the rest of the step
  (v5 prefix, 2 steps at the 4-step delay) still running.

#### Step 15 full result (2026-12-14 18:49; all 24 batches, `output/vla/step15/report.md`)
| Condition (seeds 9000-9005, noise on, 384 eps) | Success | Strict | Placed, then lost | Fell | Wrong object first | Lifted, not placed | Reached, not lifted | Not reached | Block | Cylinder |
|---|---|---|---|---|---|---|---|---|---|---|
| **v7, 2 steps, ~200 ms (prefix 4)** | **43.2%** | **36.2%** | 21 | 4 | 11 | 77 | 48 | 57 | 51.6% | 34.9% |
| v7, 2 steps, at the 4-step delay (~250 ms, prefix 6) | 39.3% | 33.3% | 23 | 6 | 10 | 75 | 54 | 65 | 47.4% | 31.2% |
| v7, 4 steps, ~250 ms (prefix 6) | 35.9% | 29.4% | 23 | 6 | 16 | 80 | 49 | 72 | 43.8% | 28.1% |
| v5, 4 steps, same inference, ~250 ms (prefix 6) | 32.8% | 26.8% | 22 | 7 | 16 | 93 | 48 | 72 | 42.7% | 22.9% |
(Failure columns CORRECTED 19:40, mutually exclusive, evaluator order; `report_step15.py` fixed and re-run.)

Paired McNemar (success; strict in brackets):
- v7 2 steps vs v7 4 steps: 75 / 47, z = 2.54, p = 0.014 (z = 2.63, p = 0.011) -> **primary passed**.
- v7 2 steps vs v5: 77 / 37, z = 3.75, p = 0.0002 (z = 3.79, p = 0.0002).
- v7 4 steps vs v5 (v7's training alone): 66 / 54, z = 1.10, p = 0.32 (z = 1.01).
- v7 2 steps at 200 ms vs at 250 ms (delay alone): 59 / 44, z = 1.48, p = 0.17.
- v7 2 steps vs 4 steps at the same 250 ms (plan quality alone): 56 / 43, z = 1.31, p = 0.23 (strict z = 1.71).

**Reading.**
1. Confirmed on unseen scenes with realistic sensor and camera noise: v7 + 2 denoising steps + frozen prefix is the
   best configuration (43.2% success, 36.2% strict) and beats every alternative tested. It is the candidate inference
   baseline. No simulator information at execution; no new training was needed.
2. ~~The +7.3-point gain splits about evenly between shorter delay and better plans.~~ CORRECTED (reviewer, 19:30):
   only "2-step plans vs 4-step plans at equal delay and equal prefix (6)" is a clean comparison (+3.4, n.s.). The
   other half changes delay AND prefix length (6 -> 4) together, so it cannot be called a pure delay effect. The
   split is a hypothesis, not a measurement.
3. v7's training adds +3.1 over v5 at the same inference (n.s.), consistent with Step 13 (+2.1). Fewer "lifted, not
   placed" (85 vs 98) and better cylinders (28.1 vs 22.9%) point the same way, but the training benefit remains
   unproven on its own.
4. ~~Noise costs about 10 points.~~ CORRECTED (reviewer, 19:30): Step 14 (53.6%) and Step 15 (43.2%) differ in both
   scenes (seeds 8000-8002 vs 9000-9005) and noise; the noise cost is unknown until the same fresh seeds are run
   clean. Main failures (corrected, exclusive): lifted not placed 77, not reached 57, reached not lifted 48, placed
   then lost 21, wrong object first 11; the expert's pooled 66% (different protocol) is still far ahead.
5. Limits: latency from A40 measurements (the robot's compute is unknown); one rollout per scene; simulation only.

**Possible next steps (nothing started; user decides):** (a) measure latency on the deployment computer (decides
which timing is real); (b) training ablations to find out whether any training change helps (history fix alone /
+ phase weights / + prefix); (c) DAgger round 2 with the new inference (record what the VLA saw, expert takes over)
aimed at reaching and placing; (d) the hierarchical VLA-selects / expert-moves test (target-choice accuracy first).

#### Reviewer findings on Step 15 (2026-12-14 19:30) — each verified by Claude (19:40) and my position
(Paper discussion left out on the user's request: "forget the paper, focus on the findings".)

1. **Adopt v7 + 2 denoising steps as the experimental baseline.** Reproduced: +7.3 points, p = 0.014, CI about
   +1.7 to +12.9, better or tied on every seed, strict metric significant too. 43.2% is still a prototype.
   **Agree.** Adopted.
2. **"Noise costs about 10 points" is not established** (scenes and noise changed together). **Agree; my mistake.**
   Corrected in the Step 15 reading. Test: the same seeds 9000-9005 without noise.
3. **"Half delay, half plan quality" is not isolated**: v7d2 uses a 4-tick prefix, v7d2at4 and v7d4 a 6-tick prefix
   (checked: mean delay 196.6 / 251.2 / 251.2 ms). Only the equal-delay, equal-prefix comparison is clean.
   **Agree; my mistake.** Corrected.
4. **The failure columns of `report_step15.py` overlapped** and put wrong-object episodes into other columns.
   Verified: my columns summed to 221 failures instead of 218; recount in the evaluator's own order gives exactly
   the reviewer's numbers (v7d2: 166 success, 57 not reached, 48 reached not lifted, 77 lifted not placed, 21 placed
   then lost, 11 wrong object first, 4 fell = 384). **Agree; my bug.** Script fixed, report re-run, tables corrected.
5. **The frozen prefix is shorter than the real delay in 87.4% of requests.** Verified exactly from the delay draws
   of v7d2: 4 ticks 28, 5 ticks 185, 6 ticks 9 (of 222); prefix = minimum = 4. So the model is told 4 queued
   commands while the robot usually executes 5 before the new plan takes over; the 5th is a command the model did
   not know about. Committing to 5 ticks (wait if the answer comes early) cuts this to 4.1% for ~5 ms extra mean
   delay (reviewer's replay). Also, v7 was trained with prefixes 0 or 6-12, so 4 is outside its training range.
   **Agree. Strongest finding; cheap to test.** The same pattern existed in Steps 12-13 (prefix 8, delay 8-10).
6. **The prefix comes from the model's raw plan, not from what the robot-side limiter lets through.** Verified in the
   code: the bridge gets the chunk as replied, while the scene applies the arm rate limiter (`arm_step`) and, with
   `--hand_rate_limit`, the finger limiter before commanding. The training prefix is the expert's recorded commands,
   which are post-limiter, so a limiter-replayed prefix would also be closer to training. The replay needs only the
   robot's own controller state and the previous plan (robot-observable, no simulator state).
   **Agree.** Caveat: replaying the limiter covers the controller, not physical tracking error; that would need a
   learned or identified model later.
7. **Thin cylinder (22 x 80 mm) is the outlier.** Verified: VLA 4/54 = 7.4% (others 41-49%); training demos 138
   (2.9%) vs 384 / 571 / 618 for the other cylinders; the expert itself 3/22 on the clean big test. Cause: only
   successful episodes are kept, so what the expert finds hard is under-represented. **Agree.** It needs a better
   expert grasp for that shape (a new RL copy; v17b stays frozen) or targeted extra demos; reweighting alone cannot
   create good examples that do not exist.
8. **Spatial shortcut in the language test.** Verified in `make_episode`: the instructed object and plate are sampled
   inside v17b's training ranges (`layout_pelvis_frame`), distractors and second plates in a wider band. So location
   alone often identifies the target. I designed it that way so the expert could do every recorded episode.
   **Agree; a real weakness.** The pair test (same scene, other instruction, both inside the ranges) partly controls
   for it but is small. Fix for evaluation: scenes where all candidates lie inside the reachable ranges, identical
   scenes with different instructions, same colour / different shape, position swaps, several rollouts per scene.
9. **Roadmap: Step 16 = execution-aware inference without training.** A: raw prefix, commit 4 (= current);
   B: raw prefix, commit 5; C: limiter-replayed prefix, commit 4; D: limiter-replayed prefix, commit 5; same weights,
   2 steps, noise, latency samples and seeds. **Agree** (about 2 h on both GPUs, no training). Then the harder language
   test, then the thin-cylinder data, and training only after that. Hardware timing whenever the robot computer is
   available. The hierarchical baseline stays worth doing, with target choice from image + instruction only.

**My overall opinion:** the reviewer was right on all nine points. Four of them correct my own statements or code
(2, 3, 4, and the 41-54% wording in Step 14), and those are now fixed. The most valuable new information is 5 and 6:
the way the queued commands are handed to the model is still inconsistent with what the robot actually does, and
fixing that costs no training. 7 and 8 point to data and evaluation design problems I introduced when building the
scene around the expert's abilities; they matter for honest claims about language and generalisation.

#### Cylinder losses from Step 13 and scope of the next decision

The original v7 synchronous episode files record eight losses after a cylinder first met the success
criterion. No associated video or per-tick trace was saved. These are first success times, not loss times.

| Seed | Environment | First success, s | Dropped below table | Other object displaced at end |
|---|---:|---:|---|---|
| 8000 | 15 | 1.34 | No | Yes |
| 8000 | 30 | 3.68 | Yes | Yes |
| 8000 | 36 | 2.68 | No | No |
| 8001 | 12 | 7.20 | No | Yes |
| 8001 | 27 | 2.96 | No | No |
| 8001 | 40 | 6.84 | No | No |
| 8001 | 47 | 1.86 | No | No |
| 8002 | 45 | 11.26 | No | Yes |

None fell. Four losses involved the 25 mm radius, 70 mm tall cylinder, with 8 retained out of 12 initial
placements on 26 such trials. The 22 mm radius, 80 mm tall cylinder had only 3 initial placements in 22
trials. Keep approach and retention separate. These counts cannot distinguish a returning hand, motion
of the plate, a rolling cylinder or threshold crossings. A rerun could collect a new trace, but cannot
reconstruct the missing original motion. Under delay v7 lost fewer cylinder placements than v5.
There is insufficient evidence to increase post-placement training yet.

After the sweep, validate a promising setting on fresh noisy layouts. A delayed expert is a separate
diagnostic because it updates single actions at 50 Hz. Applying a VLA command delay flag to it would not
implement an observation lag. A hierarchical language selector remains worth testing if its choices
come from RGB and instruction only. Expert performance with the requested colour supplied by a generator
is not evidence of selection accuracy. Neither experiment is part of this run.

### VLA overview (read this first; updated 2026-12-13 20:21)
**What we are doing.** Teaching a vision-language-action model (NVIDIA GR00T N1.7, 3 B parameters) to do
language-conditioned pick-and-place on the G1 + Dex3 in simulation: several objects on a table, an instruction such as
"put the green cylinder on the blue plate", and the robot must pick the named object and place it on the named plate.
There is no teleoperation, so the teacher is our own frozen RL policy v17b (read-only copy `output/deploy/v17b5400`).
Simulation only for now (user, 2026-12-12); real robot later.

**Rule (user).** The VLA sees only what the real robot has: the head-camera RGB image (two frames, now and 0.8 s
ago), joint encoders (wrist pose is computed from encoders with forward kinematics) and the instruction text.
Simulator knowledge (which object is the target, object poses) is used only to generate the instructions, to point the
expert at the right colour while recording demos, and to score episodes.

**How the pipeline works (end to end).**
1. Scene (`scripts/vla/isaac_vla_scene.py`, Isaac Lab): per env a table with 2-4 coloured or neutral blocks/cylinders
   and 1-2 coloured plates; a random instruction from 6 templates; a second head camera renders the 456x256 RGB image
   the VLA sees.
2. Expert demos: v17b drives exactly as in `scripts/isaac/run_policy.py`; its colour thresholding is centred on the
   instructed object's and plate's colours, so the same RL policy picks whichever object the instruction names. Only
   successful episodes are recorded (video + encoder joints + the commands sent, 25 Hz).
3. Dataset (`scripts/vla/build_dataset.py`): converts recordings to GR00T's LeRobot format with the pretrained
   `REAL_G1` layout (wrist pose 9D, arm 7, hand 7, waist 3), so we reuse GR00T's G1 action head.
4. Fine-tune (Isaac-GR00T repo on denver, `tools/launch_finetune_testonly.py`): normally only the action head
   (projector + diffusion transformer, 1.62 B params) trains and the vision-language model is frozen. V1 used
   one A40. V2 through v4 used two. V4 also trains the vision encoder.
5. Closed-loop test: the model runs in a separate process (`scripts/vla/gr00t_bridge_server.py`, GR00T env) and Isaac
   asks it for a 40-step action chunk every 8 steps (0.32 s) over a local socket; 64 envs, 12 s episodes, seeds 5000
   (clean) and 5001 (expert sensor noise), the expert on the same seeds as the reference. Extra tests: `--pair`
   (same scene twice, only the words differ) and `--vla_delay_s` (robot keeps moving while the model thinks).

**Results so far (success at the end of a 12 s episode, 64 episodes per number, about +-6 points of noise).**
| Model | What changed | Clean (5000) | Noise (5001) | Pair test (6000) | Status |
|---|---|---|---|---|---|
| expert v17b | RL teacher | 70% | 75% | 67% | reference |
| v1 | 2200 demos, recorded until 1 s after success, 10k steps | 33% | 19% | - | deleted |
| v2 | + 2245 full-length demos (12 s, incl. retreat and hold), 8k steps from v1 | **45%** | **50%** | 33% | weights deleted, results retained |
| v3 | + 561 successful expert takeovers (counted twice), 4k steps from v2 | 42% | 44% | 34% | kept, base of v4 |
| v4 | v3 + vision encoder trained too, 4k steps | 42% | 50% | 47% (both-in-pair 8/32) | kept (baseline for v5) |
| v5 | v4's recipe from v3, rebalanced data (2 s after success, no post-success DAgger clips) | big test: 55% | 51% | 47% (both 17/64) | **best**, kept |
| v6 | v5 + 6000 steps on the same data (restarted schedule) | big test: 50% | 50% | 52% (both 19/64) | = v5 (50.2% pooled), can be deleted |
- v1 -> v2 was a real gain: v1 put the object on the plate and then knocked it off again (20-31% of episodes); v2
  keeps it (2-5%). v2 -> v3 (DAgger) was no gain: the differences are inside the noise.
- The pair test supports instruction following. When v2 lifted something in the object pairs, it lifted the named
  object first in 17/21 trials. In plate pairs, 19/32 trials registered a release on the requested plate and zero on
  the other plate. The weakness is completing the task: about half of the episodes never reach a
  correct placement, mostly "lifted but not placed" (~20%), "reached but not lifted" (8-17%) and "not reached" (5-17%).
- Executing 4 instead of 8 actions per query: 52% vs 45% clean (within noise, maybe a small gain).
- Inference delay (the real robot keeps moving while the model computes; batch-1 query takes 0.26 s on an A40):
  with 0.28 s delay success falls to 25-31%, with 0.4 s to 16-22%. The hand hovers around the object, correcting from
  stale images. This is the main problem to solve before a real robot.
- Possible explanations for the v3 result (v2 61/128, v3 55/128, one rollout per scene). The DAgger
  episodes start at the takeover (1-6 s in), when the hand is usually already near the objects, so doubling them
  shifts the data away from "reach from the start" (v3 reached less often on clean, 73 vs 83%; but lifted the wrong
  object less, 2 vs 5%). The first 0.8 s of each cropped episode has no real earlier frame. Step 9 tests whether
  updating the vision encoder helps. The stage labels alone cannot identify the cause of a miss.
- Checked facts: the backbone weights are GR00T N1.7's own (only the tokenizer/processor files come from public
  Qwen3-VL-2B because the official repo is gated), so an HF token would not change the model. The model sees almost the
  whole 456x256 image (aspect kept). Isaac GPU runs are not bit-repeatable (two identical runs differed by 6 points).

**Current work.** See [Step 14](#vla-step-14) for the active experiment. The earlier v6 continuation
ended at 50.2% pooled, compared with v5 at 51.6%. See Steps 11 and 12 below for the comparison and
the delayed tests that motivated v7.

**Where things are.**
- pick_place: `scripts/vla/{isaac_vla_scene.py, build_dataset.py, gr00t_bridge_server.py}`; scripts
  `output/vla/{step2_generate.sh, step6_generate_full.sh, step5_eval.sh, step7_eval.sh, step8_dagger.sh, vla_runs.sh, bigsum.py}`;
  results `output/vla/*.json` (`vla_<model>_<test>_s<seed>.json`, `expert_*`); videos `output/video/vla_*.mp4`,
  `expert_pair_s6000.mp4` (first 4 episodes of each test, with the VLA's camera view in the corner).
- denver `~/Mohammad/vla/`: `Isaac-GR00T/` (GR00T code + its own Python env), `env.sh` (source before any GR00T
  command), `checkpoints/GR00T-N1.7-3B` (base, 6.5 GB), `raw/{v1, v2full, dagger1}` (recorded demos, 1.1 + 4.0 + 0.7
  GB), `datasets/g1_pickplace_v3` (5567 episodes, 1.10 M frames; videos hardlinked to raw), `datasets/g1_pickplace_v5`
  (rebalanced: 4709 episodes, 449k frames, trimmed videos re-encoded), `runs/v4`, `runs/v5` (reference), `runs/v6`
  (retained), each 6.5 GB; `tools/{fast_rel_stats.py, real_g1_config.py, launch_finetune_testonly.py}`;
  `chain_v5.sh` (DAgger -> v3), `chain_v6.sh` (v4), `chain_v7.sh` (big test + v5), `chain_v8.sh` (v6); logs `step*.log`.
- Disk: denver has a hidden per-user quota (`df` does not show it); test with `fallocate`/`dd` before big writes. A
  saved GR00T model is 6.9 GB (bf16). Step 13 disables duplicate saving.

### Sim-to-real review during v4 training (2026-12-13)

**Keep v3 for comparison.** On the same 128 saved layouts and instructions (5000 + 5001), v2 and v3 both
finished successfully on 32, v2 alone on 29, v3 alone on 23, and neither on 44. V2 placed 40/62 blocks and
21/66 cylinders, v3 placed 30/62 and 25/66, and the expert placed 53/62 and 40/66. Repeat on fresh scenes
with multiple policy draws before attributing these differences to training. V4 also gets 4,000 more updates
and a different learning rate. A matched frozen-vision run from v3 would isolate the vision change.

**The takeover dataset contains many examples of holding after placement.** I joined the v3
`meta/episodes.jsonl` rows to `~/Mohammad/vla/raw/*/<source>.json` by source. There are 5,006 unique
recordings and 5,567 dataset rows because the 561 takeover segments appear twice. In 297/561 the first
success had already occurred by the first saved observation. Later recovery is still possible. Counting each
row as stored, 219,626/244,066 takeover frames (90.0%) and 820,523/1,098,801 total frames (74.7%) are at or
after first success. For each clip the first such local frame is
`max(0, ceil(round(50 * t_success) / 2) - first_frame)`, with a zero offset for uncropped clips. These are
frame counts. The training sampler and overlapping action chunks determine actual loss weights.

Before collecting more full episodes, compare uniform sampling with more windows covering the approach,
closure, lift and release, retaining some withdrawal and hold examples. Keep the 20 previous video frames
for context around each takeover and train on executed expert commands from the switch onward. In
`isaac_vla_scene.py`, 299/561 switches were on odd 50 Hz steps. The crop uses `dag_step // 2`, so for these
clips the first expert label precedes takeover by 20 ms. Align the switch to a recording tick or start the
loss at the next recorded frame. First-success time is for offline analysis only.

**Measure both instructions per scene.** On seed 6000, final success for both instructions in a pair was
4/32 scenes for v2, 3/32 for v3 and 14/32 for the expert. The overview's pair column scores individual trials.
V3 chose the requested object first on 19/20 observed first lifts and registered 16/32 requested plate
releases with zero wrong-plate releases. The release detector allows a larger plate-dependent radius than
the final 4 cm test. GR00T samples fresh noise for each action chunk. Repeat with matched action noise within
pairs and include a same-instruction repeat to estimate variability. Colours are unique within each scene,
so choosing by shape alone still needs a same-colour test.

**Prioritize timing regardless of v4's zero-delay score.** With v2, seed 5000 and eight actions per query,
end success was 29/64 at zero delay, 16/64 at 280 ms and 14/64 at 400 ms. At 25 Hz, four actions last
160 ms. The batch-one bridge averaged 262 ms over 13 calls. Only one request can be pending. At 400 ms the
four- and eight-action settings made 30 and 29 queries respectively over 12 s. The first chunk is applied
immediately and subsequent replies skip the elapsed prefix. Benchmark the full capture-to-command path,
including p95 timing and jitter, and test continuous chunk transitions under the measured delays.
`Gr00tPolicy` already casts to bf16 during inference. Profile the vision pass and four denoising steps separately.

**Evaluation checks before promotion**

- Run v3 and v4 with the same fresh layouts and matched lighting, robot starts and object poses. Use both
  noise settings on each layout. The current seeds differ, and `--noise` adds encoder bias on the VLA path
  while the VLA image comes straight from `vcam`. The logged mask and position errors describe the expert.
  Test VLA RGB exposure, blur, frame loss and camera delay directly. Keep the actor on RGB, encoders and text.
- Check the three v4 result JSONs for the expected seeds and 64 episodes each. The shell scripts print
  completion even if an evaluation fails. Report end success, success with other objects displaced by at most
  3 cm at the end, falls, incorrect picks and both-instruction successes. Keep seeds 5000/5001/6000 for development.
- The failure categories can overlap. In v3 clean, envs 31 and 60 counted as both unreached and lifted
  without placement because reach uses 4 cm and carry allows 6 cm. Count a detected lift before testing
  reach failure. The overall end-success counts are unaffected.
- The VLA scene disables self-collision. The arm is rate-limited and seven finger targets go straight to
  the hand. Check the same controller with self-collision, hand limits and the runtime monitor before
  interpreting the simulation as a hardware rehearsal.

Sources are the [scene and evaluator](scripts/vla/isaac_vla_scene.py), [bridge](scripts/vla/gr00t_bridge_server.py),
[dataset builder](scripts/vla/build_dataset.py) and [saved results](output/vla/).

### Agreed plan after the review (user 2026-12-13 20:40: "ok go ahead with the plan")
1. Finish v4 (vision encoder unfrozen), check its three JSONs (seeds, 64 episodes each), compare with v3.
2. Code while v4 trains (default code paths unchanged, new behaviour behind flags):
   - `build_dataset.py --post_success_s S`: cut every demo S s after its first success (keeps withdrawal + a short
     hold; v1's 1 s was too short), re-encode the trimmed videos; `--drop_dagger_after_success`: skip DAgger clips
     whose first saved frame is already after success; DAgger clips counted once.
   - `isaac_vla_scene.py`: `--hand_rate_limit` (robot-side limit on the 7 finger targets, same max rate as the
     expert's grasp synergy); `--vla_img_noise` (D435-style corruption of the VLA's own RGB: exposure/gain, white
     balance, pixel noise, blur, dropped frames, camera delay); failure categories without overlap (a detected lift
     comes before the reach test); DAgger takeover aligned to a recording frame.
   - `vla_runs.sh`: report a failed run (exit code / missing JSON) instead of "done".
3. v5 = same recipe and budget as the better of v3/v4, but on the rebalanced dataset (the only change).
4. Larger test on fresh seeds, same layouts for every model: clean 8000-8002 and noise 8000-8002 (64 envs each, noise =
   expert noise + VLA image noise), pair 8500-8501; hand rate limit on for all; expert on the same seeds.
   Main pair score = both instructions of a pair succeeded. Keep v3, v4, v5 until this test decides.
5. Then delay robustness: asynchronous execution with chunk blending, delay-randomised training, latency profiling.
6. If v5 is not good enough: write a detailed status/analysis in this note and a message for the reviewer.
- 20:28 implemented and queued (tmux `pp_vla_chain7`, `~/Mohammad/vla/chain_v7.sh`, log `~/Mohammad/vla/step10.log`):
  - `build_dataset.py --post_success_s 2.0 --drop_dagger_after_success` (raw v1 + v2full + dagger1 once): estimated
    4709 episodes, 449k frames (v3: 1.10M), frames after first success 41% (v3: 75%; 71% for the same raw set
    untrimmed), all 266k pre-success frames kept; 297 DAgger clips dropped. 2.5 s would give 44%, 1.5 s 37%.
  - `isaac_vla_scene.py`: `--hand_rate_limit`, `--vla_img_noise` (per episode gain 0.75-1.25 x white balance 0.92-1.08,
    offset +-10, pixel noise std 1-6; per frame 10% 3x3 blur, 3% dropped frame; camera delay 0-2 frames = 0-80 ms;
    own RNG), non-overlapping failure categories, DAgger takeover on even 50 Hz steps. `vla_runs.sh`: FAILED lines,
    `NENV=`, ckpt `expert` (no bridge).
  - Order: wait for v4's eval -> smoke test of the new flags (v3, 8 envs) -> big test of v3 (GPU 1) and v4 (GPU 0) +
    expert, dataset v5 built on the CPU meanwhile -> stats -> v5 training (from v3 `checkpoint-4000`, `--tune-visual`,
    lr 3e-5, 4000 steps = v4's recipe; only the data differs; save watcher for the quota) -> big test of v5.
    Results `output/vla/big_<model>_<clean|noise|pair>_s<seed>.json`. Rough times: v4 eval ~22:00, big tests v3/v4
    ~23:30, v5 training ~02:30, v5 big test ~03:10.

### Step 10 result + status for the reviewer (2026-12-14 03:00)
**Big fresh-seed test** (same layouts for every model; clean seeds 8000-8002 and the same seeds with noise = expert
`--noise` + `--vla_img_noise` on the VLA's RGB, 192 episodes each; pair seeds 8500-8501, 128 episodes = 64 pairs;
`--hand_rate_limit` for all; exec 8 actions per query, no delay). Success at the end of 12 s, +- 1 s.e.:
| | clean | noise | pair | both instructions of a pair | pooled (512) |
|---|---|---|---|---|---|
| expert v17b | 70.8 +-3.3 | 64.1 +-3.5 | 61.7 +-4.3 | 25/64 | **66.0** |
| v3 (DAgger data, frozen vision) | 49.0 +-3.6 | 40.6 +-3.5 | 44.5 +-4.4 | 12/64 | 44.7 |
| v4 (v3 + vision encoder trained) | 49.0 +-3.6 | 44.3 +-3.6 | 40.6 +-4.3 | 13/64 | 45.1 |
| **v5 (v4 recipe, rebalanced data)** | **55.2 +-3.6** | **51.0 +-3.6** | **46.9 +-4.4** | **17/64** | **51.6** |
- Paired on the same 512 episodes: v5 succeeded where v4 failed 118 times, the reverse 85 (McNemar z = 2.32);
  vs v3 111 / 76 (z = 2.56). -> the data rebalancing is a real gain (~+6.5 points); v5 = 78% of the expert.
- Getting to the placement ("placed at some point") improved most, as intended: v5 | v4 | expert clean 57.3 | 51.0 |
  79.2, noise 56.2 | 47.9 | 75.0, pair 56.2 | 41.4 | 70.3. Placed then lost: v5 2.1 / 5.2 / 9.4%, v4 2.1 / 3.6 /
  0.8%, expert 8.3 / 10.9 / 8.6% (the expert also disturbs placed objects; v5's pair value rose, so 2 s of post-success
  data may be on the short side in crowded scenes). Success with no other object moved > 3 cm: v5 44.8 / 39.1 / 37.5,
  v4 40.1 / 34.9 / 29.7, expert 55.7 / 53.1 / 44.5. Median time to success: v5 2.2-2.5 s, expert 1.8-2.0 s.
- Still never placed (v5, clean / noise / pair): lifted but not placed 14.6 / 17.2 / 17.2%, reached but not lifted
  12.0 / 14.1 / 15.6%, not reached 12.5 / 7.8 / 7.8%, wrong object lifted first 3.6 / 3.6 / 1.6%, fell 0 / 1 / 1.6%.
  Expert clean: 9.9 / 6.2 / 2.6 / 1.0 / 1.0%. The VLA's remaining gap is grasp and place precision plus reaching.
- Training loss of v5 was still falling at the end (means per 10% of training: 0.039 0.038 0.037 0.036 0.034 0.033
  0.031 0.031 0.030 0.030); 4000 steps x 32 = 128k samples = 0.28 passes over the 449k frames.

**What has and has not helped (all VLA changes so far, same GR00T N1.7 base):**
| change | effect |
|---|---|
| full-length demos (hold after placing) v1 -> v2 | +13 / +31 points (dev seeds): fixed knocking the object off after placing |
| DAgger round 1 (expert takeover after 1-6 s) v2 -> v3 | none (half the clips started after success; recorded part lacks the approach) |
| training the vision encoder v3 -> v4 | none on the big test (dev-seed pair gain was noise) |
| rebalancing (cut 2 s after success, drop post-success DAgger clips) v4 -> v5 | **+6.5 points, significant** |
| 4 instead of 8 actions per query (v2, dev seed) | +6 points, within noise; not yet re-tested |
| inference delay 0.28 / 0.4 s (v2, dev seed) | -20 / -23 points: main real-robot problem, not yet addressed |
| camera noise on the VLA's own images (big test) | about -4 to -8 points |

**Running now:** v6 = v5 + 6000 steps on the same rebalanced data (same recipe), 02:43 -> ~06:35, then the same big
test (~07:15). Single change: more training, because the loss was still falling.

**Open questions for the reviewer:**
1. Data: go further with phase balancing (oversample approach / grasp / lift windows, e.g. your 25/30/25/10/10 split
   from phase labels derived offline from encoders + hand closure + success time) or first scale up the number of
   demos? Keep 2 s after success or use 2.5-3 s (v5 lost more placements in crowded pair scenes)?
2. DAgger round 2 with the approach kept (takeover earlier, 0.3-2 s; keep 20 frames of context before the takeover;
   loss only from the takeover on) - worth it now that the data is balanced?
3. Delay: implement asynchronous execution with chunk blending (and/or RTC-style prefix inpainting) first in the
   evaluator, then delay-randomised training? Any preferred method for GR00T's flow-matching head?
4. Evaluation: is the big-test protocol (above) enough to promote a model, or add matched action noise within pairs and
   a same-instruction repeat to separate policy randomness from scene effects?
5. Hardware rehearsal: next sim checks to add before a real G1 (self-collision on, runtime safety monitor, full
   camera-to-command latency)?

### Reviewer's answer (2026-12-14 06:10) and resulting plan
**Confirmed by the reviewer (independent recount of all 2048 big-test episodes):** v5 > v4 is real (+6.45 points,
layout-clustered p = 0.023, 95% CI about +1.0 to +11.7); promote v5 as the simulation baseline. Placed at least once:
expert 75.4 / v4 47.5 / v5 56.6%; falls 4.3 / 2.1 / 0.8%. Keep the 2 s post-success window for now.
**New findings:**
- By target shape (success at end): blocks expert 84.9 / v4 55.6 / v5 63.5%; cylinders 47.7 / 35.0 / 40.0%. 54 of the
  expert's 74 extra successes are blocks. Cylinders are hard even for the teacher (a better cylinder expert would help
  both; v17b itself stays frozen -> only a new copy could be retrained).
- Failure counts (512 episodes) expert / v5: never reached 19 / 49, reached not lifted 34 / 70, lifted not placed 59 /
  83, wrong object first 6 / 16, placed then lost 48 / 26 -> focus on approach, grasp, transport.
- Training windows (GR00T drops start frames without 40 future actions): previous dataset 881,688 valid windows, 71.9%
  starting after success; v5 265,456 windows, **11.3%** starting after success, 35.9% of action targets at/after
  success. v5's 128k samples = 0.48 passes over valid windows (not 0.28).
- v6 restarts the optimizer + lr schedule and uses dataset seed 42 again (likely repeats v5's early sample order): a
  valid test of "more training with a restarted schedule", not a true resume. Next time: other seed or real resume.
- `--vla_img_noise` camera lag is capped by the available history (`lag = min(cam_lag, len(raw_hist)-1)`), so the
  first frames have no delay (the scene is static then, so the effect is small, but fix it: pre-fill the history).
- `--noise` draws the encoder bias from the global torch RNG before table geometry and object yaw -> clean and noise
  runs share layouts and instructions but not all physical initial conditions; the clean-vs-noise drop is not purely
  sensor noise. Fix: separate generators for sensor corruption.
- Pair test split: both-instructions success, object pairs v4 9/33, v5 8/33, expert 10/33; plate pairs 4/31, 9/31,
  15/31 -> the gain is in plate pairs; paired p ~0.52 overall -> "language behaviour promising, needs more evidence".
- DAgger round 1: 135 of the 264 kept clips switched on an odd step (fix applies to new recordings only); the recorder
  saves raw RGB even when the VLA acts on corrupted RGB -> round 2 must record exactly what the VLA saw (+ executed
  commands, timestamps) and make the expert's hand command start from the student's actual hand.
- **GR00T N1.7's action head already implements RTC-style inpainting** (`gr00t/model/gr00t_n1d7/gr00t_n1d7.py` ~444:
  `action_input["action"]` = previous chunk, options `action_horizon`, `rtc_overlap_steps`, `rtc_frozen_steps` (=
  inference latency), `rtc_ramp_rate`); `Gr00tPolicy.get_action` does not forward options or the previous chunk.
  Our G1 head has relative arm/EEF and absolute hand actions -> the previous chunk must be re-expressed relative to the
  newest observation's state and normalized like training actions before it is passed in. (Checked 06:15.)
**Answers:** (1) phase balancing first (25/30/25/10/10 over training windows, phases from encoder-derived hand motion /
closure; success time offline only); (2) DAgger round 2 yes, after v6; (3) delay work = highest priority: compare
synchronous / async + short blending / async + built-in RTC / RTC + delay-randomised training, at measured delays with
jitter; (4) big test fine for choosing the sim baseline; before hardware add matched action noise within pairs,
same-instruction repeats, independent RNGs, reserved unseen seeds for final selection, block/cylinder split, realistic
latency; (5) hardware order: measure camera-to-command latency on the real hardware without motion -> self-collision
baseline in Isaac -> runtime monitor incl. arm/finger commands, stale observations, missed deadlines -> all together
under realistic timing -> supervised commissioning only with validated safeguards and independent stop.
"A policy at 50% under realistic timing is worth more than 65% with instantaneous inference."
**Plan (in order; the scene script is NOT changed until v6's big test has finished, to keep its noise runs comparable):**
1. v6 big test (~07:20) -> compare v5 / v6 (incl. block / cylinder and object-pair / plate-pair splits).
2. Evaluation fixes: pre-filled camera-lag history; separate RNG for sensor corruption (encoder bias, VLA image noise)
   so clean / noise share all physical initial conditions; block / cylinder and pair-type splits in `bigsum.py`;
   reserve unseen seeds (e.g. 9000-9002 / 9500-9501) for final selection only. Re-run expert + best model noise runs.
3. Latency: measure batch-1 latency + jitter of the bridge; implement async execution (+ short blending) and the
   built-in RTC in the bridge (previous chunk re-expressed relative to the newest state, normalized); benchmark at the
   measured delay with jitter vs synchronous.
4. Phase-balanced sampling (window-level weights; custom sampler in our GR00T clone) vs uniform, same checkpoint and
   budget; different dataset seed.
5. DAgger round 2 (early takeover, 20 context frames, record what the VLA saw, expert hand from the student's hand).
6. Targeted demos for the remaining failures; better cylinder expert (new RL copy) if worthwhile.
7. Hardware rehearsal (order above).

### Step 11 result (07:06): v6 = v5
Big test pooled v6 50.2% vs v5 51.6% (clean 50.0 / noise 49.5 / pair 51.6; both-in-pair object 12/33, plate 7/31);
McNemar v5 vs v6 z = -0.51. More steps on the same data (restarted schedule) gives nothing. v6 weights can go.

### Step 12 (07:15-): evaluation fixes + latency / RTC
- Eval fixes in `isaac_vla_scene.py`: encoder bias drawn from its own generator (`seed+7919`) so clean and `--noise`
  share all physical initial conditions; the VLA camera-lag history is pre-filled on the first frame so every lag
  applies. **Noise runs from now on are not comparable with the earlier big-test noise runs** (re-run expert + v5).
- RTC in the bridge (`gr00t_bridge_server.py`, `rtc_get_action`): a request may carry `rtc` = the chunk being executed
  (absolute, as replied), its index at observation time, frozen steps (= delay), overlap, ramp rate. The previous
  chunk is shifted so index 0 = the step where the new chunk starts, passed as `actions` into GR00T's own processor
  (relative-to-new-state conversion + training normalization), and the model's `get_action(options=...)` inpaints it
  (frozen steps kept exactly, then an exponential ramp). Default path unchanged.
- Scene flags (default off = old behaviour): `--vla_rtc EXTRA RAMP` (overlap = delay + EXTRA steps),
  `--vla_blend B` (cross-fade old -> new chunk over B steps), `--vla_delay_jitter_s J` (+U[0, J] s per query, own RNG).
- Smoke test (1 env, seed 8000, v5): sync and RTC both succeed. **Batch-1 latency** (bridge, 40 queries): min 0.25,
  median 0.29, p90 0.30 s (first query 1.05 s warm-up); client round trip mean 0.31 s; with RTC 0.32-0.35 s.
  Benchmark delay = 0.32 s (8 steps) + U[0, 0.08] s jitter (`output/vla/lat_*.json`).
- **Training-data bug (found 07:45).** GR00T's loader reads the t-20 video frame with pandas `.iloc`; with
  `allow_padding=false` (our runs v1-v6) a negative row wraps to the END of the episode. So in every window starting in
  the first 20 frames (0.8 s) the "past" frame came from the final 20 frames, often after placement:
  93,088 of v5's 265,456 windows = **35%**, all in the approach phase. At test time that frame is the first frame
  (the deque starts with it) -> train/test mismatch at the start, plus a leak of future information in training.
  Fix: `allow_padding=true` (clamps to frame 0, same as the evaluator), opt-in env `GR00T_ALLOW_PADDING=1` in
  `tools/launch_finetune_testonly.py`.
- **Phase-balanced sampling** (`~/Mohammad/vla/tools/phase_weights.py` -> `meta/phase_weights.json`; hook in our
  GR00T clone `gr00t/data/dataset/sharded_single_step_dataset.py`, active only with env `GR00T_PHASE_WEIGHTS`).
  Phases from the recorded hand commands (offline only): approach / grasp [close-10, close+5) / transport / place
  [release-3, release+10) / post. The expert holds the object only ~0.6 s. v5 windows: 19.3 / 25.4 / 12.5 / 15.2 /
  27.5% -> weights 1.33 / 1.21 / 1.86 / 0.67 / 0.37 -> sampled 25.5 / 30.7 / 23.3 / 10.3 / 10.2% (checked by building
  the shards: total 265,490 vs stock 265,456).
- **Gate (user rule 2026-12-14 07:50, criteria fixed before the results):** the delay step counts as an improvement
  if async + RTC or async + blend beats plain async at 0.32 s + jitter on the 192 paired episodes (McNemar z >= 1.96).
  Then v7 starts. Otherwise: stop, write up, messages for the user and the reviewer. v7 later counts as an improvement
  only if it beats v5 on the big test (pooled, McNemar z >= 1.96, as v5 vs v4: 2.32). Neither change gives the actor
  anything new: RTC uses only the model's own previous chunk ("own last action"); the history fix removes a leak of
  future frames from training; phase weights only reweight training windows (offline, from recorded commands).
- **chain_v9** (`~/Mohammad/vla/chain_v9.sh`): (a) delay benchmark on v5, clean seeds 8000-8002, async / async +
  4-step blend / async + RTC (8, 3), sync reference = `big_v5_clean_*`; (b) v7 = v5 checkpoint-4000 + 6000 steps
  (same budget as v6, the "more steps on uniform data" control) with history fix + phase weights + dataset seed 7;
  v6 deleted first (quota: ~7 GB free); (c) big test of v7 + new-protocol noise runs (`big2_v5_noise_*`,
  `big2_expert_noise_*`). v7 changes two things at once (history fix + balancing); ablate only if v7 wins.

### Step 12 result (08:18): realistic latency halves v5; blending and RTC do not help -> STOPPED
**Setup.** v5, clean seeds 8000-8002 (64 envs each = 192 episodes, same layouts as v5's synchronous big test),
`--hand_rate_limit --exec_h 8`. Measured latency: bridge batch-1 median 0.29 s, p90 0.30 s, client round trip 0.31 s
(A40, bf16, 4 denoising steps) -> simulated delay 0.32 s (8 steps at 25 Hz) + U[0, 0.08] s jitter per query (mean
9.1 steps). While the model thinks, the robot keeps executing the previous chunk; the new chunk is used from the index
matching its observation age. Conditions: async; async + 4-step linear cross-fade old -> new; async + GR00T N1.7's
built-in RTC inpainting (previous chunk re-expressed relative to the new state and normalized by GR00T's own
processor; frozen steps = 8, then 8 more ramp steps, ramp rate 3). Sync = v5's big test (sim waits for the model).

| Condition (192 eps) | Success at end | Placed ever | Fell | Not reached | Reached, not lifted | Lifted, not placed | Block / cylinder |
|---|---|---|---|---|---|---|---|
| v5 sync (reference) | **55.2%** | 57.3 | 0.0 | 12.5 | 12.0 | 14.6 | 68.0 / 42.1 |
| async 0.32 s + jitter | 28.6% | 31.8 | 3.1 | 31.2 | 15.1 | 16.7 | 35.1 / 22.1 |
| async + blend 4 | 31.2% | 33.9 | 4.7 | 25.0 | 15.1 | 17.2 | 36.1 / 26.3 |
| async + RTC (8, 3) | 26.0% | 27.6 | 2.6 | 31.8 | 15.1 | 20.3 | 34.0 / 17.9 |

Paired McNemar (same episodes): sync vs async 63 vs 12, z = -5.89 (the delay cost is certain); blend vs async 33 vs
28, z = 0.64; RTC vs async 29 vs 34, z = -0.63; RTC vs blend 19 vs 29, z = -1.44. **Criterion (z >= 1.96 vs async)
not met -> stop (user rule).** Median time to success of the episodes that do succeed is not longer (sync 2.24 s,
async 1.88, RTC 2.10): the delayed policy fails, it is not just slower.

**Reading.**
- The loss is mostly in the approach: "never reached" goes 12.5 -> 31% (same as the v2 delay sweep on 2026-12-13:
  0.28 s -> 25/31% vs 45/50%). With delay the arm hovers / oscillates near the object instead of closing in.
- Falls appear (0 -> 3-5%) with delay; with sync v5 had none.
- RTC as configured (one setting, not tuned) is not better than async: GR00T's inpainting only pins the first steps of
  the new chunk to the old one and ramps the rest; the model was never trained to continue a given prefix, and our
  data are synchronous expert demos.
- The model was trained only on synchronous data: observation at t -> actions from t. At run time its first usable
  action is 8-10 steps after the observation. The chunk index shift accounts for the time, but the policy's
  closed-loop corrections near the object come 0.3-0.4 s late; the expert never had to deal with that.
- The history bug found in Step 12 (35% of training windows had one of the episode's final 20 frames as
  their 0.8 s-ago frame) also lives in the approach phase; it may make the approach fragile in general. Untested.

**Historical proposal at the Step 12 stop. Superseded by Step 13 above.**
- v7 = v5 + 6000 steps with the history fix (`GR00T_ALLOW_PADDING=1`), phase balancing 25/30/25/10/10
  (`GR00T_PHASE_WEIGHTS`), dataset seed 7: `~/Mohammad/vla/chain_v9_full.sh` (its first block is the delay benchmark
  already done; strip it before use). Needs v6 deleted for quota (~7 GB free, a save is 6.9 GB).
- Candidate fixes for the delay (none started):
  1. delay-aware training: train with the action window shifted by the latency (obs at t -> actions from t + d, d
     random 6-12 steps), so the model learns to act for the future; the reviewer's "RTC + delay-randomised training";
  2. RTC with the model trained for it (random prefix of the true action chunk given as the inpainting prefix during
     training), then RTC at inference; plus a small sweep of RTC overlap / ramp;
  3. lower latency: fewer denoising steps (4 -> 2), smaller image, compiled / TensorRT inference, a smaller model;
  4. evaluate the expert with the same 0.32 s observation delay (is the task itself this delay-sensitive?);
  5. still do v7 (history fix is a correctness fix) and evaluate it both sync and with delay.
- Files: `output/vla/dl_{async,blend,rtc}_s800{0,1,2}.json` (symlinked as `big_dl*_clean_*` for `bigsum.py`),
  `output/vla/lat_{sync1,rtc1}.json` (batch-1 latency), `~/Mohammad/vla/step12.log`.

### Step 0 (2026-12-12 18:00-)
- Model: **GR00T N1.7** (`nvidia/GR00T-N1.7-3B`, released after N1.6; commercially usable, NVIDIA Open Model License;
  backbone Cosmos-Reason2-2B / Qwen3-VL; flow-matching DiT action head, 16 layers, horizon 40). Repo cloned to
  `~/Mohammad/vla/Isaac-GR00T` (main), `uv sync --python 3.12` (torch 2.9 cu128, flash-attn 2.8.3 wheel).
  FFmpeg 6/7 for torchcodec from a conda env `~/Mohammad/vla/ffmpeg_env` (denver has no system ffmpeg).
- Official: default fine-tune = projector + DiT + VLLN (VLM frozen), peak < ~35 GB/GPU at batch 32 -> fits one A40;
  `--tune-llm/--tune-visual` need 80 GB+ -> not on A40. No built-in LoRA (peft could be added).
- Pretrain tag `REAL_G1` (real Unitree G1, relative EEF + joints) exists: check its modality config vs our 9-joint
  right arm + Dex3 before choosing it over `NEW_EMBODIMENT`.
- (Resolved) The backbone repo `nvidia/Cosmos-Reason2-2B` is gated and denver's HF token expired; the GR00T checkpoint
  already contains the backbone weights, so only tokenizer/processor files were taken from public Qwen3-VL-2B (checked
  2026-12-13 18:45: weights in use == GR00T's own).
- `REAL_G1` (pretrain tag `real_g1_relative_eef_relative_joints`): video `ego_view` frames [-20, 0]; state/action
  left/right_wrist_eef_9d (xyz+rot6d, relative), left/right_hand 7 (absolute; Dex3 has 7), left/right_arm 7
  (relative), waist 3; action also base_height_command 1, navigate_command 3; horizon 40. Fits our right arm + Dex3 +
  waist; wrist pose from FK of encoders (real signal). Plan: fine-tune from this tag rather than NEW_EMBODIMENT.
- Results (GPU 1, A40). Test-only stand-in: backbone architecture/tokenizer/processor from public
  `Qwen/Qwen3-VL-2B-Instruct` (Cosmos-Reason2 is a Qwen3-VL-2B fine-tune); all weights from the GR00T checkpoint
  (`checkpoints/GR00T-N1.7-3B_TESTONLY_qwenproc`, symlinks; launcher copy `tools/launch_finetune_testonly.py`).
  - Inference, zero-shot DROID demo: MSE 0.020 / MAE 0.077 (stand-in works), **0.28 s per chunk (~3.5 Hz) eager**.
  - Fine-tune default recipe (VLM frozen; trainable 1.62 B = projector + DiT + VLLN), SO100 demo (2 images/sample,
    same as REAL_G1's 2 ego frames), **batch 32: 1.30 s/step (~25 samples/s), peak 41.0 GB** -> fits one A40.
    Loss 1.13 -> 1.05 in 60 steps. Final save failed: **disk quota**.
- (Resolved 18:40: user approved deleting old `~/Mohammad/.venvs` libero_vla/openvla_finetune, SD models in HF cache, unused conda pkgs -> ~36 GB writable.)
- denver has a per-user disk quota (btrfs qgroup; `df` does not show it). Freed space with the user's approval
  (18:40); since then old models are deleted as soon as they are superseded (v1, v2) and duplicate saves hardlinked.
- Files: `~/Mohammad/vla/{Isaac-GR00T, checkpoints, ffmpeg_env, tools, env.sh, step0_*.log, step0_train_mem.sh}`.
  `source ~/Mohammad/vla/env.sh` sets GPU 1, ffmpeg libs, CUDA_HOME, no HF token.

### Step 1 (2026-12-12 18:20-18:40): multi-object scene + v17b expert -- done
- `scripts/vla/isaac_vla_scene.py` (new; `scripts/isaac/run_policy.py` untouched): per env table + 2-4 objects (8 block /
  cylinder variants of the v17 size ranges, upright; Isaac MultiAssetSpawner, env i -> variant (i+3k+seed)%8, checked
  against USD bounding boxes) + 1-2 square plates (12-20 cm). Colours: 6 hues >= 48 deg apart (red, yellow, green, cyan,
  blue, purple; s 0.7-0.95) + neutral distractors (white/grey/black, never masked); table s <= 0.2. Instruction from 6
  templates ("put the green cylinder on the blue plate", "... the yellow object ...", "... on the plate").
- Expert = frozen v17b `output/deploy/v17b5400` (read only) via `g1pp.runtime.OnnxPolicy`, same controller / camera
  model / IMU as run_policy.py; only change: colour thresholds centred (+-22 deg) on the instructed object / plate hue
  (generator label, data generation only). Layout: target + target plate in v17b's training ranges, others nearby,
  clearances scale with plate size; if no layout fits a distractor is dropped (never overlaps).
- Second head camera `d435_vla` (same pose, 456x256 RGB) = what the VLA sees.
- Results (64 envs, 12 s): clean s0 success 67%, clean-success (no other object moved >3 cm) 61%; noise s1 73% / 56%.
  Blocks 88-93%, cylinders 47-56%. The current generator and 160 distinct demonstration targets include the
  tall thin variant (radius 2.2 cm, height 8 cm).
  Falls 1.6%. 138-171 env-steps/s on GPU 1 (two cameras). `output/vla/vla_step1_*.json`, `output/vla/step1_s0_cam.png`,
  `output/video/vla_step1_clean_s0.mp4`.

### Step 2 (2026-12-12 18:40-): demonstrations -> GR00T dataset
- Recording (`--record DIR`): successful episodes only, 25 Hz (every 2nd policy step), until 1 s after success: VLA mp4
  (H.264), encoder q + commanded targets (encoder space, deploy-spec joint order), metadata JSON (instruction, objects,
  colours, clean flag). ~0.5 MB / episode. Pilot seed 100: 47/64 recorded, mean 80 frames (3.2 s).
- `scripts/vla/build_dataset.py` (project env, `uv run --with pyarrow`): GR00T LeRobot v2 with REAL_G1 keys. state 49 =
  [L/R wrist eef 9d, L/R hand 7, L/R arm 7, waist 3]; action 53 = same + base_height_command 0.74 + navigate 0.
  Wrist pose = MuJoCo FK of the MJCF from encoders (state) / commands (action), pelvis frame, rot6d = first two rows of R
  (GR00T convention). Hand order inferred from REAL_G1 joint ranges: index_0/1, middle_0/1, thumb_0/1/2 (signs match).
- `~/Mohammad/vla/tools/real_g1_config.py`: the checkpoint's REAL_G1 modality config re-registered (fine-tune launcher
  requires it) -> fine-tuning reuses the pretrained G1 head (embodiment id 25).
- Load test (pilot, batch 8, 20 steps): loss 0.42 -> 0.20 (SO100 generic head started at 1.13): pretrained G1 head helps.
- **Checkpoint size: full save = 36 GB (fp32 model 12.6 GB + optimizer 13 GB) -> quota hit again.** Use
  `--save-only-model` and keep one checkpoint.
- Bulk generation: tmux `pp_vla_gen`, `output/vla/step2_generate.sh`, seeds 1000-1053 (odd = expert sensor noise, light
  300-1000), raw -> `~/Mohammad/vla/raw/v1`, progress `output/vla/gen_logs/progress.txt`. Target ~2500 episodes.
- Bulk result (19:00-23:20): 54/54 batches OK, **2200 episodes** (1700 clean, 1012 with expert noise), 181k frames
  (25 Hz, ~2 h), targets 1408 blocks / 792 cylinders, 692 distinct instructions. Raw `~/Mohammad/vla/raw/v1` (1.1 GB).
### Step 3 (23:22): dataset `~/Mohammad/vla/datasets/g1_pickplace_v1` (1.2 GB, all 2200 episodes)
- Fix: LeRobot v2 needs 1000 episodes per `chunk-XXX` folder (first build put all in chunk-000 -> loader error).
### Step 4 (23:30-): fine-tune `~/Mohammad/vla/step4_train.sh v1 10000` -> `~/Mohammad/vla/runs/v1`
- REAL_G1 tag + `real_g1_config.py`, batch 32, lr 1e-4 (cosine, warmup 5%), VLM frozen, colour jitter brightness 0.3 /
  contrast 0.3 / saturation 0.15 / **hue 0** (instructions name colours), save model only every 2000, keep 1.
- Training v1 (23:30-04:25): 10k steps, 1.52 s/it, loss 0.4 -> ~0.026 (avg 0.041), no NaN. Relative-stats pass before
  training took ~55 min (single-threaded, 4 keys; cached in dataset meta). Final save writes the model twice
  (checkpoint-10000 + top level, 12.6 GB each): top-level copy deleted (identical, cmp). Policy loads the top-level run
  dir too (processor/ subfolder) -> v2 saves only the final model (`--save-steps 100000`).
### Step 5 (04:25-04:50): closed loop in Isaac, v1 vs v17b expert, same held-out seeds (64 envs each)
| | VLA v1 clean s5000 | expert clean | VLA v1 noise s5001 | expert noise |
|---|---|---|---|---|
| placed correctly at some point | 53% | 75% | 50% | 84% |
| success at end | 33% | 70% | 19% | 75% |
| reached / lifted the instructed object | 77% / 70% | 98% / 94% | 83% / 72% | 89% / 92% |
| falls | 1.6% | 3.1% | 1.6% | 4.7% |
- The VLA picks the instructed object from image + instruction alone (language grounding works); median time to
  success 3.0 s (expert 1.9 s). Query 64 envs: 3.8-4.3 s (exec 8 steps = 0.32 s per query).
- **Main loss: after placing it disturbs the object again** (53 -> 33%, 50 -> 19%): demos stopped 1 s after success, so
  post-success behaviour was never trained. Videos `output/video/vla_v1_{clean_s5000,noise_s5001}.mp4`.
### Step 6 (04:52-): full-length demos + v2
- `--record_tail_s -1`: record the whole 12 s (retreat + hold). Seeds 2000-2053 -> `~/Mohammad/vla/raw/v2full`
  (`output/vla/step6_generate_full.sh`, logs `output/vla/gen2_logs`). Dataset v2 = raw v1 + v2full, mp4 hardlinked.
- `~/Mohammad/vla/chain_v2.sh`: dataset -> train v2 from v1 ckpt (8k, lr 5e-5) -> `step5_eval.sh runs/v2 v2`.
- 09:45 speed-ups: (a) `~/Mohammad/vla/tools/fast_rel_stats.py` = GR00T's relative-stats functions over a 40-process
  pool, same cache file + fingerprints; checked identical to `calculate_stats_for_key` on 40 episodes (diff 0.0). GR00T's
  single-threaded pass would take ~4-5 h for the 855k-frame v2 dataset; parallel ~12 min. (b) `chain_v3.sh`: torchrun on
  GPUs 0+1 when GPU 0 is free (global batch 32 = 2x16).
- v2 result (`~/Mohammad/vla/runs/v2`, top-level model; 8000 steps 09:58-13:26, 1.53 s/it on 2 GPUs, loss 0.09 -> 0.03).
  Seeds 5000 clean / 5001 noise (64 envs, exec_h 8), v2 | v1 | expert:
  success at end 45.3/50.0 | 32.8/18.8 | 70.3/75.0; placed at some point 50.0/51.6 | 53.1/50.0 | 75.0/84.4;
  placed then lost 4.7/1.6 | 20.3/31.2; clean success 31.2/34.4 | 21.9/12.5 | 48.4/43.8; median time to success
  2.0/2.2 s | 3.0/2.8 | 1.9/1.9. Never placed (clean/noise): lifted not placed 22/19%, reached not lifted 8/17%,
  not reached 12/5%, wrong object first 5/8%, fell 3/0%. Full-length demos fixed keeping the placement; getting to it
  is unchanged -> next: DAgger / execution changes. Videos `output/video/vla_v2_{clean_s5000,noise_s5001}.mp4`.
### Step 7 (13:43-14:40): review follow-up on v2 (`output/vla/step7_eval.sh`)
- Pair test, seed 6000, 64 envs = 16 object pairs + 16 plate pairs (`vla_v2_pair_s6000.json`, `expert_pair_s6000.json`):
  success at end v2 32.8% vs expert 67.2%. Object pairs, first object lifted per env (T instructed, O the partner
  object, x other, - none), v2: -T -T -T -T TT TO -- TT -T xT O- T- T- TT T- Tx; expert: 10 TT, 6 one T and one -.
  -> v2 lifts the instructed object 17 times, the partner 2, another 2. Plate pairs: v2 released on the instructed
  plate 19 times, on the other plate 0 (expert 25 / 0). Same object in both envs of a pair: 1/16 (word-blind would be
  most). Conclusion: the words steer the choice; failures are mostly "nothing lifted" (crowded scenes are harder: 33%
  vs 45% on seed 5000).
- Delay 0.4 s (10 chunk steps, exec_h 8), seed 5000 clean: success at end 21.9% (no delay 45.3%), not reached 34%.
  Batch-1 query latency on A40 (bridge, bf16 inference): 0.26 s. Delay is the largest measured timing risk so far.
- Re-check of the expert on seed 5000 (current script) vs the original: not identical (success 73.4 vs 75.0). Cause:
  Isaac GPU runs are not bit-reproducible: two runs of the same script (16 envs, 6 s) differed (end 75 vs 81%), the
  pre-change script fell inside that spread. Treat 64-env numbers as +-5 points.
- Delay / exec_h sweep (seed 5000 clean, `output/vla/vla_runs.sh` = bridge + runs on one GPU; both GPUs in parallel),
  success at end (placed ever, reached): no delay eh8 45.3 (50.0, 83), eh4 51.6 (57.8, 91); delay 0.28 s eh8 25.0
  (26.6, 61), eh4 31.2 (35.9, 61); 0.4 s eh8 21.9 (25.0, 56), eh4 15.6 (20.3, 48). Successes under delay are as fast
  (median ~1.8-2.0 s); failures hover/dither around the object and never reach it (stale-state corrections). Needs a
  delay fix (profile inference, chunk blending or RTC-style inpainting of the committed prefix, training
  with delay) before a real robot.
### Step 8 (15:19-): DAgger round 1
- `--dagger_switch LO HI`: the VLA drives until a per-env time in [1, 6] s, then v17b takes over (its perception,
  last action and gripper integrator ran passively the whole time, so the takeover is warm). Only the part after the
  takeover is recorded (labels before it would be one rate-limited expert step on top of the VLA's own command, i.e. the
  VLA copying itself), and only episodes the expert finishes. -> expert recoveries from states the VLA reaches.
  Smoke test 8 envs: 5 kept, labels smooth (max 0.09 rad per 25 Hz step, no jump at the switch).
- Result: 561 DAgger episodes (16 x 64 runs, 27-40 kept per run); dataset v3 = 5567 eps / 1.10M frames (DAgger twice).
  v3 = v2 + 4000 steps (lr 5e-5, 2 GPUs, 1.54 s/it, loss flat ~0.033). Seeds 5000/5001, v3 | v2: success at end
  42.2/43.8 | 45.3/50.0; placed ever 45.3/51.6 | 50.0/51.6; reached 73/91 | 83/91; pair test 34.4 | 32.8 (object pairs
  both-right 5 vs 3, plate pairs 6 vs 5). -> no gain from DAgger round 1 (within the +-5 noise). v2 deleted.
- Checked: the backbone weights in use are GR00T N1.7's own (v3 backbone tensors == base checkpoint, != plain
  Qwen3-VL-2B); only the tokenizer/processor files come from Qwen. So no HF token is needed for the backbone.
  GR00T keeps the image aspect (shortest edge 256, 0.95 crop of both sides): the model sees ~all of 456x256.
### Step 9 (18:48-): v4 = vision encoder unfrozen
- Memory test (2 GPUs x 16, `--tune-visual`): peak 42.3 / 42.0 GB of 46, 2.36 s/it, trainable 2.03 B (64.5%).
- `~/Mohammad/vla/chain_v6.sh`: from v3 `checkpoint-4000`, dataset v3, 4000 steps, lr 3e-5, then dedupe + eval
  (clean 5000 + pair 6000 on GPU 1, noise 5001 on GPU 0). Needs both GPUs (does not fit 1 GPU at batch 32).
- v4 result (21:25, loss 0.033 -> ~0.028; seeds 5000/5001/6000, 64 envs, same protocol as v2/v3), v4 | v3 | v2 |
  expert: success at end 42.2/50.0/46.9 | 42.2/43.8/34.4 | 45.3/50.0/32.8 | 70.3/75.0/67.2; pairs with both
  instructions successful 8/32 | 3 | 4 | 14; object pairs both first-lifts right 8 | 5 | 3 | 10; plate pairs both on
  the instructed plate 7 | 6 | 5 | 11. Pooled over the three tests v4 46.4% vs v3 40.1%: promising (mostly the pair
  test), to be confirmed by the big fresh-seed test. Videos `output/video/vla_v4_*.mp4`.
- **Big fresh-seed test (chain7, 21:44-22:42; all with `--hand_rate_limit`; noise = `--noise --vla_img_noise`):**
  success at end +- 1 s.e., v3 | v4 (n = 192 / 192 / 128): clean 49.0 +-3.6 | 49.0 +-3.6; noise 40.6 +-3.5 | 44.3
  +-3.6; pair 44.5 +-4.4 | 40.6 +-4.3, both instructions of a pair 12/64 | 13/64. Pooled 44.7% | 45.1%. -> **v4 = v3**:
  training the vision encoder did not help; the dev-seed pair gain (47 vs 34%) was noise. Never placed (clean, v4):
  lifted not placed 18%, reached not lifted 12%, not reached 12%, wrong object 5%, fell 2%. Summary script:
  `cd output/vla; python3 bigsum.py v3 v4 expert`. Camera noise on the VLA images costs
  ~5-8 points (clean 49 vs noise 41-44).
- Expert on the same big test: clean 70.8 +-3.3, noise 64.1 +-3.5, pair 61.7 +-4.3 (both-in-pair 25/64); pooled
  66.0%. Never placed (clean): lifted not placed 10%, reached not lifted 6%, not reached 3%, wrong object 1%, fell 1%.
- `output/vla/step8_dagger.sh <gpu> <port> <ckpt> <s0> <s1>`: seeds 7000-7007 GPU 1, 7008-7015 GPU 0 (odd = noise,
  light 300-1000), logs `output/vla/dagger_logs/`. v2's `checkpoint-8000` was completed with hardlinks to the top-level
  shards (identical index) so it can be the base for v3.
### VLA improvement roadmap (agreed with the user 2026-12-13: "we can improve step by step")
Same closed-loop test each time (seeds 5000 clean / 5001 noise, 64 envs, vs v17b). Keep what helps.
1. v2: full-length demos (post-success hold) -- done, kept (success at end +13/+31 points).
2. Execution: exec_h 4 vs 8 (Step 7 sweep: 52 vs 45%, within noise), hand-command smoothing; delay robustness.
3. DAgger: VLA drives, v17b takes over and labels -> recovery behaviour (Step 8: round 1 gave no gain).
4. Visual variety: more shapes/sizes, table textures/backgrounds, lighting, camera noise on VLA images (real robot).
5. Backbone: already GR00T's own weights (checked 18:45). Unfreeze the vision encoder (Step 9); LLM/LoRA later.
6. New destinations (bowl, drawer, shelf): new sim expert each, then the same data -> fine-tune pipeline.
- Review (2026-12-13, checked): (a) language grounding is not proven -- in 84/128 v1 eval scenes only one coloured
  object lies in the target sampling region (targets inside v17b ranges, distractors wider), so position can stand in
  for the words. Add a counterfactual test: same scene, two equally reachable objects (and two plates), change only the
  instruction, score whether the choice switches. (b) v1 failures split: 62/128 never placed, 33/128 placed then lost;
  v2 only targets the second kind -> report both. (c) Isaac blocks while the VLA thinks (sync socket); the real robot
  keeps moving -> latency-aware eval (keep executing the old chunk for the measured delay). `--noise` adds encoder bias
  to the VLA state but no image noise to the VLA RGB -> add D435-style noise to VLA images. Do (a) and (c) right after
  the v2 eval, before DAgger.
- Step 7 tools (2026-12-13, `scripts/vla/isaac_vla_scene.py`, default path unchanged; re-check queued):
  `--pair`: envs 2j/2j+1 share one scene (same shapes via doubled MultiAsset lists, colours, poses, robot start, table,
  delays); pairs alternate "object" (two coloured objects inside v17b's object range, instruction names a different one)
  and "plate" (two plates inside the plate range; crowding often drops the distractor objects). Scores in
  `summary.pairs`: object pairs -> first object lifted is the instructed one in both / one env, same object in both;
  plate pairs -> released on the instructed plate in both / one, same plate in both. A word-blind policy gets <= one.
  `--vla_delay_s D`: the observation is taken at the query, the reply is used only D later (robot keeps executing the old
  chunk), from the chunk index matching its age; D = 0 is the old behaviour. All runs now report `summary.outcome`
  (placed_and_kept / placed_then_lost / never_placed with first-matching reason) and per-episode placed_ever, lifted,
  dropped, first_lifted, on_plate_ever. Expert smoke test (8 envs, 8 s, pair): object pairs 1/2 both right (one expert
  lifted the wrong object first), plate pairs 2/2.
- Clean-up: 2026-12-13 06:50 deleted dataset v1, pilot/test files, duplicate v1 model; 13:45 deleted v1 (replaced by
  v2); 16:27 deleted dataset v2 (v3 is a superset); 18:48 deleted v2 weights after the v3 comparison; obsolete chain scripts removed.
- Bridge: the Isaac env has no zmq (read-only) -> own TCP bridge (stdlib pickle) to a GR00T-env server that computes the
  REAL_G1 state (same `layout()` FK) and calls `Gr00tPolicy` batched.

## 2b. Isaac zero-shot test (step 5): progress
- **Setup:**
  - `scripts/isaac/run.sh <script>` runs with the read-only Isaac Lab python; our `src/` goes on PYTHONPATH and nothing
    is installed.
  - `scripts/isaac/convert_robot.py`: MJCF → `assets/g1_dex3_usd/`. It removes the importer's extra articulation root
    on `worldBody`.
  - `scripts/isaac/inspect_usd.py`: writes the `output/isaac/usd_report.txt` sanity report.
  - `scripts/isaac/run_policy.py`: a native Isaac scene (PhysX, RTX TiledCamera colour + depth, Isaac `ImuCfg`)
    built from `deploy_spec.json`. It executes `policy.onnx` from its weights (no onnxruntime in the Isaac env) and
    reuses `perception.py` unchanged. Isaac scores carry and release using distances. The MuJoCo scorer also uses contact sensors.
- **The user's requirement:** the Isaac side must be pure Isaac (PhysX + Isaac renderer). Nothing from MuJoCo runs
  there.
- **Result (2026-12-04 21:3x, v6 `model_1200`, unchanged MuJoCo-trained ONNX, 64 envs × 12 s, default random reset):**

  | Isaac (PhysX + RTX camera) | success | grasp+lift | fell | dropped | cube estimate error |
  |---|---|---|---|---|---|
  | clean | 89.1% | 90.6% | 0 | 0 | 1.85 cm mean, p95 2.3 cm |
  | `--noise` (encoder bias, sensor and perception noise) | 90.6% | 90.6% | 0 | 0 | 1.80 cm mean, p95 2.6 cm |
  | MuJoCo reference (DR on, pushes off) | 91% | | 3% | | |

  Median time to success is 1.2 s. Results: `output/isaac/isaac_v6_it1200_{clean,noise}.json`. Video:
  `output/video/isaac_v6_it1200_zero_shot.mp4` (8 envs, 8/8 success; the inset is the policy's own depth + mask view).
- **The earlier 16–23% was an evaluator bug, not a sim-to-sim gap.** The default reset in `run_policy.py` wrote the
  start joints but never set the PD target, so on the first physics step PhysX drove *every* joint (legs included)
  toward 0. The policy's first observation had joint velocities up to 8.5 rad/s (mean 1.5) instead of about 0. Fixed
  with `robot.set_joint_position_target(q0)`, which is also what a real robot does (it holds its pose).
  - **How it was found (method worth reusing):**
    1. Static checks: kinematics 0.00 mm / 0.07°, colliders, masses (34.394 kg), gains and armature all identical.
    2. Perception: same signed bias in both engines (about −0.7, +0.5, +1.3 cm).
    3. Open-loop replay of MuJoCo PD targets (`replay_rollout.py`): matches until contact (wrist 0.27 cm). The cube
       diverges more than 1 cm 0.14 s after contact (contact models differ, which is expected).
    4. Paired closed loop from MuJoCo's recorded start states (`--init_from`): 81–94% with any delay and camera-timing
       setting. Robot start state only: 87.5%; objects only: 12.5%. So the robot start state was the culprit.
    5. `--dump` of the first observations: Isaac default had jvel 1.5 rad/s mean at step 0, against 0 in MuJoCo.
  - **Lesson:** the policy is fragile to a large start transient (the whole body moving). A moderate start error is
    fine. MuJoCo, 256 envs, waist/arm offset ±POS rad and velocity ±VEL rad/s (run with the old `reset_arm_noise`
    event, replaced in v7):

    | start noise | it1200 success / fell | it2800 success / fell |
    |---|---|---|
    | ±0.05, 0 (training) | 90.6% / 2.0% | 96.5% / 0.4% |
    | ±0.15, ±0.3 rad/s | 87.9% / 2.3% | 93.0% / 1.2% |
    | ±0.3, ±1.0 rad/s | 80.5% / 6.2% | 83.2% / 5.5% |

    **Starting with the arm hanging at the side** (`eval.py --start down`), it1200 gets only 38% success with 54% falls:
    it reaches slowly and the torso tips over. The user asked why a script should move the arm to the ready pose
    first, rather than having the policy start from any realistic pose. → v7.
- **v8b `model_2600` (raw sensors only), 2026-12-05, 64 envs, light 500, after hiding the importer's red site spheres:**

  | Isaac | success | fell | cube estimate error | cube visible at start | mask px at start (cube / plate) |
  |---|---|---|---|---|---|
  | clean (raw RTX image → `color_masks`) | 78.1% | 9.4% | 2.3 cm mean, p95 3.0 cm | 92% | 73 / 351 |
  | `--noise` (camera model on the RTX image) | 53.1% | 7.8% | 2.5 cm mean, p95 3.4 cm | 62% | 43 / 245 |

  (Before hiding the spheres: 79.7% / 56.3%; with noise the cube error p95 was 25.6 cm from false detections.)
  - **Why `--noise` loses:** the camera model was tuned on MuJoCo's raw render, which is very bright and saturated
    (image mean 0.85, cube saturation median 0.78, value clipped at 1.0). Isaac RTX: mean 0.64, cube saturation 0.54
    (p25 0.40). Up to 35% desaturation plus fixed exposure gains push Isaac's cube below `s_min` 0.4.
  - **Fix (v9):** the camera model is renderer-independent. Auto-exposure (gain = random target 0.35–0.7 / frame mean,
    like the D435 colour AE) replaces the fixed gains. `s_min` is 0.3 (red ±25°, no table leak measured: cube
    precision 0.89). The appearance DR saturation lower bound is now 0.55 for the cube and 0.6 for the plate. MuJoCo probe (random
    actions): cube detection 90.5%, plate 83–91%. Tried and rejected: desaturation 0.45 together with cube saturation 0.5 gave 77% detection
    (pale pink cubes), too extreme.
  - **Falls diagnosed** (`run_policy.py` now reports fall time, cause, tilt direction and phase; `--hold` = no policy,
    hold the start pose): holding, 0/64 fall, max tilt 2.3°. With the policy, 4/64 fall at 1.06–1.38 s, all tipping
    **backward** about 30° (gx ≈ −0.5) while the arm swings forward (hand 0.4–0.8 m from the cube, grasp open). Envs that
    did not fall: tilt median 2.8°, max 4.5° (holding: 0.8°). The policy rocks the body, and Isaac's feet contact has
    less margin. Fix in v10: balance DR plus a stronger tilt penalty (rewards only; nothing added to the actor).
- **v10 `model_3000` (lighting DR, auto-exposure camera model, balance DR, tilt −30):**

  | Isaac (64 envs) | success | fell | dropped | cube seen at start | cube error mean / p95 |
  |---|---|---|---|---|---|
  | clean | 87.5% | 1.6% (1 fall, at 1.08 s, backward) | 4.7% | 91% | 2.3 / 3.0 cm |
  | `--noise` | 71.9% | 4.7% (3, all late: 6–12 s) | 1.6% | 64% | 2.5 / 3.4 cm |

  Falls fixed (9.4% → 1.6% clean). Not-fallen tilt: median 2.8°, p95 3.8° (clean). With noise, the remaining loss
  is weakly coloured cubes: Isaac renders them pale orange, tan or pink, and the camera model desaturates them further and shifts
  their colour. Offline on the same camera-model images: `s_min` 0.25 / 0.2 recovers little and adds blue speckle;
  gray-world white balance helps some cubes and hurts others as much. Neither is adopted. This test stacks two colour
  losses (Isaac tonemapping + the camera model), so it is pessimistic.
- **Gotchas:**
  - **The MJCF importer (`import_sites=True`) turns MuJoCo sites into visible 1 cm red spheres** (palm, grasp, feet,
    IMU). The red palm/grasp spheres passed the cube colour threshold and became false cube detections (v8b with
    `--noise`: cube error p95 25.6 cm). `run_policy.py` `hide_sites()` makes them invisible. MuJoCo never renders sites and the
    real G1 has none.
  - Isaac hangs on uncaught exceptions; the scripts use `sys.excepthook` → `os._exit`.
  - `pgrep -f` / `pkill -f` patterns also match the ssh shell's own command line. Use `ps ... | grep "[r]un_policy"`.
  - The headless kit lacks the MJCF importer, so enable `isaacsim.asset.importer.mjcf`.

## 3. What works and what didn't (headline results)
- **Works:**
  - **Pick and place from camera only.**
    - v4 `model_1000` on the wide layout: 95% success, 2% falls.
    - v6 `model_1200`, with speed limits and command delay: 91% success (86–96% depending on the region), 3% falls,
      1.5 s median to success.
    - These figures summarize earlier evaluations. The saved 64-trial video evaluations give v4 59/64 and v6 63/64 successes.
      The MuJoCo evaluation keeps perception noise and physics randomisation enabled and removes pushes. The full Isaac baseline has added sensor noise off.
  - **Perception** (depth + mask → 3D, `src/g1pp/perception.py`):
    - back-projection uses the nominal simulated intrinsics and mount. The physical unit still needs calibration.
    - about 1.7 cm bias without noise, p95 about 3–4 cm with noise.
  - **Standing.** The stiff-PD stand is stable (0.3° tilt).
  - **Scripted grasp.** Reported lifts of 20–27 cm after the test positioned and pinned the cube in the hand during closure. This tests retention after an assisted start.
  - **Training speed.** 2×4096 envs at about 7 s per iteration.
- **Didn't work, and how it was fixed:**
  - **v1:** reward exploit, pushing the cube onto the plate. Fixed with a `carried` latch.
  - **v2:** reward valley, hovering with the cube and never releasing. Fixed by making the rewards monotone and
    adding a `release` term.
  - **v4:** entropy 0.005 made the action std grow and falls rise. Fixed with entropy 0.001.
  - **v5:** penalties alone did not slow the motion. Fixed with hard speed limits in the action (v6).
  - **Earlier:** the robot fell (fixed by resetting all joints, stiff legs and dt 2 ms), and perception had outliers
    (fixed with a trimmed mean). See Lessons.
  - **Zero-shot MuJoCo → Isaac** (PhysX + RTX camera): 89–91%, 0 falls (section 2b).
  - **Moving cube (v13 `model_4400`, 2026-12-06):** the cube pushed 12–35 cm elsewhere by a hand/stick during the
    reach: MuJoCo 77–83% (v12 71%); Isaac zero-shot mean 75.6% over clean/noise × static/moving (v12 73.6%).
    Camera-only, plus a camera-derived cube velocity (section 2c).
  - **Not yet:** collision avoidance beyond learned table/plate/self-contact penalties (section 5b).
- **Pending:** a hardware adapter and physical trials (section 10).

## 4. Privileged-information audit (redone 2026-12-05 for v8, re-check whenever an actor input changes)
**User rule, 2026-12-04: "never use anything from simulator ... anything means anything ... in the real world we
don't have a simulator".** Every actor input is computed from a raw sensor signal (encoder reading, IMU gyro and
accelerometer sample, colour and depth image) by the code the robot runs. Ground truth plus noise is not allowed.
v6 and v7b broke this through the segmentation mask and the true gravity vector. **v8 is the first run that obeys it.**

The actor input is exactly 60 numbers (ONNX input `obs` [1, 60]), group `"actor"`. In `rl_cfg.py`,
`obs_groups={"actor": ("actor",), ...}`, so only the actor group feeds the policy.

| Term | Dim | Raw sensor (sim) → robot code | Real source | OK? |
|---|---|---|---|---|
| joint_pos | 17 | joint angle + per-env encoder bias + noise | motor encoders q (minus the constant default pose) | ✅ |
| joint_vel | 17 | joint velocity + noise | motor dq | ✅ |
| imu | 6 | MJCF `gyro` + `accelerometer` at `imu_in_pelvis` + bias + noise → `g1pp/imu.py` `GravityEstimator` → [gyro, gravity] | `LowState.imu_state` gyroscope + accelerometer → same code | ✅ (v8) |
| last_action | 10 | the policy's own previous output | own memory | ✅ |
| objects | 10 | rendered colour + depth → camera model (`SimPerceptionNoise`) → `perception.color_masks` (HSV) → centroid → FK of biased waist encoders → tracker | D435 colour + depth → same code | ✅ (v8) |

v6/v7b: `imu_gravity` was the true gravity vector + noise, and `objects` used the simulator's segmentation labels. ❌

**v13 (2026-12-05): 63 inputs.** `objects` is 13: the 10 above + cube velocity (3) = difference of two consecutive
accepted camera estimates over the measured frame gap, filtered (`EstimateTracker(with_vel=True)`, same code on the
robot) ✅. The cube pusher (force, target, trigger, visual capsule) is part of the emulated world: it uses sim state
(cube pose, hand pose, contacts) like DR does, and the actor sees it only through the camera image. The push state
is a critic-only term (`priv_push_state`).

Not in the actor: object poses, labels, true orientation, contacts, plate or table pose, time or episode phase,
domain-randomisation values, the true camera pose. The actions are realisable too:
- the rate limiter starts from the measured encoder position;
- hold targets are constants;
- the grasp synergy is a fixed open/closed interpolation.

Critic-only (training): `priv_object_state`, true IMU terms (true cube/plate/hand poses, velocity, contacts, table
height). Rewards and terminations use `mdp/common.py` (simulator state). None of it is in the exported ONNX.

**Isaac evaluator converted (2026-12-05):** `scripts/isaac/run_policy.py` now gives the policy only RTX colour +
depth (camera model → `color_masks` with the spec's thresholds) and Isaac's `ImuCfg` at the pelvis IMU frame
(`Robot/pelvis/pelvis`) → `GravityEstimator`. Semantic labels are gone. Each env's cube, plate and table colours are
randomised on the USD shaders using the training ranges. Ground truth is used only for scoring and diagnostics.
- **Light matters (a real-world lesson).** With dome light 2500 the RTX image is washed out: the plate looks pale
  and the cube orange, giving 32 plate pixels instead of about 350 and 31% success. At 1000 success is 56%; at 500 it
  is 69% (16 envs, 3 s, v7b weights), with masks and a 2.2 cm error like MuJoCo. Default `--light 500`, as a D435
  with auto-exposure would not saturate. On the robot: keep auto-exposure on and check the saturation of the cube
  and plate. Training now also desaturates colours by up to 35% per episode.
- The gravity estimate in Isaac is 2.4° mean (p95 5.4°) against MuJoCo's 0.8°: Isaac's accelerometer is noisier.

**Caveats (realism):**
- Real colour thresholds depend on lighting and the actual cube and plate. Calibrate the HSV limits on recorded D435
  frames before running the policy.
- The scene renders collision primitives (boxes and capsules), not the visual meshes.

## 5. Sim-to-real: what is realistic and what is not yet
**Status (2026-12-05, v10 `model_3000`):** MuJoCo 93–95% from any start, Isaac zero-shot 87.5% clean / 72% with the
camera model. The actor uses only real-robot signals (encoders, IMU, colour + depth images, its own last action). That
makes a first real experiment realistic. "Out of the box" is not. **The user's rule for every fix below: nothing from the
simulator in the policy. Only what the real robot has** (sim state stays in critic/reward and in emulating the world).

**Modelled:** encoder bias/noise; IMU bias/noise → gravity filter; camera model (auto-exposure, white balance,
desaturation, gamma, pixel noise, depth noise/holes/edge artefacts/IR shadow, frame drops, 25 Hz, 20–80 ms latency);
lighting DR + shadows; object/table/robot colour DR; camera extrinsic ±5 mm / ±0.015 rad, FOV ±1°; command delay
2–20 ms; PD gains ±15% (arm, hand), legs ±25%; joint friction; cube mass/friction/size; hand and foot friction; torso
mass/COM; pushes; table height/distance/yaw; realistic start pose (arm hanging or near ready).

**Real-robot gaps and the plan, most important first** (user, 2026-12-05: "solve these step by step"):

| # | Gap | Why it matters | Plan (real-robot signals only) | Status |
|---|---|---|---|---|
| 1 | **Balance** | Legs are a stiff PD stand-in; Unitree's balance controller shifts weight actively when the arm moves. Isaac showed the policy is sensitive to how the body reacts | Emulate a range of balance controllers in training: random leg stiffness (soft → stiff) plus an IMU-driven ankle/hip feedback with random gains and delay (the emulated controller reads the simulated IMU sensors, like Unitree's reads its IMU). The policy must work with all of them. First real tests on a gantry | **done (training config, v11):** `HoldJointsAction(balance=True)`: per episode ankle-pitch/roll feedback gains 0–0.8 (kd 0–0.08) on the IMU-filtered tilt, hip-pitch reaction ±0.3 (either sign), 0–10 ms delay; leg/waist-roll gains ×0.6–1.3. Signs from `scripts/dev/check_balance.py` (pitch +: end tilt 0.90 → 0.62°; pitch −: 25% falls; half stiffness: 2.9° sway, 3% falls under kicks). v10 `model_3000` zero-shot under it: 96.1% / fell 1.6% (MuJoCo, 128 envs) |
| 2 | **Camera calibration** | The cube estimate uses the nominal camera mount; 1–2 cm or 1–2° off puts the hand beside the cube | Hand-eye calibration from the robot's own sensors: a green marker on the wrist, scripted slow arm poses, colour + depth detection of the marker vs encoder FK → solve the camera extrinsic. Verified in sim against a deliberately wrong mount. Perception loads the calibrated extrinsic. Training DR covers the residual | **done (tools + sim check):** `src/g1pp/calib.py`, `scripts/real/calibrate_camera.py` (robot data), `scripts/dev/check_calibration.py` (sim). 4 cm green ball on a post on top of the right wrist (screened: most visible spot, 33% of task frames); 24 poses in `src/g1pp/calib_poses.json`; full-resolution frames, search window from FK, rest check, table moved away. Sim (32 envs, mount wrong by ±2 cm / ±2°, encoder offsets on): **hand-eye error on held-out poses 22.3 mm (p95 38.7) → 5.2 mm (p95 12.7)**. Training camera DR widened to ±8 mm / ±0.02 rad for the residual. Lessons: see below |
| 3 | **Grasp physics** | MuJoCo and Isaac disagree after finger contact (Isaac drops 4.7%); real Dex3 has compliance, backlash, other friction | Wider contact DR: hand/cube friction, contact softness, finger gains, grasp speed, finger backlash; heavier cube range | **done (training config, v11):** hand friction 0.4–1.4, cube friction 0.3–1.2, cube mass 0.03–0.25 kg, finger gains ×0.7–1.3, contact softness (solref time constant 0.004–0.03 s) on the cube and fingers, closing speed ×0.7–1.3, per-finger target offset ±0.05 rad |
| 4 | **Real camera colour** | Colour thresholds need a clearly red cube / blue plate; weak colours get missed | Tool that runs the exact perception on recorded real D435 images, shows masks and estimates, and suggests thresholds from the real colour statistics; setup guide (matte, saturated colours) | **done (tool):** `scripts/real/check_perception.py` (recorded 16:9 colour + depth + encoders → masks, the positions the policy would receive, error against tape measurements, colour statistics, threshold suggestion, overlap warning). Tested on sim frames (`scripts/dev/make_real_format_frames.py`): it flagged a pinkish table under warm light (saturation 0.34 inside the cube's hue window) and suggested `s_min` 0.37. The policy only sees positions, so thresholds can be retuned without retraining |
| 5 | **Speed** | Peak arm speed ~3 rad/s, 1.5 s to place: fine for the G1 but not slow for first tests | Train with a random per-episode speed scale on the rate limiter (0.5–1.0×) so the same policy runs at a reduced, safer speed on the robot; check why physical peaks exceed the 1–1.5 rad/s target limits | **done (training config, v11):** `speed_scale` 0.5–1.0 on the rate limiter. Why the joints ran faster than the limits: PD catch-up overshoot; v10 p99 joint speed ≈1.5× the target limit (shoulders 1.5–1.65 vs 1.0, wrists 1.8–2.25 vs 1.5); brief contact spikes up to 13–16 rad/s on the wrist. New reward `joint_speed_excess` (−1 × Σ min(relu(|qd| − 1.2 × limit), 1)²). v11b adds 500 Hz target interpolation: single-joint overshoot fixed (peak 1.0–1.26× limit), but in-task p99 barely changed (~1.4–1.5×). Deploy speed chosen from Isaac: **0.75** (0.5 is the slow training edge and loses ~8–10 points) |

All training changes go into one run (v11, from the best v10 checkpoint), then MuJoCo + Isaac evaluation.

v10 `model_3000` zero-shot under all v11 conditions (MuJoCo, 64 envs): 85.9% / fell 1.6% / 1.74 s (94.5% under v10 conditions), so v11 needs the training.

**Calibration lessons** (`check_calibration.py`, each a real-robot rule):
- At the policy's 128×72 a 3 cm ball is about 5 px: every pixel is an edge. Calibrate from full-resolution frames.
- The mean depth of a ball's visible cap is 2r/3 in front of its centre, not r.
- Use the camera's own intrinsics: a ±1° FOV error is a scale error that no rigid fit absorbs.
- A ball flush with the hand is partly hidden: mount it on a post.
- Capture only when the encoders report the arm at rest, with the table out of the way.
- Search for the marker only near where FK predicts it (yellow-green surfaces under cool light reach the marker's hue).
- The depth scale is not observable from these poses: leave it out.
- Score the result by held-out hand-eye error, not the "true mount". The fit absorbs part of the encoder offsets into
  the mount, which is what reaching needs.

## 5b. Collision handling (reviewed 2026-12-06, user question "collision avoidance considered or not?")
**Answer: partly.** Collisions are simulated in training and the costly ones are penalised, so the policy learns to
avoid them; there is no separate collision-avoidance module or runtime safety layer.

| Collision | Handled? | How |
|---|---|---|
| Arm / hand vs table | ✅ learned | physics contact + `arm_table` penalty (−0.5 × force above 15 N on the right elbow subtree) |
| Pushing / knocking the plate | ✅ learned | physics + `plate_shift` penalty (−5 × plate displacement) |
| Right arm vs own body (torso, legs, left arm) | ✅ in MuJoCo | self-collision bitmasks in `robot.py` (right arm contype 2 / conaffinity 5); it disturbs grasp and balance, so the policy avoids it. Right arm vs right arm: not checked |
| Cube knocked off / dropped | ✅ learned | termination `cube_dropped` + `terminated` −50 |
| Joint limits, speed | ✅ | `joint_limits` penalty; rate limiter on the commanded targets (runs on the robot too) |
| Falling | ✅ learned | termination + −50, `pelvis_tilt` penalty, balance DR |
| **The person's hand pushing the cube (v13)** | ❌ | the pusher is visual only (no collider): the robot can pass through it in sim and is never taught to avoid a hand |
| **Other obstacles on the table** | ❌ | scene has only table, cube, plate; perception sees only red and blue, so the policy cannot perceive anything else |
| **Self-collision in Isaac** | ❌ | `run_policy.py` uses `enabled_self_collisions=False`: the zero-shot test does not check it |
| **Runtime safety layer** | ❌ | no workspace limit, contact/torque cutoff or e-stop logic beyond the speed limiter |

**Proposed next steps (not started; need the user's go):**
1. Real-robot safety layer (no retraining): clamp the commanded hand position to a box above the table, torque /
   contact-current cutoff, e-stop. Standard for a first deployment.
2. Isaac evaluator with self-collision on.
3. Colliding pusher in training: the hand/stick capsule gets a collider that can hit the robot's hand, plus a penalty
   for robot–pusher contact, so the policy learns to wait for / go around a hand. Short fine-tune from v13.
4. Random table obstacles: need a real perception input (e.g. anything sticking up from the table in the depth
   image), so a new actor input (DESIGN.md table) and a longer training.

## 6. Scripts and files (where things are)
- **Task code:** `src/g1pp/tasks/pick_place/`
  - `env_cfg.py`: everything — observations, actions (`ARM_MAX_VEL`), DR events, rewards, layouts
    (`NARROW_LAYOUT` / `WIDE_LAYOUT`), sim settings.
  - v17: `mdp.object_shapes` (events), `common.object_support_half` / `plate_half`, slip in `mdp/pusher.cube_pusher`;
    eval `scripts/dev/check_v17.py`.
  - `rl_cfg.py`: PPO settings.
  - `mdp/`:
    - `observations.py`: actor perception term; critic-only privileged term.
    - `actions.py`: rate-limited arm, rate-limited grasp synergy, held joints.
    - `rewards.py`, `common.py`: reward quantities, the `carried` latch.
    - `events.py`: random layout.
    - `pusher.py` (v13): MuJoCo wrapper of the moving-cube world (wrench on the cube, mocap pusher capsule, pusher
      colour, push curriculum term, critic push state).
    - `scene.py`: table, cube, plate, `pusher_spec` (visual-only capsule).
- **Safety / real-robot tools (2026-12-11):** `src/g1pp/safety.py` (runtime safety monitor + torch FK),
  `scripts/dev/check_safety.py` (calibration, false trips, injected faults, arm contact tally),
  `scripts/real/record_d435.py`, `scripts/real/log_robot_state.py`, `docs/real_recording_protocol.md` (untested).
    - `terminations.py`.
- **Robot and perception:**
  - `src/g1pp/robot.py`: G1+Dex3 actuators, PD gains, command delay (`CMD_DELAY_STEPS`), keyframe, hand synergy.
  - `src/g1pp/assets/build_g1_dex3.py`: builds the MJCF in `assets/g1_dex3/` (Menagerie G1 + Dex3, D435 camera).
  - `src/g1pp/perception.py`: **shared sim/real perception** plus the sim noise model and estimate tracker.
  - `src/g1pp/pusher_core.py` (v13): **moving-cube world model**, pure torch, shared by MuJoCo and the Isaac
    evaluator (stages, triggers, target planning, force controller, pusher pose).
  - `src/g1pp/imu.py`: gravity filter from raw gyro + accelerometer (shared sim/real) and the sim IMU noise.
  - `src/g1pp/calib.py`: **head-camera hand-eye calibration** (green wrist marker, FK, Umeyama fit; shared sim/real);
    `src/g1pp/calib_poses.json`: the 24 arm poses to visit.
- **Scripts:**
  - `scripts/train.sh <run> <gpus> [args]`: launches training (multi-GPU). Resume with
    `--agent.resume True --agent.load-run <dir> --agent.load-checkpoint model_N.pt`.
  - `scripts/eval.py --run <dir> --checkpoint model_N.pt --num_envs 256 --video 6 --name <run>_it<N>_<what>`:
    - success, at-end, grasp, lift, fell, dropped rates;
    - success by region;
    - time to success;
    - peak joint speed;
    - one mp4 in `output/video/` with 6 random layouts, each clip stopping 1.5 s after success;
  - `scripts/export_policy.py --run <dir> --checkpoint model_N.pt` writes `policy.onnx` and `deploy_spec.json` into `<run>/export/`. Preserve each checkpoint’s export before exporting another there.
  - `scripts/real/` (real robot, offline on recorded data): `calibrate_camera.py` (camera extrinsic from the wrist marker),
    `check_perception.py` (masks, positions vs tape, colour statistics, threshold suggestion).
  - `scripts/dev/`:
    - `check_pusher.py --run <dir> --checkpoint model_N.pt --level 0..4 [--num_envs 384] [--frames <dir>]` (v13):
      moving-cube eval at a fixed stage: success (pushed / not pushed), falls, how far the cube really moved, tipping,
      camera position and velocity estimate error while pushing. The v13 benchmark script.
    - `grow_checkpoint.py --src --dst --actor_insert POS:N:STD [--critic_insert ...]` (v13): copy a checkpoint and add
      zero-weight input columns (warm start with new inputs, behaviour unchanged; never writes the source).
    - `check_balance.py`: push test of the balance-controller emulation (signs, gains, leg stiffness).
    - `check_calibration.py screen|calib`: marker placement and pose list; calibration with a wrong camera mount.
    - `make_real_format_frames.py`: sim frames in the recorded-real format (tests `check_perception.py`).
    - `check_visibility.py`: camera visibility over the layout.
    - `speed_trace.py`: per-joint speeds of a checkpoint.
    - `grasp_test.py`, `hand_synergy.py`, `render_hand.py`: hand.
    - `profile_step.py`: throughput.
    - `probe_rgb_imu.py`: checks the raw-sensor actor pipeline (mask precision/recall against labels rendered only
      for this check, estimate error, gravity estimate error) and writes `output/dev/probe_rgb.png`.
    - `record_rollout.py`: MuJoCo rollouts with start states → `output/replay/mujoco_rollout.npz` (input for the
      paired Isaac tests).
    - `kin_check_mujoco.py`, `props_mujoco.py`, `contact_depth.py`, `perception_bias_mujoco.py`: MuJoCo halves of the
      engine cross-checks.
    - `check_start_pose.py`: for each start blend, the fraction of starts with the arm in or touching the table.
  - `scripts/eval.py --start mix|ready|down [--start_noise R]`: start-pose test (training mix, ready only, arm
    hanging only). v13: `--push_level k [--p_static p]` (0 = static cube).
- **Isaac** (`scripts/isaac/`, run with `scripts/isaac/run.sh <script> ...`; the exact commands are in each docstring):
  - `run_policy.py --export <run>/export --num_envs 64 [--noise] [--video 6 --name <n>]`: the zero-shot test.
    Writes `output/isaac/<n>.json` and `output/video/<n>.mp4`. Diagnostics: `--init_from` (start from MuJoCo states),
    `--init_parts`, `--no_delay`, `--frame_period`, `--latency`, `--dump`. v13: `--push_level k` (same push world via
    PhysX external force + kinematic visual capsule; "touch" = hand within 5 cm), `--appearance_from <spec>` (colour
    ranges of another export, e.g. v11b for comparable cube visibility), `--zero_cube_vel` (ablation), velocity-input
    stats in the JSON (`cube_velocity_input`). Reads `perception.cube_velocity` from the spec.
  - `replay_rollout.py`: open-loop replay of MuJoCo PD targets → `output/replay/isaac_replay_report.json`.
  - `convert_robot.py`, `inspect_usd.py`, `kin_check_isaac.py`, `collider_check.py`, `props_check.py`: model
    conversion and static checks (reports in `output/isaac/`).
- **Videos:** `output/video/`
  - `v3_it800_first_success_narrow_layout.mp4`: first success, fast.
  - `v4_it1000_wide_layout.mp4`: wide random layout.
  - `v6_it1200_speed_limited.mp4`: speed-limited.
  - `isaac_v6_it1200_zero_shot.mp4`: the same policy in native Isaac (PhysX + RTX), zero-shot.
  - `v7b_it1800_start_arm_down.mp4`: starts with the arm hanging at the side (no move-to-ready script).
  - `v8b_it2600_raw_sensors_arm_down.mp4`: raw sensors only; the inset shows the camera-model colour image and depth
    with the robot's own masks.
  - `v11b_it3400_isaac_speed075.mp4`, `v12_it3800_isaac_speed075.mp4`: Isaac at deploy speed 0.75.
  - `v13_it4400_mujoco_push4.mp4`, `v13_it4400_isaac_push4.mp4`: **current policy**, the cube pushed elsewhere
    (stage 4) by a hand/stick while the robot reaches, in MuJoCo and Isaac (Isaac 8/8 success).
- **Docs:** `docs/DESIGN.md` (sim-to-real contract), `README.md`, `CLAUDE.md`.

## 7. Runs (newest first)
| Run | Change | Result |
|---|---|---|
| GRU distill `2026-12-12_04-52_gru_distill_v17b` (done 06:05; actor kept) | Stage 4: DAgger distillation (`scripts/dev/distill_gru.py`) of v17b `model_5400` into a GRU-256 actor (same 63 inputs), v17 world, 4096 envs, 300 it; then PPO fine-tune with task `-V17-GRU` | it11: behaviour loss 2.29 → 1.91, no NaN, 14 s/it (shares GPU 1 with the v18 eval). Push curriculum restarts at level 2 (it follows the student's success) it231 (05:49): behaviour loss 0.22, push level 4 reached, success reward 3.3 (teacher ~4), 15.7 s/it, ends ~06:05 **Distilled GRU, no fine-tune, MuJoCo L4 3×128: 78.1% (80.5 / 78.9 / 75.0), at end 71.6, fell 2.3, not_lifted 7.8** (v17b same day 75.8 / 71.6, not_lifted 12.2): distillation works. v17 world, 512 envs, one episode: success 48–52%, fell 2.5–2.9% whether run deterministic, stochastic or through PPO `act` + `process_env_step` (temporary script, deleted) |
| GRU fine-tune `gru_ft_v17b` (06:06, deleted) | PPO from the distilled GRU, lr 5e-4 adaptive (the fresh optimizer saved by `distill_gru.py`) | **Collapsed at once**: success reward 0.04–0.16 by it5410–5450, falls 1.2–1.5 per iteration. A diagnostic with `--agent.algorithm.learning-rate 1e-9 --schedule fixed` was worse (falls 17–27): the resumed optimizer state restores its saved lr (5e-4), so the CLI lr is ignored on resume. Rollouts are fine (see the row above), so the PPO updates at 5e-4 wreck the GRU. Lesson: on resume, set the lr in the checkpoint's `optimizer_state_dict` |
| GRU-DR `gru_dr` (10:00, finished ~12:25 at it6998) | Stage 4b: PPO from GRU `model_6199` in the v17 world + `dyn_dr` (task `-V17-GRU-DR`; section 2g Stage 4b), lr 1e-5 fixed, entropy 0, 800 it | started; it6207 running it6211 (09:56): success reward ramping 0.7 → 2.0 (episodes still filling), falls 0.19–0.34, 15.3 s/it (shares GPU 1 with the last Isaac runs) it6319 (10:21): success reward 3.3–3.8, falls 0.09–0.34, 10.2 s/it; ends ~12:15. Quick Isaac clean check of `model_6400` queued (`pp_grudrq`) it6463 (10:51): success reward 3.5–4.0, falls 0.16–0.31. **Isaac clean s0, `model_6400`: 56/64 (end 56, fell 0)** vs GRU 6199 52 (end 52) and v17b 63 (end 61) on the same seed in the previous session: DR helps; s1 49/64 (end 48) → **pooled clean 105/128** (GRU 6199 100, v17b 119). it6639 (11:21): success reward 3.9–4.1, falls 0.16–0.44; ends ~12:25. Final paired eval queued (`pp_grudrfinal`, `output/dev/gru/final_dr_eval.sh`, results `output/dev/gru/final_dr/`) it6815 (11:51, status-only check per the user's 11:45 instruction): success reward 3.5–4.1, falls 0.19–0.28; ends ~12:25 it6991 (12:21, status only): finishing; comparison starts by itself after it Screen (MuJoCo L4 2×256): 6600 73.8, 6800 74.0, **6998 74.6** (GRU 6199 77.7: DR costs ~3 points in MuJoCo). **Isaac same session (12:50), GRU-DR 6998 / v17b:** clean 112 / 119 of 128 (end 108 / 117; old GRU 100 / 119), noise s0 37 / 45 (end 36 / 42); noise s1 47 / 51 → **noise pooled 84 / 96 (end 81 / 92)**. MuJoCo pair (3×128), GRU-DR / v17b: L4 75.3 / 78.6, L0 77.1 / 79.2, clean 80.7 / 82.8, v17 world 46.9 / 53.9; not_lifted 10.2 / 10.4. **Final: not adopted** (worse everywhere; DR narrowed the Isaac clean gap from 19 to 7 but cost the GRU its MuJoCo edge, including the lower not_lifted). Run dir deleted 2026-12-12 (clean-up) |
| GRU fine-tune `gru_ft_lr1e-5` (06:35, finished ~09:10 at it6199) | Same, from a copy of the distilled checkpoint with optimizer lr 1e-5 (`2026-12-12_06-50_gru_distill_v17b_lr1e-5`, deleted 2026-12-12: re-creatable), schedule fixed, entropy 0, 800 it | it5424: success reward 2.1 → 3.0–3.5, falls 0.13–0.53, value loss 7.4–8.2: stable. Isaac test of the distilled GRU running (tmux `pp_gru_isaac`, export `2026-12-12_04-52_gru_distill_v17b/export`, clean/noise × 2 seeds) it5460 (06:51): success reward 3.3–4.1 (distillation end 3.3), falls 0.06–0.38: improving. Isaac distilled GRU clean s0: 79.7% (end 76.6, fell 4.7%; v17b same seed 95.3%): worse in Isaac so far, more runs pending **Isaac distilled GRU (2×64, push 4; v17b same session in brackets):** clean 101/128, end 97, fell 2.3% (116, 115, 0); noise 88/128, end 87, fell 2.3% (92, 87, 3.9%). Clean is 15 points worse, noise about equal. it5596 (07:21): success reward 2.9–3.7, falls 0.19–0.34. Test queued (`pp_gruclean`, `output/dev/gru/clean.sh`): new opt-in `check_pusher.py --clean` (no actor sensor noise: corruption, IMU, camera model; default unchanged) to see if the GRU's gap is about clean inputs; v17b clean MuJoCo L4 s1 = 90.6% (noisy ~76–80%, Isaac clean 90.6%). Then Isaac clean for fine-tune `model_5600` **MuJoCo clean L4 (3×128), GRU distilled / v17b:** 84.1 / 85.4 (end 77.9 / 81.2), not_lifted 7.6 / 6.0%: about equal, so the Isaac clean gap is a MuJoCo→Isaac transfer gap of the GRU, not clean inputs. **Isaac clean, fine-tune `model_5600`:** 108/128 (end 107, fell 0.8%), up from the distilled 101 (97); v17b 116 (115) in an earlier session. it5724 (07:51): success reward 3.1–4.1, falls 0.13–0.41. Fine-tune continues to 6200 (~09:30); final paired Isaac + MuJoCo eval then it6080 (08:51): success reward 3.6–4.1, falls 0.31–0.41; ends ~09:10 Screen (MuJoCo L4, 2×256): 5800 73.2, 6000 77.0, **6199 77.7** (end 74.0) → final paired eval of 6199 vs v17b running (`pp_grufinal`, `output/dev/gru/final/`). Deleted 5400 (copy) and 5800 **Final paired (09:50, same session), GRU 6199 / v17b 5400, MuJoCo 3×128:** L4 82.0 / 78.6 (end 76.8 / 74.5, not_lifted 4.7 / 8.3), L0 76.0 / 81.2 (end 72.7 / 76.6), clean L4 83.6 / 82.6 (fell 4.2 / 2.3), v17 world 53.1 / 49.5. **Isaac seed 0 (64 each):** clean 52 / 63 (end 52 / 61), noise 36 / 44 (end 34 / 38). Mixed in MuJoCo, clearly worse in Isaac (the transfer test): not adoptable so far. Isaac clean s1: 48 / 56 (end 46 / 54) → **Isaac pooled (2×64): clean 100 / 119 (end 98 / 115), noise 80 / 94 (end 78 / 87). Final: GRU 6199 not adopted.** Kept `model_6199` + `export_6199` (start of `gru_dr`); deleted 5600, 6000, export_5600 |
| v18 `v18_grasp` (2026-12-12, restarted 02:10 after the NaN fix, finished 04:27 at it6199) | From v17b `model_5400`, task `-V18`: + `close_far` / `grasp_slip` penalties (section 2g), entropy 0, 800 it | it5416: running, terms active (close_far −0.06, grasp_slip −0.05 per episode), success reward 3.0. **Crashed ~it5430: NaN in critic obs again** (reward terms cannot cause obs NaN → the v17 NaN cause was not only the slip). **Root cause found** (`output/dev/nan_debug/find_nan.py`, 4096 envs, step 3192): a rare physics blow-up in one env (a standing cylinder rolling at 11 rad/s; ~1 per 13M env-steps) is reset correctly by the `nan` termination, but the pusher's critic term reads the per-step cached task quantities computed **before** the reset, so it returns NaN → rsl_rl aborts. Fix: `nan_to_num` on that critic term (identical when finite; critic only). The first v17 slip fix was real (flung objects) but not this cause. Crashed run deleted; **restarted 02:10 as `2026-12-12_02-10-09_v18_grasp`** (from v17b 5400, to it6200). it5464 (02:21): past the old crash point, nan 0, success reward 3.97, close_far −0.058, grasp_slip −0.054, drops 2.25, falls 0.34, std 0.16, 9.95 s/it it5644 (02:51): success 4.06, close_far −0.054, grasp_slip −0.052 (barely moving), falls 0.41, std 0.13. Quick eval `model_5600` (MuJoCo L4 3×128): 82.0% (v17b 81.5), still placed at end 77.6%, not_lifted 6.8% (= v17b), fell 0.5% (v17b 2.1); grasp diag s1 (256): not lifted 7.0% vs v17b 12.1%, success 79.7 vs 76.6, close attempts 1.33 vs 0.97 (more retries), but failed grasps still close ~3.7 cm out and slip below 3 cm: inconclusive, keep training it5992 (03:51): success reward 3.4–3.6 (from 4.0), penalties flat. it6172 (04:21): success reward 3.44, grasp 0.45, lift 1.25, grasp_slip −0.066, drops 1.75, falls 0.09, no NaN; ends ~04:26, paired eval queued (`pp_v18eval`) **Paired MuJoCo (05:20, same session, 3×128; v18 `model_6000` / v17b 5400):** L4 79.4 / 75.8 (at end 75.8 / 71.6), L0 74.0 / 77.1 (end 71.1 / 71.9), not_lifted L4 10.9 / 12.2, L0 10.9 / 9.9; falls 1.3 / 1.8, 0.8 / 1.8; v17 world 46.1 (2 seeds) / 49.7 (step12). Screen (2×256, L4): 5800 75.2, 6000 76.2, 6199 75.2. **Verdict: not better everywhere (better pushed, worse static and v17 world, not_lifted unchanged): v18 not adopted, v17b 5400 stays the lead.** The secure-grasp penalties did not fix the shallow grasp. Note v17b L4 was 81.5 in step12 and 75.8 here (same seeds): ±3–6 points between sessions, so only same-session pairs count. **Isaac pair (same session, 2×64, push 4, v17b / v18):** clean 116/128 (end 115, fell 0) / 115/128 (end 110, fell 4.7%); noise 92/128 (end 87, fell 3.9%) / 90/128 (end 84, fell 7.8%). v17b clean s0 95.3% vs step12 89.1%: the Isaac executor's MLP path is intact. **Final: v18 not adopted** (no gain anywhere that holds, more falls in Isaac). Run dir deleted 2026-12-12 (clean-up) |
| v17b `v17b_real` (2026-12-11 21:42, stopped it5536 by the user, decision later) | From v17 `model_5000`, mass-scaled slip that stops when the object is free; to it6300 | it5012 (21:45): running, 10 s/it. it5196 (22:16): success 3.97 (v17 it5135: 3.94), drops 1.75 (was 2.0), falls 0.28, nan 0, std 0.20, push level 4: healthy, no crash. it5376 (22:46): success 3.78 (flat since it5100), drops 2.09, falls 0.38, std 0.17 (shrinking). Eval `model_5200` (3×128): success 51.6 / 54.7 / 58.6 (pooled 55% vs v15 zero-shot ~50%); block 66–73, standing cylinder 24–44 (no gain), lying 10–44; dropped 23–27% (standing cylinders 48–68%, lying 64–70%, blocks ≤9%). Gain is blocks only; cylinders roll off the table |
| v17 `v17_real` (2026-12-11, crashed it5136; `model_5000` kept as the v17b start) | From v15 `model_4799` (read-only), task `-V17`: camera AE lag / blur / depth warp, blocks + cylinders, plate 12–20 cm, mid-carry slips (section 2g), entropy 0, 1500 it | it4819 (20:24): success reward 3.4, drops 2.06, falls 0.31, 9.9 s/it (new objects; v15 zero-shot in this world 48–51%) it4923 (20:41): success 3.2, drops 1.94, falls 0.13, push level 4, std 0.25, reward 108, 10.0 s/it: healthy, early it5103 (21:10): success 3.6 (rising), drops 2.06, falls 0.34, std 0.21, 9.9 s/it; eval `model_5000` pooled 46% (v15 zero-shot 48–51%). **Crashed it5136: NaN in critic obs** (slip flung light objects; fixed, section 2g) → v17b. `model_4800` deleted |
| v16 `v16_safe` (2026-12-11, stopped, deleted) | From v15 final: pusher withdraws 0.5 s after a push + hand-pusher clearance penalty (−1, then −10) | **Negative**: hand inside the pusher 52% vs v15 43% (`--withdraw 0.5`); the actor cannot see the pusher (section 2f) |
| **v15 `v15_bodysafe`** (2026-12-11, 400 it; **final `model_4799`**) | From v13 4400, corrected timing; rewards + `arm_body` (right arm vs own body force) and `torque_sat` (arm torque near the limit) | MuJoCo 3×128: moving 76.3 / static 77.9 (4400: 78.4 / 79.2, equal); Isaac self-col 2×64 clean 85.2 / noise 65.6 (4400: 86.7 / 64.8); arm-body contact 40% → 2% of steps, torque saturation gone. **Final policy** |
| v14a / v14b (2026-12-11, 400 it, deleted) | Matched camera-timing control: corrected vs original v13 timing, from v13 4400 | Equal (77.6/77.6 vs 77.9/78.9 vs 4400 78.4/79.2): timing fix costs nothing, more PPO gained nothing |
| v13 (stopped it5224; `model_4400`, previous final) | **Moving cube** (user request 2026-12-05: harder task, adaptive, still no simulator in the actor). From v12 `model_3800` via `scripts/dev/grow_checkpoint.py` (zero-weight columns for the new inputs: behaviour identical at the start). World: `mdp/pusher.py`, a force-limited push (≤5 N, velocity controller + anti-tip torque) toward a target while the robot reaches, stops when the robot touches the cube; visual-only pusher capsule (skin hand or neutral stick) behind the cube, seen by the camera. Adaptive curriculum (`Curriculum/push/level`): 30% static episodes; stage 1 short push along the approach, 2 any direction, 3 longer sideways/back, 4 anywhere else in reach, not along the approach (≥12 cm, 0.2–0.4 m/s, ≤2 moves); level +1 when stage-L success ≥ 0.85× static success (1500 episodes). Actor: + cube velocity from consecutive camera estimates (63 inputs; DESIGN.md table). Critic: + push state (5). v12 baseline (`scripts/dev/check_pusher.py`, 128 envs): level 3 78.1%, level 4 73.4% (cube moved 10 cm p50, 18 cm p90 before the robot touches it), static ~69–74%; pushes never tip the cube; camera velocity error p50 0.16 m/s at true 0.26 m/s (latency + occlusion by the hand) | started 18:35, 2500 iterations max, entropy 0, ~9.3 s/it. it3812: level 1 passed immediately → level 2. Push logic moved to `src/g1pp/pusher_core.py` (pure torch, shared with Isaac; same numbers). Isaac evaluator: `--push_level k` (force via PhysX external force, visual kinematic capsule without collider, hand contact = hand within 5 cm), cube velocity from the spec. Isaac smoke test, v12 (grown) at stage 4, 32 envs, clean: 62.5%, cube moved 16 cm p50 before the grasp (`output/isaac/isaac_v13init_push4_smoke.json`). it3880 (18:50): level 3 (stage-2 success 0.73 = static 0.73), success reward 6.5, falls 0.34, drops 0.09, std 0.34. it3884 (18:54): level 3, success reward 6.4–7.2 (v12 end 6.8–7.3), reach 0.71, lift 2.0, release 1.7, falls 0.13–0.41 (same band as v12), drops 0.03–0.22, std 0.34, 9 s/it (13.5 s while my Isaac/MuJoCo checks shared GPU 1). it3976 (19:08): **level 4 reached** (~it3930; stage-3 success 0.72 ≈ static 0.75), latest window stage-4 0.75 vs static 0.77; success reward 6.2–7.2, falls 0.06–0.38, drops 0.09, std 0.32. Eval `model_4000` (128 envs, `check_pusher.py`): stage 4 71.1% (v12 71.1–73.4%; cube moved 17 cm p50 before grasp), static 77.3% (v12 same script 71.9%), fell 3.9% / 2.3%: no stage-4 gain yet. it4092 (19:28): level 4, training windows stage-4 0.75–0.77 vs static 0.76–0.77 (equal), success reward 6.2–7.0, falls 0.06–0.22 (lower), drops 0.06–0.25, std 0.31–0.32; stable. it4224 (19:48): level 4, windows stage-4 0.75–0.78 vs static 0.76–0.78, success reward 6.4–7.5 (rising a little), reach 0.69–0.79, falls 0.09–0.38, drops 0.03–0.25, std 0.31. Eval `model_4200` (128): stage 4 73.4% (v12 71.1–73.4%; cube moved 19 cm p50), static 79.7% (v12 71.9%), fell 3.1% / 4.7%. Static gain looks real, stage 4 only slightly; confirm with more envs at `model_4400`. it4352 (20:08): level 4, windows stage-4 0.75–0.77 vs static 0.77–0.79, success reward 6.7–7.5, falls 0.13–0.41, drops 0.06–0.25, std 0.30. **Paired MuJoCo eval, 384 envs, `model_4400` vs v12: stage 4 82.6% vs 71.1% (fell 3.1% / 1.8%; cube moved 17 cm p50 before the grasp), static 82.0% vs 76.3% (fell 1.6% / 2.1%): first real gain (+11.5 moving, +5.7 static).** Export `export_4400`; paired Isaac (64 envs, push 4 / static, clean / noise) and videos (MuJoCo + Isaac) running in tmux `pp_v13eval` (`output/dev/v13_it4400_eval.log`). it4456 (20:28): level 4, windows stage-4 0.75–0.78 vs static 0.76–0.78, success reward 6.6–7.0, falls 0.13–0.25, drops 0.03–0.22, std 0.29; 14 s/it while the Isaac tests share GPU 1. it4540 (20:48): windows stage-4 0.77–0.79 vs static 0.76–0.78, success reward 7.0–7.3, falls 0.13–0.31, drops 0.06–0.19, std 0.29. **Isaac (64, clean, v12/v13 spec colours incl. pale cubes), paired:** push 4: v13 64.1% vs v12 68.8%; static v13 60.9% (v12 pending). Not a policy gap: in these runs the cube is never detected in 25% of episodes (pale cubes are too pale in Isaac RTX; seen at start 66% vs 91% with v11b colours), success if seen at start ~81–90% for both. Queued: paired v12/v13 with v11b colours (the standard v12 Isaac condition), 2 seeds × 64, push 4 / static, clean / noise (tmux `pp_v13eval2`). it4624 (21:08): windows stage-4 0.78–0.80 vs static 0.79–0.80, success reward 6.9–7.3, falls 0.13–0.31, drops 0.09–0.28, std 0.28; ~14.5 s/it while sharing GPU 1. Isaac pale-colour batch: static v13 60.9% vs v12 65.6%, push 4 64.1% vs 68.8% (v13 ~5 points lower in both, within 64-env noise but consistent; MuJoCo says +6/+11). Suspect: the new velocity input reacting to Isaac estimate jitter. Added to `run_policy.py`: velocity-input stats (cube at rest / moving) and `--zero_cube_vel` ablation. it4708 (21:28): windows stage-4 0.77–0.80 vs static 0.78–0.79, success reward 6.6–7.4, falls 0.13–0.34, drops 0.06–0.22, std 0.27; flat since ~it4500. Isaac pale-colour batch with `--noise`: push 4 v13 48.4% vs v12 43.8%; static v13 51.6% (v12 pending); velocity input with the cube at rest p50 0 / p90 0.085 m/s (moving p50 0.11): small jitter. So far Isaac v12 ≈ v13 within noise (each 64-env Isaac run ~10 min with training on the same GPU). it4812 (21:48): flat (windows stage-4 0.78, static 0.77–0.79, success reward 6.4–7.6, falls 0.09–0.28, drops 0.06–0.19, std 0.26). Pale-colour batch done (64 each, v13 / v12): clean push 4 64.1 / 68.8, static 60.9 / 65.6; noise push 4 48.4 / 43.8, static 51.6 / 43.8: mean 56.3 vs 55.5, equal (both limited by undetected pale cubes). Evaluator check: original v12 Isaac test rerun with the current script (v11b colours, static, clean) 84.4% (earlier 81.3%), so pusher/velocity code changes nothing for the old export. **Standard v11b colours: v13 `model_4400` push 4 clean 87.5% (pushed 86%), fell 0%**; paired v12 + other conditions still running (`pp_v13eval2`). Videos: `output/video/v13_it4400_mujoco_push4.mp4` (pusher visible sliding the cube), `output/video/v13_it4400_isaac_push4.mp4` (8 envs, v13 spec colours). it4888 (22:08): flat (windows 0.77–0.79 both, success reward 6.6–7.3, falls 0–0.31, drops 0.06–0.22, std 0.26); `model_4800` saved. Isaac v11b colours, clean, push 4, seed 0: v13 87.5% vs v12 85.9% (fell 0 / 1.6%): about equal in Isaac (v12 already copes with moved cubes there). it4972 (22:28): flat (windows 0.76–0.78, success reward 6.4–7.5, falls 0.09–0.34, drops 0.06–0.22, std 0.26). Isaac push 4 clean v11b colours, seed 1: v13 79.7% (fell 7.8%) vs v12 87.5% (fell 0); pooled 2×64: **v13 83.6% vs v12 86.7%**: no Isaac gain from v13 yet, falls slightly higher. it5056 (22:48): flat for ~600 it (windows 0.75–0.77, success reward 6.1–7.2, falls 0.03–0.31, drops 0–0.19, std 0.25). Isaac static clean v11b colours: v13 87.5% (s0) / 79.7% (s1, fell 7.8%), v12 79.7% (s0), s1 pending. Plan: stop at `model_5200`, pick between 4400/4800/5200 by a 384-env MuJoCo eval (stage 4 + static). it5140 (23:08): flat (windows 0.75–0.78, success reward 6.8–7.5, falls 0.13–0.34, drops 0.06–0.22, std 0.25). Isaac clean v11b colours, 2×64 pooled, v13 / v12: static 83.6 / 81.3, push 4 83.6 / 86.7 (overall 83.6 vs 84.0: equal); v13 falls 3.9% vs 1.2%. Noise runs in progress (v13 push 4 s0: 65.6%). **Stopped at it5224 (23:28)**: flat since ~it4500 (last 30 it: success reward 6.9, falls 0.21, drops 0.10). Checkpoint pick running (`pp_v13pick`: 4400 / 4800 / 5200 × stage 4 / static, 384 envs, `output/dev/v13_pick.log`). Mistake: `tmux kill-session -t pp_v13` prefix-matched and killed `pp_v13eval2`; its 5 missing noise runs are re-queued in `pp_v13eval3` (use `-t =name` for exact matches). **Checkpoint pick (23:48, MuJoCo 384 envs, stage 4 / static, fell):** 4400 76.8 / 78.1 (1.6 / 2.9%; the earlier 82.6 at 384 envs shows ±4 points run-to-run), **4800 79.9 / 79.2 (1.8 / 1.3%)**, 5200 79.7 / 77.9 (2.1 / 2.3%); v12 71.1 / 76.3. **Final v13: `model_4800`** (+9 moving, +3 static over v12 in MuJoCo). Deleted 3800 (copy; original kept in `v13_init`), 4000, 4200, 4600, 5000, 5200; kept 4400 (paired Isaac tests) and 4800. Isaac re-runs (noise, 64): v12 push 4 s1 62.5%; static v13 70.3 / 70.3% vs v12 62.5% (s0) … Queued (`pp_v13final`): export 4800 → `export_4800`, paired Isaac 2 seeds × push 4 / static × clean / noise, videos MuJoCo + Isaac. 00:08: Isaac batch for 4400 complete. **Pooled 2×64 (v11b colours), v13 4400 / v12: clean static 83.6 / 81.3, clean push 4 83.6 / 86.7, noise static 70.3 / 63.3, noise push 4 64.8 / 63.3; mean 75.6 / 73.6; falls 2.7% / 2.0%** (v13 falls concentrated in seed 1 clean: 7.8%). 4800 Isaac pooled: clean static 78.9, clean push 4 84.4, noise static 64.1, noise push 4 71.9; mean 74.8; **falls 5.7%** (v13 4400 2.7%, v12 2.0%). **Final v13: `model_4400`** (MuJoCo 4400 ≈ 4800 within the ±4-point run-to-run noise; in Isaac 4400 has the best mean, 75.6%, and half the falls of 4800). `export/` = `export_4400`; deleted `model_4800` and its export; videos `output/video/v13_it4400_mujoco_push4.mp4`, `output/video/v13_it4400_isaac_push4.mp4` (v11b colours, 8 envs: 8/8 success, pusher visible). Temporary eval scripts/logs deleted; 20-min check cron removed. Lessons: `tmux kill-session -t name` prefix-matches (use `=name`); `pkill -f <pattern>` inside `ssh "..."` kills the ssh shell itself when the pattern is in the command line |
| v12 (stopped it4091; **final: `model_3800`**) | From v11b it3400, entropy 0, max 1500 more iterations. Three sim improvements, world and rewards only (actor inputs unchanged): **(1) pale cubes**: cube colour DR sat 0.3–0.95, val 0.45–0.95, hue ±15 (was 0.55 / 0.55 / ±12). `scripts/dev/check_detection.py` showed the Isaac noise gap is pale cubes: MuJoCo with sat 0.3–0.6 gives v11b seen-at-start 59%, success 72%, 44% if not seen at start, the same as Isaac `--noise` (64%, 72%, 52%). **(2) centred placement**: success and release need the cube within 4 cm of the plate centre (was 6.5 cm); `scripts/dev/check_grasp_place.py`: 15% of v11b successes were >4 cm (max 6 cm), and the Isaac video failure was a cube tipped half off the edge. **(3) centred grasp**: v11b carried the cube 2.5 cm towards the middle finger (index finger on its edge; thumb+fingers contact 99% of carry time). `right_grasp` site moved from (0.135, 0.03, 0) to (0.109, 0.061, 0) in the wrist frame (midway between index and middle, at the depth cubes sit) and a `reach_fine` term (std 2 cm, weight 1). Isaac evaluator: same site, same success rule (old one kept as `success_loose_pre_v12`), `--appearance_from <spec>` for paired colour ranges. Baseline under v12 rules (MuJoCo, 128, mix): v11b `model_3400` 74.2% | started 12:04. it3411: success reward 3.1 (strict rule), reach_fine 0.35. it3506 (12:21): success 6.4–6.8 (rising fast), reach_fine 0.68, release 1.7, falls 0.19–0.34 (a bit above v11b's 0.06–0.25, watch), drops 0.03–0.09, std 0.39–0.40. it3646 (12:41): success 6.3–7.3, reach_fine 0.64–0.72, falls 0.12–0.34, drops 0–0.09, std 0.37; eval `model_3600` (128, v12 rules): mix 72.7% / down 73.4%, fell 0% / 2.3% (v11b baseline 74.2% mix: not better yet). Placement: all successes ≤4.0 cm (p50 1.75), but 12/128 still left on the plate off-centre (4.5 cm, not success). Grasp: still 2.35 cm towards the middle finger (unchanged; the new site only re-centred x/y), thumb+fingers 100%. Why (13:05, `check_grasp_place.py` + close-up renders): during carry the wrist z axis is ~vertical (0.9), so index is the upper finger and middle the lower one. The grip is a fingertip pinch on the cube's upper half: thumb at the height of the cube's top edge, index finger over the top, cube sometimes hanging tilted. Fully centring between index and middle would put the lower finger into the table (finger spacing 5.7 cm vs a 5 cm cube resting on it), but the reward does push the hand lower, which moves the thumb onto the cube face; up to ~1.5 cm lower is possible. it3776 (13:01): success 6.8–7.4, reach_fine ~0.7 (flat), falls 0.19–0.25, drops 0.09–0.19, std 0.35. Checking the in-hand offset at `model_3800`/`4000`; if it does not move, a properly centred grasp needs a different hand orientation (wrist turned 90°, fingers side by side), a bigger change. it3906 (13:21): success 6.7–6.9 (flat since ~it3650), reach_fine 0.65–0.67, falls 0.09–0.22, drops 0.03–0.06, std 0.35; eval `model_3800` (128, v12 rules): mix 68.8% / down 74.2%, fell 2.3% / 1.6% (not better than v11b's 74.2% mix). Placement OK (all successes ≤3.8 cm; 5 left off-centre at ~5.5 cm). Grasp offset unchanged (z −2.41 cm, wrist z 0.91 up): `reach_fine` does not change the grasp. Isaac test of `model_3800` (v11b colour ranges, `--appearance_from`) and paired MuJoCo pale-cube test running. it3996 (13:41): success 6.8–7.3, reach_fine ~0.69, falls 0.22–0.25, drops 0.06–0.09, std 0.34 (flat). Isaac `--noise` `model_3800` (64, speed 0.75): strict success 71.9%, old rule 81.3% (v11b old rule 71.9%), fell 3.1%; cube seen at start 64%, success if not seen 52% (same as v11b: the not-seen case did not improve). v11b rerun with the new evaluator (strict rule) queued for the paired comparison. Isaac clean `model_3800`: strict 81.3%, old rule 92.2% (v11b old rule 93.8%), fell 0%. MuJoCo pale cubes (sat 0.3–0.6, strict rule, `check_detection.py`): v11b 57.0% (if not seen at start 28.8%) → v12 `model_3800` 65.6% (46.9%): the pale-cube training helps in MuJoCo. Paired Isaac (64, speed 0.75, same evaluator and colours), strict / old rule: **noise** v11b 64.1% / 73.4% → v12 `model_3800` **71.9% / 81.3%**; **clean** v11b 78.1% / 95.3% → v12 81.3% / 92.2%; not seen at start (noise) 43% → 52%. v12 is better, mainly with noise. In Isaac ~11–17% of placements land 4–6.5 cm from the plate centre (MuJoCo ~4%): Isaac perception bias (cube estimate −1.2, +0.6 cm in xy). it4091 (14:01): falls rising (last 40 iterations ~0.43 vs ~0.25 before), success 6.2–6.5, std 0.32: past the peak, **stopped at it4091**. Kept `model_3800`, `model_4000` (exports in `export_3800`, `export_4000`); deleted 3400/3600. Isaac `model_4000`: noise 71.9% (79.7%), fell 6.3%; clean 87.5% (95.3%), fell 3.1%: no clearer gain, twice the falls. **Final: `model_3800`** (`v12/export`, deploy speed 0.75); `model_4000` deleted. Video (4 successes, one slow re-centring): `output/video/v12_it3800_isaac_speed075.mp4` |
| v11b (stopped it3700; `model_3400` kept as fallback) | From v11 it3200. Same as v11 plus **arm target interpolation**: the rate-limited target goes linearly from the previous command over the 20 ms control period at 500 Hz instead of a 50 Hz staircase. `scripts/dev/check_arm_damping.py` (single-joint slews at the limit, after the stance settles): peak speed / limit, staircase → interpolated: shoulder pitch 1.24 → 1.07, roll 1.40 → 1.26, yaw 1.46 → 1.15, elbow 1.31 → 1.02. Higher kd (×2, ×3) did not help, so the arm is not underdamped. Waist pitch stays ~2.3–2.6× its small 0.3 rad/s limit (sway). Isaac evaluator and export updated (interpolation, `--speed`, deploy speed scale 0.5; export used the per-env scaled limit, now fixed) | started 08:58. it3259 (09:09): success 8.6–8.8 (same as v11: the interpolation costs nothing), falls 0.09–0.16, drops 0–0.06, std 0.39–0.40, speed term −0.03. it3394 (09:29): success 8.3–8.9 (flat), falls 0.03–0.19, drops 0.03–0.13, std 0.41 (creeping; limit 0.45); eval `model_3400` (128 envs, v11 conditions): mix 86.7% / down 90.6%, fell 0.8% / 2.3%, dropped 0.8% / 0% (v11 `model_3200`: 93.0% / 87.5%, the same within noise). In-task p99 joint speed barely changed: shoulders/elbow 1.38–1.56 rad/s (v11: 1.50–1.65), so ~1.4–1.5× the 1.0 limit remains. The interpolation fixes the single-joint overshoot but most in-task excess comes from elsewhere (body sway, contacts, coupled joints), not the target staircase. Still 1.5 rad/s is a moderate speed for the G1 arm; deploy at speed 0.5 halves it. it3431 (09:35): success 8.1, plateau since ~it3000; will eval `model_3600` and stop if no gain. it3536 (09:50): success 8.3–8.8, falls 0.16–0.19, drops 0.06–0.09, std 0.41, ep len 591, iter 8.8 s: still flat. it3676 (10:10): success 8.7, falls 0.25, drops 0.19, std 0.40; eval `model_3600`: mix 79.7% / down 90.6%, fell 3.1% / 3.9%: past the peak, run stopped at it3700. Picked `model_3400` (same as v11 `model_3200` within eval noise, and trained with the interpolation used on the robot); exported to `v11b/export`. Deleted `model_3200`/`model_3600` here, v9 `model_2800`, v10 `model_3200` |
| v11 (stopped it3336; checkpoints deleted) (run dir deleted 2026-12-12) | From v10 it3000, entropy 0, max 2000 more iterations. Real-robot fixes (section 5): balance-controller emulation, leg gains ×0.6–1.3, grasp DR (friction, contact softness, finger gains/offsets, closing speed, cube 0.03–0.25 kg), rate-limiter speed scale 0.5–1.0, `joint_speed_excess` −1, camera DR ±8 mm / ±0.02 rad. v10 zero-shot under these conditions: 85.9% | started 08:05. it3006 (08:07): first episodes only (success 1.6, falls 0.16, drops 0.19 from the early terminations), 8.8 s per iteration, `joint_speed_excess` −0.016. it3149 (08:29): success 8.2 → 8.8 (recovering), falls 0.09–0.22 (higher than v10's 0.03–0.06: soft-leg controllers; watch), drops 0–0.09, std 0.39, speed term −0.03. it3284 (08:49): success flat 8.1–8.9, falls 0.09–0.25 (not falling), std 0.39–0.40. **Eval `model_3200` (MuJoCo, 128 envs, all v11 conditions): mix 93.0% / fell 0.8% / 1.84 s; arm hanging 87.5% / fell 1.6% / 2.0 s** (v10 zero-shot under these conditions: 85.9%), so the training falls come from the stronger pushes. Joint speed p99 unchanged (~1.5× limits) even with the speed scale: the peaks are not from target slewing; investigate |
| v10 (stopped it~3900; checkpoints deleted, export kept in `v10/export`) (run dir deleted 2026-12-12) | From v9 it2800, entropy 0, max 2000 more iterations. **Lighting DR** (`mdp.lighting`: key light tilted ≤0.9 rad from any side, intensity 0.2–1.0, second light 0–0.7, warm/cool tint ±12%, specular 0–0.6) and **camera shadows**: MuJoCo probe cube detection 91.7%, plate 96%. **Balance DR** for the Isaac falls: leg/waist-roll kp, kd ×0.75–1.25, foot friction 0.4–1.2, torso/pelvis mass ×0.9–1.2, COM ±2 cm, pushes ±0.2 m/s + roll/pitch ±0.3 rad/s every 3–6 s, `pelvis_tilt` −5 → −30 | started 04:25. it2821 (04:31): success 8.7 (no drop from the harder lighting/pushes), falls 0.06, drops 0.03, std 0.38, tilt term −0.04, reward 228, 8.4 s per iteration (shadows cost almost nothing). it2961 (04:51): success 9.0 (new high), falls 0.06, drops 0.03, std 0.38, reward 233. it3101 (05:11): success 9.15, falls 0.03, drops 0.03, std 0.40, tilt term −0.02 (was −0.04). **Eval `model_3000` (MuJoCo, 128 envs, lighting DR on): mixed start 94.5% / fell 0.8% / 1.52 s; arm hanging 93.0% / fell 0% / 1.68 s** (v8b: 88.7% / 85.5–89.1%). Exported to `v10/export`; Isaac test running. it3241 (05:31): success 9.17, falls 0, drops 0.16 (one noisy batch), std 0.41 (slowly rising: limit 0.45), reward 250. **Isaac zero-shot `model_3000` (64 envs): clean 87.5% / fell 1.6% / dropped 4.7%; `--noise` 71.9% / fell 4.7%** (v8b: 78% / 9.4%, 53% / 7.8%). it3331 (05:51): trend over 45 it: success 9.2 → 8.6–8.8, falls 0.03 → 0.12–0.16, std 0.40 → 0.42 (the v8 pattern; stop if it continues). Eval `model_3200` mix 93.0% / fell 0.8%, arm hanging 95.3% / fell 1.6% (about equal to `model_3000`). it3444 (06:11): success back to 9.0–9.3, std flat at 0.42; falls noisy (0.03–0.16, two spikes 0.34–0.41 at it3384–3399). it3594 (06:31): success 8.7–9.8 (mean ~9.2), falls 0–0.22, std 0.42 → 0.40. Eval `model_3400`: mix 91.4% / fell 2.3%, arm hanging 91.4% / fell 0% (slightly below 3000/3200; within noise). it3894 (07:31): success 8.9–9.6, falls 0–0.06, std 0.39: plateau, kept running as the warm start for v11 (sim-to-real fixes, section 5) |
| v9 (stopped it2846; checkpoints deleted) (run dir deleted 2026-12-12) | From v8b it2600, entropy 0, max 1500 more iterations. Camera model with auto-exposure, `s_min` 0.3, cube DR saturation ≥0.55, plate ≥0.6 (section 2b). Goal: Isaac `--noise` close to clean without losing MuJoCo success | started 03:45. it2626 (03:49): success 8.1 (v8b was 8.4–8.6 on the old camera model), falls 0, drops 0.09, std 0.39, reward 208, 8.5 s per iteration. it2771 (04:20): success 8.7 (back at the v8b level), falls 0.03, drops 0.03, std 0.38, reward 238. 12.7 s per iteration while an Isaac diagnostic shares GPU 1. it2846: stopped, its changes continue in v10 (only `model_2800` kept) |
| v8b (done; checkpoints deleted, export kept) (run dir deleted 2026-12-12) | From v8 it2400, entropy 0 (CLI override) to stop the action-std growth | it2411 (02:15): std 0.42, success 4.5 (fresh episode stats), falls 0. it2521 (02:29): std 0.40 (falling), success 8.4, falls 0.13, drops 0.06, reward 212. it2661 (02:49): success 8.6, falls 0.06, std 0.40. Eval `model_2600` (256 envs): mix 88.7% / fell 0.4%, down 89.1% / 0.8% (falls down from 2–3%). it2801: success 8.5 (flat at 8.4–8.6 since it2351, so the plateau stop rule is met). `model_2800`: mix 89.8%, down 84.4%, ready 87.5%. Stopped. Chose `model_2600` (balanced). Final (256 envs, arm hanging, with video): 85.5%, fell 1.2%, 1.74 s. Failure seen: a washed-out plate is never detected, and then the robot does not act |
| v8 (stopped it~2500; checkpoints deleted) (run dir deleted 2026-12-12) | From v7b it1800. Actor inputs from raw sensors only: rendered colour + depth → camera model → `color_masks`; MJCF gyro + accelerometer → `GravityEstimator`; appearance DR (object, table and robot colours). v7b on these inputs zero-shot: 85% success (256 envs) | Restarted 00:30 with camera desaturation. it1816 (00:33): success 7.0, falls 0.06, drops 0.03, reward 203, 8.4 s per iteration. it1931 (00:49): success 8.5, falls 0.03, drops 0.09, reward 230, length 591, std 0.31. it2071 (01:09): success 8.0, falls 0.03, drops 0.03, std 0.35 (rising, watch). Eval `model_2000` (128 envs): mix 82.8% / fell 1.6%, down 84.4% / 0% (v7b on raw inputs zero-shot: 85%). it2211 (01:29): success 8.3, falls 0.10, std 0.38. Eval `model_2200`: mix 87.5% / fell 1.6%, down 92.2% / 1.6%: improving. it2351 (01:49): success 8.6, falls 0.06, drops 0.03, reward 234, std 0.42. it2491: std 0.47 (over the 0.45 limit). Eval `model_2400` (256 envs): mix 89.5% / fell 3.1%, down 90.6% / 2.0%, 1.6–1.8 s → v8b |
| v7b (done; checkpoints deleted) (run dir deleted 2026-12-12) | From v7 it1600. Fixed start: 50% arm hanging, 50% near the ready pose (blend ≤ 0.1), ±0.05 noise, at rest | it1611 (23:16) started, 6.9 s per iteration. it1726 (23:30): success 9.05 (v7 plateaued at 8.2), falls 0.19, drops 0.03, reward 246, length 587. it1861: success 9.07, falls 0.06. Eval `model_1800` (128 envs): mix 91.4% / fell 2.3%, down 95.3% / 0%, ready 91.4% / 0% → stop rule met, stopped. Final (256 envs, arm hanging): 93.4%, fell 0.4%, 1.84 s; video `v7b_it1800_start_arm_down.mp4`; exported |
| v7 (stopped it~1780, checkpoints deleted) (run dir deleted 2026-12-12) | From v6 it1200. Start: p=0.4 arm hanging (`ARM_DOWN`, mirrors the left arm), else a uniform joint blend ready→down. **Bug:** blends 0.2–0.8 start with the hand inside or touching the table edge (`scripts/dev/check_start_pose.py`: 100% at 0.4–0.6), about 40% of episodes, which is impossible on a robot | it1201 (22:08): success reward 3.1 (v6 ended about 9.5), robot_fell high (the new starts), 6.8 s per iteration on one GPU. it1226: success 4.5, falls 3.0 (down from 3.6), episode length 458, mean reward 132: recovering. it~1400 (22:30): success 8.0, falls 0.69, drops 0.03, length 536, reward 205, std 0.23. Eval `model_1400` (64 envs): mix 87.5% / fell 9.4%; down 96.9% / fell 6.2% (v6 from down: 38% / 54%); 2.0–2.1 s to success. it1576 (22:50): success 8.2, falls 0.47, drops 0, reward 233, length 557. it1751: success 8.2 (flat), falls 0.41. Eval `model_1600` (128 envs): mix 84.4% / fell 3.1%, down 92.2% / fell 0%. Mix < down led to the start bug → v7b |
| v6 (stopped it2976; checkpoints deleted) (run dir deleted 2026-12-12) | From v4 it1000. Hard target speed limits (waist yaw 0.5, waist pitch 0.3, shoulder/elbow 1.0, wrist 1.5 rad/s; hand closes in at least 0.4 s); command delay 2–20 ms; entropy 0.001; action_rate −0.1; joint_vel −1e-2 | `model_1200` eval: 91% success, 89% at end, 3% fell, 1.5 s to success (v4: 0.8 s). At 15:29 it was still improving (success reward 9.3, falls 0.13). it1526 (16:00): success 9.3 (flat since about it1300), falls 0.06, drops 0, action std 0.24. Iteration time 14.8 s: GPU 0 is shared with another user's job and our Isaac runs. it1621 (16:29): success 9.6, falls 0, drops 0, 17.8 s per iteration. it1721 (16:59): success 9.5 (plateau), falls 0.09, drops 0.03. `model_2800` (256 envs): 96.5% success, 0.4% fell, but faster (1.24 s); Isaac 89% clean / 87.5% noise, so no better than it1200 there. it1200 stays the baseline |
| v5 (deleted) | Penalties only (entropy, action_rate, joint_vel) | Penalties alone don't cap speed, so it was replaced by v6 |
| v4 (checkpoints deleted) (run dir deleted 2026-12-12) | From v3 it800, wide layout | `model_1000`: 95% success, 2% fell, regions 91–98%. Action std grew with entropy 0.005, so I stopped it |
| v3 (deleted) | From v2 it400. Monotone rewards after placing, plus a `release` term | First success. `model_800`: 98% on the narrow layout, but 0.8 s and jerky |
| v2 (deleted) | `carried` latch | Learned grasp, lift and carry, then plateaued hovering over the plate (reward valley) |
| v1 (deleted) | First config | Pushed the cube onto the plate (exploit) |

## 8. Environment and setup facts
- **Where to run.** Everything runs on `denver`. The local `/home/mohammad/Denver` is an sshfs mount, so run
  `ssh -o BatchMode=yes denver 'cd ~/Mohammad/pick_place && export PATH=$HOME/.local/bin:$PATH && uv run ...'`.
- **Python env.** The project `.venv` has mjlab 1.6.0, MuJoCo 3.11, mujoco_warp, rsl_rl 5.4.2 and torch 2.15+cu132.
- **Isaac.** Isaac Sim 5.1 / Isaac Lab 2.3.2 live in `~/Mohammad/isaaclab_ws/env_isaaclab` (Python 3.11, torch 2.7).
  They are **read-only**: never install into that env. If something extra is needed, make a separate env.
- **Headless MuJoCo rendering.** Use Mesa EGL via `g1pp.video.use_cpu_gl()`. EGLError tracebacks at exit are harmless.
- **Multi-GPU training.** `CUDA_VISIBLE_DEVICES=0,1 ... --gpu-ids all`.
- **Shared GPUs.** Check `nvidia-smi` first. Our tmux sessions are `pp_*`. Never touch other users' jobs.
- **`pkill -f` gotcha.** A pattern also matches the ssh shell's own command line, so the command kills itself. Use
  `pgrep` and kill by PID.

## 9. Lessons / gotchas
- **Isaac run-to-run variation comes from the renderer (Step 26, measured).** The default-RTX head RGB is never bit-identical between runs, even on the same GPU from an identical state. Physics and the policy are deterministic given their inputs, and so is the CUDA RNG. Identical runs disagree on ~20% of episode outcomes. Compare arms with repeats, never single runs. Anti-aliasing Off plus DL denoiser off removes most of it, but not all.
- **Stand stability.** All of the following were needed:
  - reset *all* joints to the keyframe;
  - stiff leg PD (hip 400–600, knee 600, ankle 700);
  - dt 2 ms (decimation 10);
  - no PD-gain DR on the legs;
  - CoM DR at ±1 cm or less.
- **G1 elbow at 0 means the forearm is horizontal.** The ready pose is right shoulder_pitch −0.1, shoulder_roll −0.5,
  elbow 0.
- **Grasp flag.** Dex3 holds the cube as a power grasp, so the flag is `fingers & (thumb | palm)` and needs the
  `palm_cube` sensor.
- **Throughput.** Four fixes:
  - pyramidal cone with impratio 1 (2.2×);
  - collision bitmasks;
  - camera rendering collision primitives (135 → 26 ms);
  - perception only on frame steps.
- **Perception outliers** come from mask bleed onto occluders. Fix: an iterated trimmed mean in depth.
- **Camera model.** mujoco_warp depth is planar, 0 means a miss, and cx = W/2 − 0.5.
- **Exploration.** init_std 0.5 works (0.8 topples the robot). For fine-tuning, use entropy 0.001.
- **Rewards.**
  - Gate late-stage rewards on actually carrying the cube (anti-push).
  - Every stage toward success must pay at least as much as the previous one (no valleys).
- **Speed.** Penalties don't cap speed; a slew-rate limit in the action does, and it transfers to the robot as-is.
- **Measuring joint speed.** Measured joint-speed peaks right after reset come from stance settling. Skip the first
  0.5 s when measuring.
- **Isaac reset: set the PD target, not only the joint state.** `write_joint_state_to_sim` without
  `set_joint_position_target` leaves the target at 0, and the first physics step yanks the robot. This cost hours
  as a fake "sim-to-sim gap". Dump and compare the first observations across engines before blaming physics.
- **Before launching.** Check edits: a broken `env_cfg.py` shows up as "task not found" in `logs/console/<run>.log`.
- **tmux targets prefix-match.** `tmux kill-session -t pp_v13` killed `pp_v13eval2` once `pp_v13` had exited. Use
  `-t =name`.
- **`pkill -f <pattern>` inside `ssh '...'`** matches the remote shell's own command line and kills it; the rest of the
  command silently never runs.
- **Eval noise.** 384-env MuJoCo evals differ by ±4 points between runs; 64-env Isaac runs more. Pair seeds, pool, and
  compare checkpoints in the same batch before calling a gain real.
- **New actor inputs on a trained policy:** grow the first layer with zero columns and set the normaliser std of the new
  inputs to their expected scale (its running stats barely move once the count is large).
- **Pale cubes in Isaac RTX** fall below the colour threshold entirely (never detected). On the robot: saturated cube.

## 10. Sim-to-real test and training plan

**Assessment, 2026-12-04 (updated 21:45).** The 60-input v6 actor (`model_1200`) does the task in two independent
simulators: about 90% in both MuJoCo and native Isaac / PhysX with its RTX camera, zero-shot. Reliable operation on the
physical G1 is still unverified. The remaining risks are the ones no simulator pair can settle: the real camera and
colour masks, Dex3 contact on the real cube, arm tracking and the balance controller. The plan below still applies.
Items already done are marked ✅.

### What the saved evidence establishes

| v6 it1200, 64 trials | MuJoCo (DR, perception noise, pushes off) | Native Isaac / PhysX, clean | Isaac, `--noise` |
|---|---:|---:|---:|
| Successful placement | 63/64 | 57/64 | 58/64 |
| Falls | 2/64 | 0/64 | 0/64 |
| Median time to success | 1.60 s | 1.20 s | 1.28 s |

The two engines score differently: MuJoCo uses finger contacts and Isaac uses distances. The earlier "10/64 in Isaac"
came from the reset bug described in section 2b. ✅ Paired scenes, divergence replay, static model checks and the
perception bias comparison (items 1–2 below) are done; their method and results are in section 2b. [MuJoCo
metrics](logs/rsl_rl/g1_pick_place/2026-12-04_14-51-08_v6/eval/model_1200/metrics.json) · [Isaac
clean](output/isaac/isaac_v6_it1200_clean.json) · [Isaac noise](output/isaac/isaac_v6_it1200_noise.json)

The grasp-site distance is a poor grasp measure for Dex3 power grasps: Isaac successes occur with the fixed wrist-offset
point never within 2 cm of the cube. Measure thumb, finger and palm positions through closure before using a distance
threshold.

### 1. Make a repeatable comparison before retraining

1. **Freeze the baseline.** Keep a copy of it1200’s ONNX and deployment spec together. The export script reuses the same directory for each checkpoint. Record the checkpoint and file hashes, simulator and code versions, trial duration, seed, initial states, enabled randomisations and score definition with each result. A repeated seed alone does not reproduce the same scene across engines.
2. **Use paired scenes.** Save explicit starting robot, table, cube and plate poses and cube dimensions/mass. Include central, near, far and lateral reaches, several cube yaws and hand-occluded approaches. Start with nominal parameters, a settled ready pose and no added noise in either engine. Then introduce the same sensor errors, command delays and measured physical variations one family at a time. MuJoCo’s `--no_noise` switches off object-perception corruption only. Other observation noise, latency and physics variations need explicit settings for this experiment. [Evaluation entry point](scripts/eval.py) · [Environment settings](src/g1pp/tasks/pick_place/env_cfg.py)
3. **Check the exported controller numerically.** Replay saved 60-value observations from a real rollout through the source actor, the exported ONNX in the deployment runtime, and Isaac’s ONNX interpreter. Compare all ten raw outputs, then replay the sequence through each rate limiter and compare each joint target. Include the first frame after reset, closure saturation and missing detections. Check joint order, units, IMU axes, observation normalisation, previous raw action and timing. The current export script prints the ONNX input shape. Add an actual output-difference check. [Exporter](scripts/export_policy.py) · [Controller](src/g1pp/tasks/pick_place/mdp/actions.py)
4. **Score the same event.** Add a shared outcome requiring an observed carry, the cube at rest on the plate and the hand withdrawn for a dwell interval, for example 0.5 s. Preserve contact-based and distance-based labels alongside it. Count falls, drops and interventions even after a first successful placement. Log each trial’s first failed stage and capture the seconds around it. Compare it1200 and one later checkpoint, such as it2400, on the same scenes. Reserve fresh layouts and seeds for the final comparison.

### 2. Find where the two simulators first diverge

Use the same initial conditions for these experiments. Save synchronized traces of cube estimate and age, raw action, limited joint target, measured joints, pelvis tilt, palm and fingertip poses, finger closure and cube motion. Transform hand-to-cube errors into the hand frame so that a lateral miss, a high approach and a shallow insertion are distinguishable. Use reference object poses and contact data for scoring and diagnostics outside the actor.

| Experiment | Measurements | Decision |
|---|---|---|
| Process both simulated camera views from identical poses, with the arm clear and then partly occluding the cube | Signed xyz bias for cube and plate, mask area, valid fraction and estimate age | A pose- or occlusion-dependent bias points to the camera, frame transform or estimator. Check this before adding motor noise. |
| Replay one recorded sequence of limited joint targets in both engines, first in free space, then down to first contact | Per-joint lag, wrist pose, fingertip clearance, pelvis pitch and first time the trajectories differ | Divergence before contact directs work to command timing, actuator response or stance. Divergence at contact directs work to pad geometry, material or the solver. |
| Start the hand at the same measured pre-grasp pose, with the cube resting freely on the table | Offset and angle at closure, finger angles at first contact, lift, slip and retention | Failure from a well-aligned start isolates the hand and object. Success here plus closed-loop misses shifts priority to the approach. |
| Run the unchanged policy to completion on those layouts | Reach, closure, lift, carry, release, settled placement and fall, each with a trial count | Compare the first failed stage across engines and reproduce one representative failure before editing rewards. |

### 3. Calibrate the real camera and control timing

- **Collect data before enabling policy motion.** Place the red cube and blue plate at surveyed near, central, far and lateral positions. Measure their centres relative to a registered robot/table frame. Record aligned colour and depth, depth units, stream intrinsics, timestamps and waist encoders. Repeat under the intended lighting, with the hand clear and while it occludes the cube. Include a distractor of similar colour and a frame with the cube absent to measure false detections. Use a held-out set of poses and lighting for the final check.
- **Check the frame transform.** Use the actual stream intrinsics, including the principal point after resizing or cropping. Calibrate the camera-to-torso transform on this robot. For a stationary cube, sweep the waist slowly and compare the estimated pelvis-frame position against the reference at each pose. Pair the waist measurement with image exposure time. Error that grows with waist motion suggests timing or calibration error. A consistent shift toward visible faces suggests bias in estimating the centre from surface depth. Test any correction on held-out cube poses. [Shared perception code](src/g1pp/perception.py) · [RealSense projection and alignment](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)
- **Measure what the policy actually receives.** Log capture, arrival, inference and command times. Report signed bias, median and 95th-percentile 3D error, false positives and longest consecutive loss separately for approach, closure and transport. The v6 tracker sets age to zero upon accepting an estimate and holds the last position on misses. Its valid flag reflects the latest delivered detection. Preserve that input meaning for v6, record actual capture age separately, and avoid adding simulated delay a second time on hardware. If changing the input semantics, retrain and version the spec.
- **Fit training noise to the recordings.** Add the failure patterns present in the data, such as multi-frame loss behind fingers, foreground/background mixing at depth edges and a persistent registration offset. Keep mount bias stable for an episode and vary frame-level errors on their measured timescales. Replay held-out real RGB-D sequences through the same colour-mask and centroid code. A good overall mean can hide a systematic error on the side of the table where the grasp fails.

### 4. Measure what the Dex3 can grasp from the tabletop

The existing scripted test pins the cube to the grasp point for the first 25 control steps as the fingers close. A successful subsequent lift establishes retention from that assisted start. A free tabletop acquisition adds finger entry clearance, the possibility of pushing the cube away and uncertainty about when contact begins. [Existing grasp test](scripts/dev/grasp_test.py)

1. Weigh and measure the actual cube and plate. Record the cube surface, edge shape, fingertip pads, table surface and plate lip. Measure open-hand aperture, thumb opposition and fingertip-to-table clearance at the intended approach angle. Match those dimensions in both simulators. Use close-up side and overhead video to identify which two surfaces first touch the cube.
2. Start with a supported robot or hand fixture and a stationary, **unpinned** cube. Use one repeatable approach, close with the existing synergy, lift a few centimetres and hold, then place it down. As an initial bench experiment, use a 5 cm lift and a 2 s hold if the setup permits. Record whether the cube moved **before** lift, finger deflection, achieved lift, slip during hold and displacement at release. Repeat with the same commands and cube in each simulator.
3. Map the range of successful initial poses. Sweep lateral and vertical offsets in 5 mm steps near the success boundary, then vary wrist angle and cube yaw. Repeat near the boundary. Plot success by offset and angle. Overlay the closed-loop hand poses at the instant of closure. If most approaches land outside the measured successful region, improve aiming and timing. If real grasps fail inside the region where simulation succeeds, improve the hand model or grasp shape.
4. Adjust collision pad dimensions, thumb opposition, available finger effort, compliance and effective friction against the free-cube traces. Check table contact and penetration in successful MuJoCo episodes. Replay using the actual per-trial cube size and physics parameters when measuring penetration. Test on a second set of offsets or masses after fitting. Retain the single closure command if it works across the required range. A separate thumb/preshape command is worth its added training and deployment complexity only if the physical tests show one fixed synergy cannot cover the target poses. [Collision report](output/isaac/collider_check.txt) · [MuJoCo contact diagnostic](scripts/dev/contact_depth.py)

### 5. Match arm tracking and the standing controller

The v6 limits apply to **commanded target changes**. The saved MuJoCo evaluation recorded a median episode peak of 2.46 rad/s across the controlled joints after the first 0.5 s, while the largest target-rate setting is 1.5 rad/s. Actual joint speed, overshoot and hand speed need their own traces. The peak statistic alone does not identify which joint produced it. [Measured speeds](logs/rsl_rl/g1_pick_place/2026-12-04_14-51-08_v6/eval/model_1200/metrics.json) · [Per-joint diagnostic](scripts/dev/speed_trace.py)

- With the intended G1 model, firmware, balance mode and support arrangement recorded, verify joint names, signs and ownership, particularly waist yaw and pitch. Use bounded free-space trajectories within the intended task range. Log target and measured position and velocity, command-to-motion delay, overshoot, settling time and current/effort telemetry where available. Exercise the arm and hand interfaces separately and together. Use the manufacturer’s interface for the actual robot variant. [Unitree seven-DoF G1 arm SDK example](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/high_level/g1_arm7_sdk_dds_example.cpp)
- Fit the simulator’s effective delay and joint response to these traces. Check loaded and unloaded reaches and held poses. Include saturation, friction or backlash when their signatures appear in repeated data. Validate the fitted model on trajectories excluded from fitting. Range limits on target velocity alone cannot account for tracking lag or force during contact.
- Measure pelvis tilt, hand endpoint displacement and foot motion during the same reach under the intended balance controller. A small stance change can move both the camera and hand. Use these traces to validate a lower-body controller in simulation or to bound a simplified stance model. If the hardware controller reserves a waist joint, update the action contract and retrain for that configuration. Test stance through reaching, lifting and withdrawal before attempting a free-standing full task.

### 6. Retrain against the measured failure

Work from the v6 baseline and change one family at a time. Check nominal MuJoCo, matched Isaac development layouts and representative failures after each change. Save the outcome of every ablation, including changes that help one engine and hurt the other.

| If the evidence shows… | Training change to try | Verify on held-out trials |
|---|---|---|
| The hand consistently closes too high or to one side | Calibrate the estimate and grasp frame, then randomise the residual bias using measured ranges. Sample training starts around the observed misses. | Signed closure error shrinks across positions and cube yaws. |
| The cube slides out or the fingers press through the table | Fit the pad and contact model. Reward sustained lift of a freely resting cube and penalise excessive table force where measured. Preserve the carried latch and release reward. | More stable lifts, less slip and table contact, with successful release still required. |
| The hand closes before reaching the cube during occlusion or delay | Train on measured bursts of lost frames and hand-command lag. Inspect whether recent encoder and visual history helps. Try a short observation history only if v6’s existing estimate age and previous action are insufficient. | Fewer premature closures on delayed, occluded trials and comparable success with clear vision. |
| Tracking or balance varies with load and reach | Use the measured response and supported range of variation. Sample central layouts first, then extend to the far/lateral positions where posture changes most. | Stable endpoint tracking and fewer falls across the intended workspace with the deployment controller. |

Keep simulator truth in training-only rewards, critic inputs and offline measurements. New actor inputs need a timestamped hardware source and a revised deployment spec. When Isaac results guide model changes or checkpoint selection, record that tuning history and keep fresh Isaac scenes for evaluation. If training later includes PhysX episodes, report the result as multi-simulator training. Preserve the original MuJoCo-only checkpoint for the zero-shot comparison.

### 7. Decide when to advance to the physical task

| Trial | Evidence to collect before advancing |
|---|---|
| Recorded sensors and inference with motors inactive | Plausible estimates across surveyed locations, correct joint order and frames, reproducible actor outputs and measured end-to-end delay. |
| Supported open-hand reaches | Compare the actual hand pose against the independently measured cube at the intended closure instant. Verify the spread fits inside the successful free-cube grasp region, including its narrowest axis. |
| Supported grasp, lift and hold | Repeat the free-cube test at central and edge positions. Record every miss, slip, table strike and intervention. Check whether physical failures match either simulator. |
| Supported full pick-and-place, then supervised standing trials with the intended balance mode | Begin from the trained ready pose with a light cube. Verify the operator stop, stale-command handling and handover to the balance controller in the supported setup. Extend the layout only after repeatable settled placements and stable withdrawal. Choose motion and tilt limits from the specific hardware and support setup. |

For iterative simulation comparisons, a starting target is three or more independent seeds with at least 64 layouts per seed and condition. Report counts and a confidence interval for settled placements, plus drops, falls and interventions per attempted episode. For hardware, start with repeated central trials and then a predeclared mix of near, far and lateral positions. Report supported and standing results separately. Set the required success rate from the intended use before the final test. An example of why trial count matters: even 20 successes in 20 independent trials has a two-sided 95% Wilson lower bound of about 84%.

**Immediate order of work.** First reproduce it1200 on paired scenes and locate the first measurable divergence. Next run the unpinned grasp sweep and camera calibration, which can proceed independently. Use those measurements to choose the first training change. The strongest evidence of progress will be that the change fixes the same identifiable failure on held-out layouts and on a supported physical test.
