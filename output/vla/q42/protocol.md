# Step 42 protocol: reference-motor matching for a frozen policy (registered before any result)

Written Dec 23, 2026. Frozen policy v17b 5400 (only read). No training. All controller inputs: its own encoders and
actions. Code: `src/g1pp/motor_match.py` (opt-in), flags `--match/--match_mode/--perturb/--free_space`.

## Question
Can one short free-space calibration make a frozen manipulation policy work on changed motors, and does correcting
what the policy **senses** add anything beyond correcting what is **commanded**?

## Method (fixed)
Per commanded joint, a command -> encoder model is fitted from free-space motion on the training motors (reference,
nominal MuJoCo) and on the motors in use (local). `cmd`: send u + delta so that the local model follows the reference
model (3-step least squares, lambda 0.02, |delta| <= 0.2 rad). `sense`: policy observation = reading -
(p_local(sent) - p_reference(intended)), clipped at 0.3 rad / 3 rad/s. `both`: the two together (**primary**).
`velpred` (simple baseline): velocity channels replaced by the reference model's prediction.

## Domains
Motor changes, only on the policy-commanded joints (waist yaw/pitch, arms, fingers), in MuJoCo: P1 damping x3;
P2 stiffness x0.5; P3 extra command delay 40 ms; P4 stiffness x0.7, damping x1.5, delay 20 ms; P5 finger stiffness x0.4.
Isaac (other physics engine), used here as a second unknown robot.

## Stages, gates and stop rules
0. **Harm screen.** Original policy, nominal and P1-P5, layout seeds 16, 17, four objects (1,024 episodes each).
   A domain is *harmed* if stable finish is >= 8 pp below nominal on the same layouts. If none is harmed, one stronger
   round (damping x6, stiffness x0.3, delay 80 ms, finger stiffness x0.25); if still none, stop: the policy does not
   need this method.
1. **Calibration gate.** Fit on the command sequences of seed 13, validate on seed 14, both free space, sequences kept
   only if the robot never leaned more than 0.2 rad in either domain. Sense gate: the free-space reading difference to
   the reference is reduced by >= 50 % (positions) and >= 25 % (velocities), arm and fingers separately. A failing
   domain gets at most one richer model chosen on calibration data only; otherwise it proceeds, marked as failed.
2. **Development.** `sense`, `cmd`, `both`, `velpred` on the harmed domains and Isaac, seeds 16, 17.
   **Stop** (no tuning, no confirmation) if `both` <= original + 1 pp in every harmed domain.
3. **Confirmation**, fresh seeds 18-23 (3,072 episodes per cell): original, `cmd`, `both`.
   - C1, it works: in each harmed domain `both` - original >= +3 pp with the 95 % lower bound above 0.
   - C2, the new part matters: `both` - `cmd` > 0 with the lower bound above 0, pooled over the harmed domains.
     **If C2 fails there is no new method** (command-side shaping is published work) and this is reported.
   - C3, no harm: Isaac stable finish not more than 2 pp below original; falls not up by more than 2 pp.

## Outcome and statistics
Common stable finish (`analyze_q31b3.score`, `stable4`). Comparisons are paired by start layout (seed, object, env);
seed-stratified layout bootstrap, 10,000 draws. MuJoCo on the GPU is not bitwise repeatable, so pairing is by layout.

## Constants fixed now
b_pos 0.3 rad, b_vel 3 rad/s, delta max 0.2 rad, horizon 3 ticks, lambda 0.02. No change after any closed-loop result.
