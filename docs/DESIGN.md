# G1 + Dex3 pick-and-place: design and sim-to-real contract

## Task
The Unitree G1 (29 DoF) with a Dex3-1 right hand stands at a table. It picks up a red cube (5 cm, ±10%) from a random
spot and places it on a blue plate (16×16 cm) at another random spot, at least 15 cm away (the cube anywhere in x 0.25–0.45 m by y −0.38 to +0.10 m in front of
the robot, the plate in x 0.30–0.45 m over the same y range; see `WIDE_LAYOUT` in `env_cfg.py`). Table height (0.72–0.78 m),
table distance and yaw are randomised as well.

Success means all of the following: the cube is within 4 cm of the plate centre in xy (v12; was 6.5 cm, which let a cube overhang the 16 cm plate), it rests at plate height
(±1.2 cm), the hand no longer touches it (and is more than 5 cm away), and the cube speed is below 5 cm/s.

## Hard rule: the actor uses only inputs the real robot has
"In the real world there is no simulator": every actor input is computed from a **raw sensor signal** (encoder
reading, IMU gyro/accelerometer sample, colour and depth image) by **the same code that runs on the robot**. The
simulator renders and measures those raw signals, and a sensor model corrupts them; nothing else from the simulator
(labels, segmentation, true poses, true orientation, contacts) reaches the actor, not even with noise added.

PPO uses an **asymmetric** actor-critic:

* The **actor** is the deployed network, exported to ONNX. It sees only the inputs in the table below.
* The **critic** and the **rewards** use simulator state: true object poses, contacts and velocities. They exist only
  during training and are not part of the exported policy.

| Actor input | Dim | Real-robot source → robot code | Sim model of the raw source |
|---|---|---|---|
| `joint_pos` | 17 | Motor encoders (`LowState.motor_state[i].q`) of waist ×3, right arm ×7 and right Dex3 ×7, minus the default pose | Per-joint encoder bias ±0.015 rad (constant per env), plus ±0.01 uniform noise |
| `joint_vel` | 17 | Motor velocity `dq` | ±0.3 rad/s noise |
| `imu` | 6 | Pelvis IMU raw gyroscope (3) and accelerometer → `g1pp/imu.py` `GravityEstimator` (complementary filter) → [gyro (3), gravity unit vector (3)] | MuJoCo `gyro` / `accelerometer` sensors at `imu_in_pelvis`, per-episode bias (±0.02 rad/s, ±0.15 m/s²) and white noise (0.02 rad/s, 0.15 m/s²) |
| `last_action` | 10 | The policy's own previous output | none |
| `objects` | 13 | **Head D435 colour + depth** → `perception.py` (HSV colour thresholds → depth centroid → pelvis frame) → cube xyz, valid flag, estimate age, then the same three for the plate, then (v13) cube velocity (3) | Rendered colour + depth images + camera model, see below |
| `shape` (V20b only, opt-in `shape_obs`) | 30 | Same head D435 colour + depth: depth pixels inside the colour mask → `perception.masked_shape` (second moments, vertical extent and four horizontal slices, in the pelvis frame using waist encoders; "up" from the IMU gravity estimate) → `ShapeTracker` (hold last reading + valid + age). No learned estimator, labels or table height | Same rendered images, camera model, latency and frame loss as `objects` |

The v13 actor takes 63 inputs (v12 takes 60). The shared RGB-D tracker differences successive accepted
cube positions in the pelvis frame using their exposure timestamps. It filters velocity with α = 0.5,
limits its norm to 1 m/s and clears it after a 0.25 s gap. Exposure time also identifies duplicate or
out-of-order frames. The timestamp itself stays outside the network.

What the actor never sees: object poses, segmentation labels, the true orientation, contact flags, the time step or
episode phase, the plate pose, the table height, or any domain-randomisation parameter.

### GR00T G1 VLA inputs (separate from the PPO actor)

| Input | Real source | Training and Isaac execution |
|---|---|---|
| Two RGB frames | Head camera at 25 Hz | Current and 20 frames earlier. v7 repeats the first available frame until history fills. |
| 49 state values | Joint encoders plus wrist poses from forward kinematics relative to the pelvis | Both wrists (18), hands (14), arms (14), waist (3). No measured simulator poses. |
| Instruction | Operator text | The same text is used for the demonstration or test scene. No target IDs enter the VLA. |
| Optional action prefix | Cached plan, own command history, configured rate limits, clock and FK | The first query has no prefix. Later queries freeze a configured number of future targets at the current encoder reference. Step 13 used eight. Steps 16–21 compare four to six, either raw or previewed through the same 50 Hz limiters and sampled at 25 Hz. |

The commitment is fixed before sampling latency. The controller switches at the elapsed index.
No future measurements, delay draw, simulator object state, phase, contact or success flag enters the model.
The separate Step 18 relay uses a single RGB + encoder + text GR00T plan and RGB-D hue detections
transformed with waist encoders to choose an object colour. The rule baseline parses both colours
from text. Both use v17b's existing sensor interface. See NOTES.md §2i for limits.

### Camera-based target selection for v17b, Steps 22–23

| Signal | Source available on the G1 | Use |
|---|---|---|
| Object colour, shape word and destination colour | Spoken or typed task text, restricted vocabulary | Parse the command. Neither the scene generator nor its target indices enter selection. |
| Candidate silhouettes and relative shading | Head RGB, 456×256 | Form connected components by hue. Rank the largest two crops using the shape word. Supervision is the noun in an existing instruction. No masks from the simulator. |
| Track centre and candidate pixels | Previous image detections and current low-resolution hue mask | Start from the selected RGB centroid, rescale to the RGB-D grid and update locally. A miss holds the previous centre. |
| Object and plate pose estimates | Camera depth, registered colour and waist encoders | The existing trimmed centroid, frame delay and tracker feed the unchanged v17b policy. |
| Look-again controller (Steps 25–28A2; adopted: `--look look --timing q28 --clear raise --rule abs`) | Waist-yaw encoder position and velocity (noisy-encoder settle filter), robot-side capture timestamps of the tracker's estimates, and the robot's own previous arm command | Turn the waist to −0.35 rad when the first view has no defensible target (rule `abs`: the chosen candidate's shape score must pass the threshold in every view), then re-select. Before turning, if the own elbow command is < 0.6 rad, lift shoulder pitch to −0.6 so the fingers clear the objects. Release to v17b only on a fresh estimate. Opt-in `keep`/`--ret` arms also reproject the tracker's own last pelvis-frame RGB-D estimate through the encoder waist pose and nominal camera calibration. No simulator state. |
| Task-done hold (Step 31A, opt-in `--done_hold`; adopted Dec 17 for the reference system; `scripts/vla/q24/done_trigger.py`) | The actor observation only: the camera object and plate estimates (pelvis frame, validity, age), encoder joint positions through the MJCF FK chain to the grasp site (fixed calibration), and the robot's own arm/gripper commands | Fires when the camera saw the object carried (estimate rose > 4 cm), fresh estimates put it on the plate (xy < 5 cm, z −2…+10 cm) and the FK grasp site is > 10 cm from it, for 0.5 s; then holds the arm, waist and hand commands it fired on for the rest of the episode. No simulator success flag, contact, true pose or time of success. |
| Motor matching (Step 42, opt-in `--match`, under test; `src/g1pp/motor_match.py`) | The robot's own encoder positions and velocities and its own actions; two small command → encoder models fitted beforehand from free-space motion (reference: training motors; local: the motors in use) | Changes what the policy reads for the 16 commanded joints by the predicted difference between the two motor models, and/or adds a bounded correction to the sent joint targets. No simulator state at run time. |

The scorer never receives queue condition, layout, mesh, dimension, simulator pose, success, future images or action labels.
The controller sees its normal proprioception and tracked camera estimates. The simulator scores the first estimate
and task outcomes outside the controller. Simulated high and low resolution views share nominal camera geometry.
Validate registration, frame timing and colour calibration with a real camera before transfer.

### Perception (identical code in sim and on the robot: `src/g1pp/perception.py`)
1. **Images.** Colour and planar depth at 128×72, fovy 42° (D435 colour FOV after alignment). Simulation renders both
   and applies `SimPerceptionNoise`:
   * colour: white balance ±6% per channel, then auto-exposure (gain = per-episode target mean brightness 0.35–0.7 /
     frame mean, gain limits 0.25–4, like the D435 colour stream's AE, so the result does not depend on how bright a
     renderer is), desaturation
     0–35% (glare, strong light), gamma 0.85–1.2,
     per-pixel noise up to σ 8/255, colour/depth misregistration ±1 px;
   * depth: σ = 0.001 + 0.0035·z², ±1% scale error, up to 8% holes, D435 edge artefacts (edge pixels dropped or turned
     into "flying" foreground/background mixes) and IR shadow left of nearer surfaces;
   * 3% of frames lost entirely.
   Scene appearance is randomised every episode: cube hue ±15° around red, plate hue 212–240°; saturation 0.3–0.95 and value 0.45–0.95 (cube; v12, pale cubes make detection patchy as in Isaac), 0.6–0.95 (plate);
   table hue 30–60°, saturation ≤0.35; robot parts grey/black/silver.
   Lighting is randomised every episode (`mdp.lighting`): the key light, which casts shadows (`use_shadows=True`), is tilted up to
   0.9 rad from vertical from any side, with intensity 0.2–1.0. The second light is at 0–0.7. A warm/cool colour tint of ±12% applies to all
   lights, and specular glare is 0–0.6. Auto-exposure then sets the overall brightness.
2. **Masks.** `color_masks`: HSV thresholds (red |h| ≤ 25°, blue 185–260°, s ≥ 0.3, v ≥ 0.12) and a 3×3 opening. `s_min` 0.3 because
   Isaac RTX renders the same cube at saturation ~0.54 against ~0.78 in MuJoCo: a real camera is a third renderer.
   Setup rule on the robot: the cube is clearly red, the plate clearly blue, nothing else strongly red or blue in view.
3. **Centroid.** An iterated trimmed mean of the masked depth (±5 cm band for the cube, ±10 cm for the plate) is
   back-projected with the *nominal* intrinsics.
4. **Frame change.** The optical-frame point is mapped to the torso by the nominal URDF extrinsic, then to the pelvis by
   forward kinematics on the *measured* (biased, noisy) waist encoders.
5. **Moving cube (v13, world only).** A force-limited push (`mdp/pusher.py`) moves the cube while the robot reaches,
   as a person with a hand or stick would; a visual-only capsule (skin-coloured hand or neutral stick, no collision)
   is rendered behind the cube, so the camera sees the occluder and, for skin tones, red-ish pixels near the cube.
   Adaptive curriculum: small pushes along the approach → any direction → longer sideways/back → anywhere else in
   reach, not along the approach (≥12 cm, 0.2–0.4 m/s, up to 2 moves). The push stops when the robot touches the cube.
6. **Timing.** The current simulator captures both objects in one RGB-D exposure every two policy steps (25 Hz)
   and delivers the packet after a shared 1–4 step delay (20–80 ms). These are training settings. The real
   adapter calls `RGBDTracker.update` at 50 Hz with the latest delivered estimates, their camera exposure time,
   and a delivery flag. Between frames, both detection flags hold. A delivered frame that misses an object
   sets its flag to zero and holds its previous position. Age measures time since a detection was accepted
   and saturates at 2 s. On startup both positions and flags are zero and both ages are 2 s.
   The original v13 training runs sampled independent delivery schedules for the two objects.

Camera domain randomisation covers mounting position (±5 mm), orientation (±0.015 rad) and FOV (±1°). The perception
code always uses nominal values, so calibration error is part of training.

Measured in simulation (`scripts/dev/probe_rgb_imu.py`, 128 envs × 60 steps, random arm motion): when the object is
visible, the cube is detected in 93% of frames and the plate in 95% (3% of frames are lost on purpose). Estimate error:
cube 2.2 cm mean (p95 3.4 cm), plate 2.6 cm (p95 6.2 cm). Mask precision is 0.88–0.93. Gravity estimate error is 0.8°
mean (p95 1.6°).

### Actions (50 Hz)
* `arm` (9 values): absolute joint targets = default + scale·a for waist yaw, waist pitch and the 7 right-arm joints.
  Scales: waist yaw 0.4, waist pitch 0.15, shoulder and elbow 0.6, wrist 0.8.
* **Speed limit (part of the deployed controller):** each step, the commanded target moves at most
  max_vel·0.02 s toward the policy's requested target. Limits: waist yaw 0.5 rad/s, waist pitch 0.3 rad/s,
  shoulder and elbow 1.0 rad/s, wrist 1.5 rad/s. The limiter starts from the measured encoder position at
  episode start. The robot must run the identical limiter (`RateLimitedJointPositionAction`).
* `grasp` (1 value): g ∈ [−1, 1], rate-limited to 5 units/s (at least 0.4 s from open to closed), interpolates the 7 Dex3 joints linearly between open and power-grasp-closed.
* All other joints hold their default targets: legs, waist roll, left arm, left hand.

The joint order and scales are in `export/policy_io.json`, written by `scripts/eval.py --export`.

### Robustness domain randomisation (v11)
Training-only variation of the simulated world. None of it is an actor input.
* **Balance (the legs emulate a random balance controller each episode):** stiff stand to IMU-driven ankle pitch/roll
  feedback (gains 0–0.8, kd 0–0.08), hip-pitch reaction ±0.3 either way, 0–10 ms delay; leg and waist-roll gains
  ×0.6–1.3; foot friction 0.4–1.2; torso and pelvis mass ×0.9–1.2, centre of mass ±2 cm; pushes ±0.2 m/s and
  roll/pitch ±0.3 rad/s every 3–6 s.
* **Grasp:** cube 30–250 g, friction 0.3–1.2, size ±10%; hand friction 0.4–1.4; finger gains ×0.7–1.3; contact softness
  (solref time constant 0.004–0.03 s) on the cube and fingers; closing speed ×0.7–1.3; per-finger target offset ±0.05 rad.
* **Arm:** PD gains ±15%, joint friction 0–0.05 N·m, command latency 2–20 ms, encoder offsets ±0.015 rad, and
  **speed scale 0.5–1.0 on the rate limiter**, so the same policy can run slower on the robot.
* **Camera:** mount ±8 mm and ±0.02 rad (the residual after hand-eye calibration), FOV ±1°; the camera model, lighting
  and appearance randomisation described above.
* **Start:** base pose ±2–3 cm and ±7°. Waist and right arm: 50% hanging at the side, 50% near the ready pose, ±0.05 rad,
  at rest. The robot starts from wherever the arm is.
* **Rewards** (they may use simulator state): `pelvis_tilt` −30 (balance margin); `joint_speed_excess`, which penalises physical
  joint speed above 1.2× the target-speed limit. PD catch-up otherwise runs about 1.5× faster than the limit.

## Real-robot procedure (tools in `scripts/real/`)
1. **Setup.** Use a matte, strongly saturated red cube (5 cm) and blue plate, a neutral (grey, white or wood) table at
   0.72–0.78 m, and nothing else strongly red, blue or green in view.
2. **Camera calibration** (`calibrate_camera.py`). Fix a green 4 cm ball on a post on top of the right wrist
   (`calib.MARKER_POS`) and move the table away. Move the arm slowly through the poses in `src/g1pp/calib_poses.json`;
   at each pose wait until the encoders report rest, then save full-resolution colour + depth + joint angles. The script
   fits torso_T_optical; check that `ok` is true and the residual is a few mm. Sim check: hand-eye error on held-out
   poses 22 mm → 5 mm.
3. **Perception check** (`check_perception.py`). With the robot standing, record frames of the cube and plate at
   tape-measured positions. Check the detections, the position errors (expect a 1–2 cm visible-surface bias, which is
   the same as in training) and the colour thresholds; apply the suggested thresholds if the tool reports misses or overlaps.
   The policy receives tracked estimates from these masks. Recheck position and velocity on held-out clips after tuning thresholds.
   For moving-cube checks, use `check_perception.py RECORDING --sequence --calib camera_calib.json` on a short
   clip. Supply aligned RGB-D, stream intrinsics, waist encoders at exposure, and per-frame capture and
   arrival times in the same monotonic clock. The report gives median and p95 delay and the full 13-value
   camera observation every 20 ms. Surveyed positions, if supplied, are used only to score individual frames.
4. **First runs.** Use a gantry or harness. Use the rate-limiter speed scale from `deploy_spec.json` (0.75, the middle of the trained 0.5–1.0; at 0.5, the slow edge, Isaac success fell by ~8–10 points). Use the
   same 50 Hz controller code: rate limiter, grasp synergy, encoder-space targets. The deployment program
   (D435 → perception → ONNX → arm_sdk + Dex3) is still to be written.

## Known sim-to-real gaps (honest list)
1. **Lower body.** Unitree's balance controller is emulated by a random family of controllers. The real one is not
   among them exactly. Test on a gantry first.
2. **Rendering.** The training camera renders collision primitives: boxes for the hand, capsules for the arm. Real
   images show the meshes, so occluder masks differ slightly. Object masks come from colour and are unaffected.
3. **Colour segmentation** needs the setup rule above. Other objects would need a detector.
4. **Dex3 contact** is randomised but simplified (box fingers). Grasp transfer is unverified on hardware.
5. **Field of view.** Objects very close to the torso can leave the frame. The policy can pitch the waist, and the
   hold-last-estimate memory covers short losses.
6. **Calibration quality** depends on the real marker detection. The tool reports residuals; repeat it if `ok` is false.

## Training
* Framework: mjlab 1.6.0 (MuJoCo Warp, GPU), rsl_rl PPO.
* Parallelism: 2×4096 envs on 2× A40.
* Physics: dt 2 ms, decimation 10, giving a 50 Hz policy.
* Networks: MLP 512-256-128 for both actor and critic, with an observation normaliser inside the ONNX model.
* Episode length: 12 s.

Reward terms, in stage order:
* reach, reach_fine (v12: 2 cm scale, to the `right_grasp` site, which sits midway between the index and middle fingers opposite the thumb, so the cube is held centred), grasp, lift (6 cm), transport (coarse and fine), lower, release (let go and move the hand away), and success (+12/step). Once the carried cube is on the plate, the earlier stages pay in full, so each step toward success pays at least as much as the step before;
* penalties for action rate, joint velocity, joint limits, pelvis tilt, arm–table force and pushing the plate;
* −50 on a fall or a cube drop.

## Inspection (goal A): inputs of the gauge reader

`src/g1pp/gauge.py` is not a learned actor, but the same rule applies: raw robot sensors only.

| Input | Real-robot source |
|---|---|
| Colour and aligned depth image, intrinsics | Head D435 |
| "Up" in the camera frame | Pelvis IMU gravity estimate + waist encoders + camera mount (`gauge.camera_up`) |
| Scale range (`GaugeSpec`) | Given by the operator with the task |

It gets no poses, labels or distances from the simulator. The waist motions for another view are chosen from the
reader's own outputs (dial found, trusted or not, side of the reflection).

`gauge2.py` (step 45) takes the same inputs as `gauge.py`: colour, aligned depth, intrinsics, "up" from IMU gravity and
waist encoders, and the operator's scale (range and needle angles). Nothing from the simulator.

`gauge3.py` (the reader used by the round) is `gauge2.py` with a lower tick count; same inputs.

## Inspection (goals A and C): inputs of the walking policy and of the round controller (step 46)

**Walking policy actor** (`g1pp.tasks.walk`, 12 leg joints; 5-step history):

| Term | Real-robot source |
|---|---|
| `imu` (gyro + gravity estimate) | Pelvis IMU: raw gyro, and gravity from gyro + accelerometer |
| `joint_pos`, `joint_vel` (legs, waist) | Joint encoders |
| `arm_pos` (14) | Joint encoders |
| `waist_cmd` (3) | The controller's own waist command |
| `clock` (sin, cos) | The controller's own step timer; zero when no motion is commanded |
| `actions` (12) | Own last action |
| `command` (vx, vy, wz) | The controller's own velocity command |

There is **no base velocity** input. The critic also sees base velocity and clean joint values; rewards use simulator
contact (gait) and velocities (tracking, stand still).

**Round controller** (`scripts/inspect/approach.py`, `press.py`, `odometry.py`; not learned):

| Input | Real-robot source |
|---|---|
| Colour + aligned depth, 1280×720 | Head D435 |
| Waist, leg and right-arm angles | Joint encoders (simulated with bias and noise) |
| Gyro and gravity estimate | Pelvis IMU |
| Own motion between camera frames | Leg odometry: leg encoders + gyro + gravity (lower foot is still) |
| Gauge scale (range, needle angles) | Given by the operator |
| Button position relative to the gauge | Given by the operator as a prior; measured again with the camera |
| Robot kinematic model, camera mount | Robot description and camera calibration |

No simulator poses, labels or contact flags go into the controller. The simulator builds the world, runs the physics,
and scores (true gauge value, button travel, distances, falls); those numbers are only logged.

## Inspection (goal C, second step): inputs of the selector-switch controller (steps 47-48)

`scripts/inspect/knob_round.py`, `knob.py`. Walking and reading as above; a second learned legs-only policy (`stand_a1`,
same inputs as the walking policy) stands for the hand work. The hand work itself is not learned: the right index finger,
held straight like a bar, is moved across one end of the lever until the switch snaps over.

| Input | Real-robot source |
|---|---|
| Colour + aligned depth, 1280×720 | Head D435: switch plate (yellow), lever angle, panel facing and tilt, the finger tip sleeves |
| Blue sleeves on the thumb, index and middle finger tips | **Added hardware**: three strips of tape on the real hand |
| Right-arm, waist, leg, finger angles; gyro; gravity estimate | Joint encoders (bias + noise), pelvis IMU |
| Gyro bias | Measured at start-up: 3 s to settle, 5 s still; what the legs show the pelvis really turned is taken off |
| Where the camera should see the sleeves | Rendered from the robot's own model and camera at the encoder angles |
| Remembered switch between pictures | Fixed relative to the feet: leg encoders + gyro heading |
| Pelvis height above the floor | Leg encoders + robot model (lower sole) |
| Arm gravity compensation, arm posture, standing spot | Computed from the robot's own model and the controller's joint stiffness |
| Switch position relative to the gauge (±2 cm), wanted position | Given by the operator (not used with `--aligned`) |
| What the switch looks like (yellow round plate, black lever, two positions) | Prior knowledge of the plant |

Commands that differ from the other tasks, both settable on the real robot: right-hand finger motor gains kp 8, kd 0.3
(default 2, 0.1); an integrator on the arm joint command (up to 0.25 rad) while pushing.

The lever angle, switch pose and hand pose from the simulator are used only to draw the scene, apply the switch's
snap-in torque, and score (including the diagnosis values stored with every attempt).

## Selector switch, learned policy (`G1-Dex3-Switch-Cam`, step 49): actor inputs

Same rule as pick-and-place. The simulator's switch state is used only by the critic, the rewards and to build the
scene. The camera code is `src/g1pp/switch_perception.py`, the same in training and on the robot.

| Actor input | Size | Real-robot source |
|---|---|---|
| joint positions (waist 3, right arm 7, right hand 7), relative to the start pose | 17 | joint encoders |
| joint velocities (same joints) | 17 | joint encoders |
| gyro, gravity direction | 3 + 3 | pelvis IMU (`g1pp.imu.GravityEstimator`) |
| own last action | 16 | the policy itself |
| commanded position (+1 or -1) | 1 | the operator |
| switch plate centre and facing direction (pelvis frame), seen flag, age | 3 + 3 + 2 | head D435 colour + depth: yellow threshold, plane fit, measured waist angles |
| lever angle as sin 2a, cos 2a, seen flag, age | 2 + 2 | head D435: dark pixels standing out of the plate, "up" from the IMU |

Actions (50 Hz): 9 arm targets (waist yaw/pitch, right arm) and 7 finger targets, all speed-limited by the same code
on the robot. Finger gains kp 8, kd 0.3 (effort limits unchanged). Legs: Unitree's balance controller on the robot
(emulated in training).

Camera-reading check against the simulator's truth, 1024 random switches at 160x90, hand out of the way (scoring only,
`scripts/dev/probe_switch.py`): plate found 89%, lever read 87%; plate centre error median 2.1 cm; lever angle error
median 1.8 deg, 99% below 8 deg.

## Push button, learned policy (`G1-Dex3-Button-Cam`, step 51): actor inputs

| Actor input | Size | Real-robot source |
|---|---|---|
| joint positions and velocities (waist, right arm, right hand) | 17 + 17 | joint encoders |
| gyro, gravity direction | 3 + 3 | pelvis IMU |
| own last action | 16 | the policy itself |
| button centre and panel facing direction (pelvis frame), seen flag, age | 3 + 3 + 2 | head D435 colour + depth: red threshold, depth centroid, plane fit of the surroundings, measured waist angles |
| lamp seen green (latched) | 1 | head D435: green pixels at the lamp's known place above the button, "up" from the IMU |

Actions and legs as for the selector switch. The operator knows the panel layout (lamp 5.5 cm above the button).

## Walk to the panel, learned steering (`G1-Dex3-WalkToSwitch-Cam`, step 52): actor inputs

Steering policy (new, GRU), 28 inputs:

| Actor input | Size | Real-robot source |
|---|---|---|
| gyro, gravity direction | 3 + 3 | pelvis IMU |
| waist joint angles | 3 | joint encoders |
| own commands now in force (3 speeds, waist yaw and pitch) | 5 | the policy itself |
| walking clock (sin, cos) | 2 | the robot's own timer |
| switch plate centre and facing direction (pelvis frame), seen flag, age | 3 + 3 + 2 | head D435 colour + depth (yellow threshold, plane fit, measured waist) |
| lever angle as sin 2a, cos 2a, seen flag, age | 2 + 2 | head D435, as for the switch policy |

Frozen walking policy underneath (walk_a5, the same inputs as on its own task, step 46): IMU, leg and waist encoders
(position, velocity), arm positions, waist command, clock, own last action, speed command from the steering policy;
5-step history. Actions: 5 commands, rate limited. No odometry, no simulator state in any actor input.

## Learned finder (step 57, opt-in `finder`): replaces the colour threshold of the switch plate

`src/g1pp/finder.py`: a small network marks "switch plate" and "dial face" pixels from the head D435 colour and depth,
nothing else. Everything after the mask (centre, facing, lever angle, seen flag, age) is computed as above, so the
actor inputs of the walk and switch policies keep their size and meaning. Trained on rendered random rooms, with the
simulator's true positions as **training answers** (user's permission, 25 Dec, for the plate and dial finders only).
At run time it gets the camera and nothing else.

## Inspection round with a gauge (step 58): inputs of the reading

The walk and switch policies are unchanged. The reading uses, per still:

| Input | Real-robot source |
|---|---|
| colour + aligned depth, 1280x720 | head D435 |
| "up" in the camera frame | pelvis IMU gravity estimate + waist encoders + camera mount |
| scale (minimum, maximum, needle angles) | given by the operator |
| when to take a still | the walking camera's own plate estimate (seen, within 1.2 m) and the robot's own work-start decision |

The gauge's true value is used only to build the scene and to score.

## Learned start of work (step 60, `eval_round.py --when`)

`src/g1pp/when_to_work.py` decides when walking stops and the switch policy starts. Inputs: the steering policy's own
28 inputs (gyro, gravity direction, waist angles, own commands, walking clock, the camera's estimate of switch plate
and lever) now, 0.25 s ago and 0.5 s ago. Trained from trial and error in simulation: the only training signal is
whether the switch ended up turned without a fall (as a reward would say). A 14 s limit stays.

## Which gauge reading to report (step 62)

`src/g1pp/gauge_trust.py`. Inputs, per reading of the round: which reader, the value it read, the needle network's
confidence, dial radius in pixels, viewing angle, and how the other readings agree. No simulator value. Training
answers: whether a reading was within 2% of the true gauge value (the user allowed the gauge value as an answer).
The robot also takes pictures during the first 5 s after it starts to work.

## Which skills to run (step 61, `scripts/instruct/plan.py`)

The operator's sentence and a fixed list of skills go to a language model (Qwen3-VL-2B, not trained here). No robot or
simulator state.

## Learned lever, button and lamp (step 63, opt-in `lever_net` / button `finder`)

Actor-side inputs are unchanged in shape and meaning; only how two estimates are made from the camera changes.

| estimate | from | replaces |
|---|---|---|
| lever sin 2a, cos 2a, valid | camera colour + depth around the plate, IMU up (`lever_net.py`) | dark-pixel rule |
| button cap pixels, lit-lamp pixels | camera colour + depth (`finder.py`, `output/button/button.pt`) | red / green colour rules |

Training answers (true angle, true cap and lamp pixels) come from the simulator, for training only (approved 25 Dec).
