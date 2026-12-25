# What every script and module does

Taken from the first paragraph of each file's own description. Regenerate by hand if files change.
Words used: *finder* = the network that marks objects in the camera picture; *approach* = walking to the panel.

## Main commands

| File | What it does |
|---|---|
| [scripts/eval.py](../scripts/eval.py) | Evaluate a trained pick-and-place policy (same perception noise + domain randomisation as training). |
| [scripts/eval_round.py](../scripts/eval_round.py) | One joined round with learned parts: walk to the switch, then turn it. Test and video, successes and failures. |
| [scripts/eval_skill.py](../scripts/eval_skill.py) | Evaluate a learned skill (switch, button, walk to the panel) and record what happens, successes and failures. |
| [scripts/export_policy.py](../scripts/export_policy.py) | Export a trained actor for deployment in another runtime (Isaac sim-to-sim, real robot). |
| [scripts/gauge_round.py](../scripts/gauge_round.py) | The gauge part of the full inspection round (step 58), used by `eval_round.py --gauge`. |
| [scripts/gauge_trust_train.py](../scripts/gauge_trust_train.py) | Step 62: train the "which reading to trust" network on the stills logs of development rounds. |


## Inspection: training data and networks

| File | What it does |
|---|---|
| [scripts/finder/data.py](../scripts/finder/data.py) | Pictures for training the finder (step 57): cluttered random rooms with switch plates, dials and look-alikes. |
| [scripts/finder/dial_check.py](../scripts/finder/dial_check.py) | How well does the finder place the dial, on the gauge test scenes (another scene generator than it trained on)? |
| [scripts/finder/eval.py](../scripts/finder/eval.py) | Test the finder on scenes it never saw, with camera errors, against the colour rule it replaces. |
| [scripts/finder/eval_button.py](../scripts/finder/eval_button.py) | Test the button and lamp finder (step 63) on scenes it never saw, with camera errors, against the colour rules. |
| [scripts/finder/train.py](../scripts/finder/train.py) | Train the finder (step 57). Camera errors and picture changes are applied here, on the fly. |
| [scripts/lever/train.py](../scripts/lever/train.py) | Step 63: train and test the lever-angle network (`g1pp.lever_net`). |
| [scripts/stop/data.py](../scripts/stop/data.py) | Step 60, trial and error for "when to stop walking": start work at random moments and note whether it worked. |
| [scripts/stop/train.py](../scripts/stop/train.py) | Step 60: train the "when to stop walking" network on the trial-and-error records of `data.py`. |
| [scripts/instruct/plan.py](../scripts/instruct/plan.py) | Step 61, robot side: the operator's sentence -> the list of learned skills to run, chosen by a language model. |


## Inspection: earlier steps (hand-written rounds, gauge reader, switch trials)

`approach.py`, `press.py`, `odometry.py` and `world.py` are frozen (step 46 test): do not change them.

| File | What it does |
|---|---|
| [scripts/inspect/approach.py](../scripts/inspect/approach.py) | Goal A, whole round: find the gauge on a panel, walk up to it, read it (or say "not sure"), in physics. With --press (goal C, first step) the robot then presses the button next to the gauge. |
| [scripts/inspect/eval_reader.py](../scripts/inspect/eval_reader.py) | Goal A: read the gauge, then compare one look, three looks from the same pose, and a second viewpoint. |
| [scripts/inspect/eval_views.py](../scripts/inspect/eval_views.py) | Goal A: run a gauge reader on rendered frames (MuJoCo or Isaac) with the look-again logic of `eval_reader.py`. |
| [scripts/inspect/gauge_data.py](../scripts/inspect/gauge_data.py) | Training pictures for the learned gauge reader: random gauges (value, style, size, light, viewpoint), rendered, given camera errors, and then found and flattened by the same camera-only code the robot runs (`g1pp.gauge_net`). |
| [scripts/inspect/gauge_threshold.py](../scripts/inspect/gauge_threshold.py) | Choose the learned reader's "not sure" threshold on development scenes only, and store it with the weights. |
| [scripts/inspect/gauge_train.py](../scripts/inspect/gauge_train.py) | Train the needle network of `g1pp.gauge_net` on the flattened dials of `gauge_data.py`. |
| [scripts/inspect/gauge_video.py](../scripts/inspect/gauge_video.py) | Video of the gauge reader at work: the head-camera frames it gets, what it reads in each, and what it reports. |
| [scripts/inspect/knob.py](../scripts/inspect/knob.py) | Goal C, second step: turn a selector switch (lever handle on a yellow plate) to the position the operator asks for. |
| [scripts/inspect/knob_bench.py](../scripts/inspect/knob_bench.py) | Selector switch, physics bench: the arm and hand of knob.py push the lever round with the thumb, with the PELVIS FIXED and no walking. The robot's belief of the switch (position, facing, lever angle) is off by a random error. |
| [scripts/inspect/knob_contacts.py](../scripts/inspect/knob_contacts.py) | Offline diagnosis of a recorded switch attempt (scoring side): what of the robot touches the switch or the panel. |
| [scripts/inspect/knob_round.py](../scripts/inspect/knob_round.py) | Goal C, second step, whole round: find the gauge, walk up, read it, then turn the selector switch next to it. |
| [scripts/inspect/knob_traj.py](../scripts/inspect/knob_traj.py) | Read the recorded switch attempts (knob_round.py): what was refused, and where the true hand was in each phase. |
| [scripts/inspect/merge_rounds.py](../scripts/inspect/merge_rounds.py) | Merge the parts written by rounds.sh and summarise. |
| [scripts/inspect/odom_check.py](../scripts/inspect/odom_check.py) | Leg odometry against the simulator (scoring only): walking and standing with the arm held out. |
| [scripts/inspect/odometry.py](../scripts/inspect/odometry.py) | Leg odometry from what the G1 has: leg encoders, gyro and the gravity estimate. The lower foot stands on the floor, so the pelvis moved by as much as that foot moved the other way in the pelvis frame. No foot force sensor is used. |
| [scripts/inspect/press.py](../scripts/inspect/press.py) | Goal C, first step: press the red "acknowledge" button next to the gauge and check that its lamp turned green. |
| [scripts/inspect/render_isaac.py](../scripts/inspect/render_isaac.py) | Goal A: raw Isaac (RTX) frames for the jobs of `world.py`, without sensor effects. |
| [scripts/inspect/render_mujoco.py](../scripts/inspect/render_mujoco.py) | Goal A: raw MuJoCo frames for the jobs of `world.py` (all views of each scene), without sensor effects. |
| [scripts/inspect/scene.py](../scripts/inspect/scene.py) | Goal A: a simulated inspection panel seen by the G1 head camera (world side only; the reader never sees this state). |
| [scripts/inspect/stand_check.py](../scripts/inspect/stand_check.py) | How still a standing controller keeps the robot while it holds the working posture (waist turned and leaned, right arm out): heading, pelvis and foot motion over 30 s, many robots at once. Simulator poses: scoring only. |
| [scripts/inspect/tune_gates.py](../scripts/inspect/tune_gates.py) | Choose the acceptance thresholds of gauge2 from stored development readings (no re-reading of images). |
| [scripts/inspect/visibility.py](../scripts/inspect/visibility.py) | Goal A, step 1: which gauges can the G1 head camera see? Geometry only (robot model + standing pose). |
| [scripts/inspect/walk_check.py](../scripts/inspect/walk_check.py) | Does the walking policy do what it is told? Fixed velocity commands, measured displacement and falls. |
| [scripts/inspect/walk_video.py](../scripts/inspect/walk_video.py) | Demonstration video of the walking policy: a fixed list of commands, one robot, sensor noise on, no pushes. |
| [scripts/inspect/world.py](../scripts/inspect/world.py) | Goal A: harder gauges, described as plain triangle meshes so that MuJoCo and Isaac draw the same world. |


## Checks and diagnostics

| File | What it does |
|---|---|
| [scripts/dev/approach_search_init.py](../scripts/dev/approach_search_init.py) | Make a starting checkpoint for the search task (step 56) from a walk-to-panel checkpoint. |
| [scripts/dev/approach_stop_init.py](../scripts/dev/approach_stop_init.py) | Make a starting checkpoint for the stop-decision task from a walk-to-panel checkpoint. |
| [scripts/dev/check_arm_damping.py](../scripts/dev/check_arm_damping.py) | Arm PD step response: peak joint speed and overshoot for kd scale factors (the real arm runs the same PD). |
| [scripts/dev/check_balance.py](../scripts/dev/check_balance.py) | Check the emulated balance controller (HoldJointsAction balance=True): signs, gains, leg stiffness. |
| [scripts/dev/check_calibration.py](../scripts/dev/check_calibration.py) | Check the camera hand-eye calibration (g1pp.calib) in simulation. |
| [scripts/dev/check_detection.py](../scripts/dev/check_detection.py) | How often the robot's own colour segmentation finds the cube in MuJoCo, and what that costs (diagnostic). |
| [scripts/dev/check_grasp_fail.py](../scripts/dev/check_grasp_fail.py) | Why do grasps fail to lift? (diagnostic; reads simulator state for analysis only, never the actor) |
| [scripts/dev/check_grasp_place.py](../scripts/dev/check_grasp_place.py) | Grasp and placement quality of a policy in MuJoCo (diagnostic; uses simulator state, never the actor). |
| [scripts/dev/check_pusher.py](../scripts/dev/check_pusher.py) | v13 diagnostic: moving-cube episodes in MuJoCo at a fixed push stage. |
| [scripts/dev/check_runtime.py](../scripts/dev/check_runtime.py) | Equivalence check: the robot-side runtime (g1pp.runtime) reproduces the training environment step by step. |
| [scripts/dev/check_safety.py](../scripts/dev/check_safety.py) | Runtime safety layer (src/g1pp/safety.py) in MuJoCo with a trained policy: calibration, false trips, injected faults. |
| [scripts/dev/check_start_pose.py](../scripts/dev/check_start_pose.py) | Check the v7 start poses: for blend a (0 = ready, 1 = arm hanging) report how often the right arm/hand starts inside or touching the table (impossible on a real robot) and the hand position relative to the table edge. |
| [scripts/dev/check_v17.py](../scripts/dev/check_v17.py) | v17 evaluation: one episode per env with the v17 realism world (camera AE lag / blur / depth warp, blocks + cylinders, plate size, mid-carry slips). Success is split by object kind (block / standing / lying cylinder), plate size and slip (recovery = success after a slip). Sim truth is read here for scoring only. |
| [scripts/dev/check_visibility.py](../scripts/dev/check_visibility.py) | Is the cube / plate visible to the head camera at the ready pose, over the spawn layout? (no noise) |
| [scripts/dev/contact_depth.py](../scripts/dev/contact_depth.py) | How deep do the hand / arm press into the table and cube in MuJoCo during policy rollouts? (soft-contact exploitation check; PhysX contacts are near-rigid). Replays env states on CPU MuJoCo to read contacts. |
| [scripts/dev/curve.py](../scripts/dev/curve.py) | Learning curve from a training console log. |
| [scripts/dev/distill_gru.py](../scripts/dev/distill_gru.py) | Stage 4 (memory): distil the MLP candidate into a GRU student with the same 63 actor inputs (DAgger: the student acts, the teacher labels every step), then write a PPO checkpoint (student actor + the teacher run's critic) that `scripts/train.sh` can resume with the GRU task. |
| [scripts/dev/grasp_test.py](../scripts/dev/grasp_test.py) | Physics check: can the Dex3 synergy hold the cube while the arm lifts? (scripted, dev only). |
| [scripts/dev/grow_checkpoint.py](../scripts/dev/grow_checkpoint.py) | Warm start with new inputs: copy a checkpoint and insert zero-weight input columns (behaviour unchanged). |
| [scripts/dev/hand_synergy.py](../scripts/dev/hand_synergy.py) | Find an open->closed synergy for the right Dex3 hand: fingertip/thumb-tip aperture analysis. |
| [scripts/dev/kin_check_mujoco.py](../scripts/dev/kin_check_mujoco.py) | Kinematics cross-check, MuJoCo side: same configurations as output/isaac/kin_isaac.json, compare link poses (pelvis frame). Prints per-link position error (mm) and rotation error (deg). |
| [scripts/dev/make_real_format_frames.py](../scripts/dev/make_real_format_frames.py) | Write simulated camera-model frames in the recorded-real format of scripts/real/check_perception.py (tool test). |
| [scripts/dev/perception_bias_mujoco.py](../scripts/dev/perception_bias_mujoco.py) | Signed perception bias (estimate - truth, pelvis frame, cm) at the ready pose in MuJoCo, no noise, nominal camera. |
| [scripts/dev/post_place_mj.py](../scripts/dev/post_place_mj.py) | Step 31A cross-simulator probe (MuJoCo side): posture after the first successful placement, and late falls. |
| [scripts/dev/post_place_mj_summary.py](../scripts/dev/post_place_mj_summary.py) | Summarise output/dev/q31a/<policy>_s*.json from post_place_mj.py (Step 31A, MuJoCo side). |
| [scripts/dev/probe_rgb_imu.py](../scripts/dev/probe_rgb_imu.py) | Check the raw-sensor actor pipeline (no simulator labels in the actor). |
| [scripts/dev/probe_switch.py](../scripts/dev/probe_switch.py) | Switch task: what the camera code reads, against the simulator's truth (scoring only), and a look at the images. |
| [scripts/dev/profile_step.py](../scripts/dev/profile_step.py) | Profile env.step cost: full vs. no perception noise vs. no camera (physics only). |
| [scripts/dev/props_mujoco.py](../scripts/dev/props_mujoco.py) | Compare robot physical parameters: MuJoCo training model vs. Isaac (output/isaac/props_isaac.json). |
| [scripts/dev/record_rollout.py](../scripts/dev/record_rollout.py) | Record MuJoCo policy rollouts for an open-loop MuJoCo -> Isaac replay (divergence test). |
| [scripts/dev/render_hand.py](../scripts/dev/render_hand.py) | Render the right Dex3 hand in a few joint configurations (dev check of open/close synergy). |
| [scripts/dev/speed_trace.py](../scripts/dev/speed_trace.py) | Which policy joint moves fastest, and when? (diagnoses joint speeds above the target slew limit) |
| [scripts/dev/walk_lost.py](../scripts/dev/walk_lost.py) | Why does the walk to the panel fail? (truth used for scoring only) |


## Real robot (not used yet)

| File | What it does |
|---|---|
| [scripts/real/calibrate_camera.py](../scripts/real/calibrate_camera.py) | Head-camera extrinsic calibration from recorded real-robot data (same code as the sim check). |
| [scripts/real/check_perception.py](../scripts/real/check_perception.py) | Run the exact robot perception on recorded real D435 frames; check masks, positions and colour thresholds. |
| [scripts/real/log_robot_state.py](../scripts/real/log_robot_state.py) | Passive logger for real-robot trials: G1 low state, right Dex3 state and the commands sent to them, host-timestamped. |
| [scripts/real/record_d435.py](../scripts/real/record_d435.py) | Record timestamped D435 colour + aligned depth (+ G1 waist encoders) for scripts/real/check_perception.py --sequence. |


## Isaac Lab

| File | What it does |
|---|---|
| [scripts/isaac/collider_check.py](../scripts/isaac/collider_check.py) | Compare collider shapes in the converted USD against the MJCF geoms (sizes + positions in the link frame). Output: output/isaac/collider_check.txt |
| [scripts/isaac/convert_robot.py](../scripts/isaac/convert_robot.py) | Convert our exact G1+Dex3 MJCF (assets/g1_dex3/g1_dex3.xml, the training robot) to USD for Isaac Sim. |
| [scripts/isaac/inspect_usd.py](../scripts/isaac/inspect_usd.py) | List joints / bodies / colliders / cameras of the converted robot USD (writes output/isaac/usd_report.txt). |
| [scripts/isaac/kin_check_isaac.py](../scripts/isaac/kin_check_isaac.py) | Kinematics cross-check, Isaac side: set fixed joint configurations, record every link pose in the pelvis frame. Compare with scripts/dev/kin_check_mujoco.py. Output: output/isaac/kin_isaac.json |
| [scripts/isaac/props_check.py](../scripts/isaac/props_check.py) | Dump the robot's physical parameters as PhysX applies them (mass, joint limits, vel limits, friction, armature, drive gains). Compare with MuJoCo: scripts/dev/props_mujoco.py. Output: output/isaac/props_isaac.json |
| [scripts/isaac/replay_rollout.py](../scripts/isaac/replay_rollout.py) | Open-loop divergence test: replay MuJoCo's exact PD-target sequence in Isaac/PhysX from the exact same start. |
| [scripts/isaac/run_policy.py](../scripts/isaac/run_policy.py) | Zero-shot sim-to-sim: run the MuJoCo-trained pick-and-place policy (exported ONNX) in Isaac Sim / PhysX. |


## Shell scripts

| File | What it does |
|---|---|
| [scripts/train.sh](../scripts/train.sh) | Start PPO training of a task (`TASK=<id>`); printout goes to `logs/console/`. |
| [scripts/isaac/run.sh](../scripts/isaac/run.sh) | Run a script inside the Isaac Lab environment with `src/` on the path. |
| [scripts/inspect/final_eval.sh](../scripts/inspect/final_eval.sh) | The final held-out gauge evaluations (MuJoCo and Isaac). |
| [scripts/inspect/gauge_run.sh](../scripts/inspect/gauge_run.sh) | Make gauge training pictures and train the needle network. |
| [scripts/inspect/rounds.sh](../scripts/inspect/rounds.sh) | Run many inspection rounds in parts (merged by `merge_rounds.py`). |
| [scripts/finder/needle_run.sh](../scripts/finder/needle_run.sh) | Retrain the needle network on dials placed by the finder. |


## Robot code and learned networks (`src/g1pp`)

| File | What it does |
|---|---|
| [src/g1pp/button_perception.py](../src/g1pp/button_perception.py) | Push button from the head D435 (colour + depth): where the red cap is, which way the panel faces, lamp on or not. |
| [src/g1pp/calib.py](../src/g1pp/calib.py) | Head-camera (D435) extrinsic calibration from the robot's own sensors: shared sim / real code. |
| [src/g1pp/finder.py](../src/g1pp/finder.py) | Learned seeing (step 57): where the switch plate and the dial face are in a colour + depth picture. |
| [src/g1pp/gauge.py](../src/g1pp/gauge.py) | Read a round dial gauge from one head-camera frame. Runs on the robot and in simulation (NumPy / SciPy only). |
| [src/g1pp/gauge2.py](../src/g1pp/gauge2.py) | Gauge reader, second version (NumPy / SciPy only). `gauge.py` is kept unchanged so that step 44 reproduces. |
| [src/g1pp/gauge3.py](../src/g1pp/gauge3.py) | Gauge reader, third version: `gauge2.py` (frozen with its step 45 test) with a settable minimum number of ticks. |
| [src/g1pp/gauge_found.py](../src/g1pp/gauge_found.py) | Gauge reading with learned seeing (step 57): the finder places the dial, then the trained needle reader reads it. |
| [src/g1pp/gauge_net.py](../src/g1pp/gauge_net.py) | Gauge reader with a learned needle reading (same interface as `gauge3`, so the same evaluation scripts run it). |
| [src/g1pp/gauge_trust.py](../src/g1pp/gauge_trust.py) | Robot side, step 62: which of a round's gauge readings to report, decided by a small network. |
| [src/g1pp/imu.py](../src/g1pp/imu.py) | Gravity direction from the raw pelvis IMU (gyro + accelerometer): shared sim / real code. |
| [src/g1pp/lever_net.py](../src/g1pp/lever_net.py) | Robot side, step 63: the switch lever's angle, read by a network (instead of the dark-pixel rule). |
| [src/g1pp/motor_match.py](../src/g1pp/motor_match.py) | Reference-motor matching for a frozen policy (Step 42, opt-in; nothing uses this unless a runner flag asks for it). |
| [src/g1pp/perception.py](../src/g1pp/perception.py) | Object perception from the head D435 (colour + depth) -> object position in the pelvis frame. |
| [src/g1pp/pusher_core.py](../src/g1pp/pusher_core.py) | v13 moving cube: the world model of a person / stick pushing the cube (pure torch, shared MuJoCo / Isaac). |
| [src/g1pp/robot.py](../src/g1pp/robot.py) | Unitree G1 (29 DoF) + Dex3-1 hands as an mjlab entity. |
| [src/g1pp/runtime.py](../src/g1pp/runtime.py) | Robot-side policy core: deploy_spec.json + policy.onnx -> joint targets, from real sensor values only. |
| [src/g1pp/safety.py](../src/g1pp/safety.py) | Runtime safety layer for the deployed arm policy (robot side; also run in sim by scripts/dev/check_safety.py). |
| [src/g1pp/switch_perception.py](../src/g1pp/switch_perception.py) | Selector switch from the head D435 (colour + depth): where its plate is, which way it faces, how the lever stands. |
| [src/g1pp/video.py](../src/g1pp/video.py) | Offscreen video of one env (CPU MuJoCo renderer, Mesa EGL so it never touches the shared GPUs). |
| [src/g1pp/when_to_work.py](../src/g1pp/when_to_work.py) | Robot side, step 60: a small network decides when to stop walking and start working. |
| [src/g1pp/assets/build_g1_dex3.py](../src/g1pp/assets/build_g1_dex3.py) | Build the Unitree G1 (29 DoF) + Dex3-1 hands MJCF used by this project. |


## Task: pick_place

| File | What it does |
|---|---|
| [src/g1pp/tasks/pick_place/env_cfg.py](../src/g1pp/tasks/pick_place/env_cfg.py) | G1 + Dex3 tabletop pick-and-place: cube from a random spot to a plate at another random spot. |
| [src/g1pp/tasks/pick_place/mdp/actions.py](../src/g1pp/tasks/pick_place/mdp/actions.py) | Action terms: hold-at-default for joints the policy does not drive, and a 1-D Dex3 grasp synergy. |
| [src/g1pp/tasks/pick_place/mdp/common.py](../src/g1pp/tasks/pick_place/mdp/common.py) | Task quantities from simulator state, shared by rewards / terminations / metrics (training only). |
| [src/g1pp/tasks/pick_place/mdp/events.py](../src/g1pp/tasks/pick_place/mdp/events.py) | Episode reset: table pose (height / distance), random cube and plate placement on the table. |
| [src/g1pp/tasks/pick_place/mdp/observations.py](../src/g1pp/tasks/pick_place/mdp/observations.py) | Observation terms. |
| [src/g1pp/tasks/pick_place/mdp/pusher.py](../src/g1pp/tasks/pick_place/mdp/pusher.py) | v13: the cube is moved while the robot reaches for it (the world, not the robot: sim state allowed here). |
| [src/g1pp/tasks/pick_place/mdp/rewards.py](../src/g1pp/tasks/pick_place/mdp/rewards.py) | Staged dense reward for pick-and-place (training only; uses simulator state, as rewards must). |
| [src/g1pp/tasks/pick_place/mdp/scene.py](../src/g1pp/tasks/pick_place/mdp/scene.py) | Props: table (mocap, posed per episode), cube and plate (free rigid bodies). |
| [src/g1pp/tasks/pick_place/mdp/terminations.py](../src/g1pp/tasks/pick_place/mdp/terminations.py) | When an episode ends: fall, object off the table, time (training only). |
| [src/g1pp/tasks/pick_place/rl_cfg.py](../src/g1pp/tasks/pick_place/rl_cfg.py) | PPO settings (network sizes, learning rate) of pick-and-place. |


## Task: walk

| File | What it does |
|---|---|
| [src/g1pp/tasks/walk/env_cfg.py](../src/g1pp/tasks/walk/env_cfg.py) | Goal A: walk and stand on flat ground with waist and arms commanded from outside, so the head camera can turn and lean and an arm can reach. |
| [src/g1pp/tasks/walk/stand_cfg.py](../src/g1pp/tasks/walk/stand_cfg.py) | Standing controller for hand work: hold the spot and the heading while the arm moves. |


## Task: switch

| File | What it does |
|---|---|
| [src/g1pp/tasks/switch/env_cfg.py](../src/g1pp/tasks/switch/env_cfg.py) | G1 + Dex3 turns a two-position selector switch to the commanded position, learned end to end (PPO). |
| [src/g1pp/tasks/switch/legs.py](../src/g1pp/tasks/switch/legs.py) | The switch and button tasks with the legs under the learned standing controller instead of the emulated one. |
| [src/g1pp/tasks/switch/mdp.py](../src/g1pp/tasks/switch/mdp.py) | Selector switch task: world, events, observations, rewards. |


## Task: button

| File | What it does |
|---|---|
| [src/g1pp/tasks/button/env_cfg.py](../src/g1pp/tasks/button/env_cfg.py) | G1 + Dex3 presses a push button, learned end to end (PPO): the switch task's robot, camera errors and randomisation, with a button world and its own camera reading (`g1pp.button_perception`). |
| [src/g1pp/tasks/button/mdp.py](../src/g1pp/tasks/button/mdp.py) | Push-button task: world, events, observations, rewards. |


## Task: approach

| File | What it does |
|---|---|
| [src/g1pp/tasks/approach/env_cfg.py](../src/g1pp/tasks/approach/env_cfg.py) | Walk to the panel (learned steering over the frozen learned walking policy). |
| [src/g1pp/tasks/approach/inspect_world.py](../src/g1pp/tasks/approach/inspect_world.py) | World side of the full inspection round (step 58): a pressure-gauge on the same panel as the selector switch. |
| [src/g1pp/tasks/approach/mdp.py](../src/g1pp/tasks/approach/mdp.py) | Walk to the panel: a learned steering policy on top of the frozen learned walking policy (walk_a5). |
| [src/g1pp/tasks/approach/round.py](../src/g1pp/tasks/approach/round.py) | One round with learned parts joined: walk to the panel, then turn the switch (evaluation world, not a training task). |
| [src/g1pp/tasks/approach/search.py](../src/g1pp/tasks/approach/search.py) | Walk to the panel, learning to look for it first (step 56). A copy of the walk task; that one is unchanged. |
| [src/g1pp/tasks/approach/stop.py](../src/g1pp/tasks/approach/stop.py) | Walk to the panel AND decide, by the policy itself, when to stop walking and start working (step 54). |


## Pick and place: VLA and simulator studies (`scripts/vla/`)

| Folder / file | What it holds |
|---|---|
| [build_dataset.py](../scripts/vla/build_dataset.py), [gr00t_bridge_server.py](../scripts/vla/gr00t_bridge_server.py), [isaac_vla_scene.py](../scripts/vla/isaac_vla_scene.py) | VLA: demonstrations to a GR00T dataset, the server that runs the model, the Isaac test scene |
| [q16/](../scripts/vla/q16/), [q22/](../scripts/vla/q22/) | Command timing; learned shape selector (which object the instruction means) |
| [q24/](../scripts/vla/q24/) | The Isaac benchmark of part A (`scene_look.py`), the look-again and hold controllers, run queues and analyses of steps 24-40 |
| [q41/](../scripts/vla/q41/), [q42/](../scripts/vla/q42/), [q43/](../scripts/vla/q43/) | Feedback gating, motor-model matching, mixed shapes (steps 41-43; not adopted) |
| [tests/](../tests/) | Unit tests: camera timing, safety layer, real-robot file formats, scoring |
