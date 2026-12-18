# Real-robot data protocol: camera clips and the first powered grasp trial

Status: written 2026-12-11 without hardware access. The tools below are untested. The first session should start
with `record_d435.py --dry_check` and a short `log_robot_state.py` run, to confirm the topics, rates and clocks.

All times use one host clock (`time.time()` on the PC running the tools). The camera tool switches the D435 to
RealSense "global time", so frame timestamps are on that same clock. The dry check prints the timestamp domain;
do not use recordings that print the WARNING.

## A. Camera clips (no arm motion; the robot stands under its own balance controller)

Setup for every clip:
- the real table, cube and plate;
- room lights as they will be for the trials;
- auto-exposure on (the deploy setting);
- 848×480 at 30 fps;
- the camera mounted and calibrated (`scripts/real/calibrate_camera.py`).

Write down the cube and plate colours and the lighting in `--note`.

| Clip | What happens | Length | What it measures |
|---|---|---|---|
| `still` | Robot, cube and plate still; 3 cube positions (near / centre / far right), one clip each. Tape-measure the cube and plate in the pelvis frame. | 20 s each | position bias and noise; velocity noise at rest (sim: p90 0.16 m/s) |
| `cube_moving` | Robot still. Push the cube slowly, then faster, across the reach area, by hand or with a stick from behind. | 20 s | velocity estimate against speed (from a side video or tape marks); behaviour during partial occlusion |
| `waist_sweep` | Cube fixed. The operator turns the waist slowly (yaw about ±0.3 rad, pitch about 0.15 rad) with the normal controller. The recorder never commands the robot. | 20 s | frame-to-encoder alignment: a fixed cube must stay fixed in the pelvis frame; residual motion means a timing offset |
| `occlusion` | Robot still. A hand passes in front of the cube and stays around it. | 20 s | lost and partial detections, false positives from skin |

Commands:
```
python scripts/real/record_d435.py --clip still --seconds 20 --iface <eth> --note "red cube, white plate, ceiling lights"
uv run python scripts/real/check_perception.py <clip dir> --sequence --calib <camera_calib.json> --out output/real/<clip>
```
Pass criteria (before any training change):
- `still`: cube position within 2 cm of the tape measurement after the known surface-centroid bias (1–2 cm).
- `waist_sweep`: apparent motion of the fixed cube under 2 cm.
- All clips: capture-to-arrival delay inside the trained range; frame drops under 2%.

Bring back the clip folders and `report.json` files. They set the noise and delay ranges for the next training
change.

## B. First powered grasp trial (only after A passes and the safety layer is calibrated)

Prerequisites:
- `src/g1pp/safety.py` is running in enforce mode on the robot, with the config calibrated **for the policy being
  deployed** (`scripts/dev/check_safety.py`). Current candidate: `output/deploy/v17b5400/` (policy.onnx,
  deploy_spec.json, safety_cfg.json, SHA256SUMS; check the sums on the robot PC). These thresholds come from
  simulation: treat the first session as their verification, not as proof.
- The hardware controller (arm_sdk weight ramp, Dex3 command path, e-stop) and the monitor's hold / latch behaviour are
  verified first with the robot supported and no policy running (monitor fed a scripted target that violates a limit).
- The table setup constants are measured: table top height and front edge, in the pelvis frame.
- Deploy speed is 0.75.
- An operator holds the e-stop.
- Nobody is within reach of the right arm.

Logging (start all of these before the policy, stop them after):
- `python scripts/real/log_robot_state.py --seconds 120 --out output/real/trials/grasp_NN.npz` records, on the
  same clock:
  - joint q, dq, `tau_est` and the IMU;
  - the arm targets sent (`rt/arm_sdk`);
  - Dex3 finger state and targets.
- `record_d435.py --clip other` for the head camera, which is also the policy input.
- A side-view video with a visible clock (phone or webcam) showing the hand, cube and plate.
- The safety monitor's flags at 50 Hz, saved by the deployment loop.

Procedure:
0. Hand-only check, robot supported, no policy, no cube: command the Dex3 synergy open → closed → open three times at
   the deployed rate (and a hold at 50 % closure). Log `hand_cmd` and `hand` (log_robot_state.py). Compare commanded
   and measured finger q for **both closing and opening** (lag, overshoot, final error); the policy was trained with
   ±30 % finger gains and a 0.7–1.3× synergy rate: anything outside that is a sim-to-real gap to report before trials.
   Then the same with the cube held in the hand by an operator (blocked fingers: steady-state error and tau_est).
1. Arm-only dry run, with the cube removed and the hand command forced open. Check:
   - the reach stays above the table;
   - no safety trips;
   - tracking error and torques are inside the calibrated ranges.
2. Supported static cube, 5 trials (the reviewer's first powered test). Stop at the first unexpected trip or table
   contact. For each: commanded vs measured closure from the first close until lift, and opening at release.
3. Then moving-cube trials (`cube_moving`-style pushes), 5 trials.

Per trial, write down:
- outcome (success / miss / drop / trip);
- the time and cause of the first safety flag;
- finger closure at contact (commanded and measured) and at release (opening);
- whether the cube slipped in the hand (from the side video), and how far it was lifted before slipping;
- where the hand closed on the cube (fingertips vs deep in the hand): the simulator's main failure is a shallow
  fingertip grasp that slips out in the first 2–3 cm of lift (NOTES 2g, `check_grasp_fail.py`).

Timing caveat: `record_d435.py` measures capture → arrival → alignment only. Perception, policy inference, command
transport and the motor response are not in that number; get the end-to-end delay from the trial logs (camera frame
capture time → change in `rt/arm_sdk` target → change in measured q).
