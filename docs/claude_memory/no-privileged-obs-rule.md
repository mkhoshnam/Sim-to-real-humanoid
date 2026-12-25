---
name: no-privileged-obs-rule
description: Hard rule for the G1 pick-place project — actor policy may use only real-robot-available inputs, produced from raw simulated sensors by the real pipeline; no simulator labels/ground truth at all, even with noise
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-04T21:21:50.053Z
---

The user's HARD RULE for the humanoid pick-and-place RL project: the deployed policy must use NO simulator information and nothing that blocks sim-to-real. "Anything means anything" (user, 2026-12-04): every actor input must be computed from raw simulated sensor data (rendered RGB / depth images, encoder readings, IMU) by the same code that would run on the real robot. Simulator ground truth or labels with noise added on top do NOT count as realistic: e.g. using the simulator's semantic segmentation mask (plus synthetic noise) for object detection was a violation — the mask must come from colour thresholding of the rendered RGB image. Privileged info is allowed only in the critic and rewards (asymmetric actor-critic; the user accepted this).

**Why:** the goal is transfer to the real robot (and zero-shot sim-to-sim MuJoCo→Isaac). The user was angry when I described sim segmentation masks as "idealised" after having audited them as ✅ — I must flag any such shortcut upfront, never mark it OK.
**How to apply:** for each actor input, trace it back to a raw sensor the real G1 has; if any step uses a simulator label, true pose, contact or ground truth (even noised), it violates the rule — fix it or tell the user immediately. Applies to MuJoCo training and the Isaac evaluation alike. Document each input in docs/DESIGN.md. See [[g1-pick-place-setup]].

**24 Dec 2026, widened:** "no simulator privilege at all, for everything, from walking to doing the task". The rule covers the whole pipeline, not only learned actors: hand-written controllers, abort / fall detection (from the IMU, never a simulator termination flag), success checks (camera), and what the "operator" tells the robot (give realistic figures with error, not exact simulator values; do not assume a perfect camera calibration).
