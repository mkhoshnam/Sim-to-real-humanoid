---
name: no-real-robot-talk-for-now
description: "Robot/camera not connected to this PC — don't propose real-robot or real-camera tests; focus on simulation work"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-16T12:36:18.520Z
---

Don't propose or discuss real-robot tests, real-camera recordings or hardware checks for now (user, Dec 16 2026: "for now don't talk about real robot because it is not connected to this pc, just focus on other thing").

**Why:** the G1 (and its camera) is not connected to this machine, so such proposals are not actionable.

**How to apply:** plan and report only simulation work (Isaac/MuJoCo); for transfer risk use stronger sim variation (calibration, lighting, materials, rendering, sensor noise) instead. The sim-only actor-input rule still holds ([[no-privileged-obs-rule]]). Revisit when the user says the robot is connected.
