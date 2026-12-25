---
name: everything-learned-goal
description: "24 Dec: end goal is every task done by learned policies (RL or VLA) under the hard rules; sim true gauge value approved as training answer; random gauge/button/switch each episode"
metadata:
  node_type: memory
  type: project
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-24T21:44:37.987Z
---

On 2026-12-24 the user said that at the end everything must happen with learning and policies (RL or VLA, using what we already have), every task, under the hard rules.

The same day the user approved using the simulator's true gauge value as the training label for a learned gauge reader (the answer only, never a robot input), and asked that the gauge value, the button position and the switch position be random every time. Training was to start once the then-running tests finished and everything was ready.

Night of 24 Dec the user added: don't stop during the night, keep going until it is solved; keep the hard rules; write every step into NOTES.md in detail; make everything learned.

**Why:** gauge reading, button press, switch turning and walk-to-target steering are hand-written code; only walking, standing and pick-and-place are learned.

**How to apply:** treat scripted controllers as baselines or teachers that use real inputs only, not as the final method. Sim state stays in critic and reward only, see [[no-privileged-obs-rule]]; the gauge-reader label is the one approved supervised use, ask before any other. Related: [[main-conference-target]], [[inspection-goal]].
