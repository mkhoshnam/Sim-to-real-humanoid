---
name: inspection-goal
description: "2026-12-23 user chose goal A (inspection round, gauge reading) first; then how B (table pick-place) helps it, then C (inspection with hands)"
metadata:
  node_type: memory
  type: project
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-23T20:07:43.660Z
---

On 2026-12-23 the user chose the engineering goal: **A, inspection round** (robot reads a gauge, takes another view or says "not sure", later walks there). Afterwards: see how **B** (table pick-and-place, built so far) can help, then **C** (inspection with hands: press a button, turn a knob). "Continue, for now just go for A."

**Why:** earlier work ran experiments and research questions before any goal was fixed; the user wants goal, then what we have, what is missing, how to fill it. Kiefer relevance: their public page names inspection and gauge reading, not manipulation.

**How to apply:** work on A in simulation, one milestone at a time, without asking between steps; don't go back to grasp-success tuning unless it serves A. The rules in [[no-privileged-obs-rule]] also cover the gauge reader (camera pixels, encoders, IMU only). Plan and status: NOTES.md step44.

**23/24 Dec night:** user said "continue with the Isaac test and harder gauges. continue during the night and improve and go to next step b and C whenever it is needed". So work on without waiting: A (harder gauges + Isaac: NOTES step45; then walk to the panel: step46), then C (press a button) when A's round works; B only where it is needed for A/C. Still no commits.
**24 Dec morning:** after good results on the button, go on to **turning a knob, industrial style** (user asked to be told when the current run finishes).
**24 Dec 11:45:** A round + button press done and written up (NOTES step46: 38/48 pressed, 0 wrong readings, clean seeds). Videos sorted per task in output/video/<task>/. Next: turn a selector switch (step47).
