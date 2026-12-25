# Step 43 result: neither fine-tune passes (23 Dec)

**What was tried.** v17b fine-tuned for 800 iterations in two copies. V20a: success needs the object to end in its spawn orientation, plus a penalty for tipping it while held. V20b: the same, plus 30 camera-derived shape numbers (colour mask on depth, waist encoders, IMU gravity; no labels, no table height). Actor inputs stay real-robot only.

**Screen (rules fixed before results).** MuJoCo and Isaac, four objects, new seeds 24-26, 1,536 episodes per cell, paired layouts. Pass = stable finish +10 pp over v17b in both engines.

| | MuJoCo | Isaac |
|---|---|---|
| v17b stable % | 37.2 | 44.8 |
| V20a minus v17b, pp | +3.3 [+0.5, +6.2] | -0.7 [-3.8, +2.5] |
| V20b minus v17b, pp | +5.6 [+2.8, +8.4] | -3.6 [-6.8, -0.6] |
| V19c (older run) minus v17b, pp | +4.0 [+1.5, +6.5] | +2.1 [-0.9, +5.1] |

Neither passes. Neither beats V19c in both engines.

**What the recordings show.**
- Cylinder tilt above 20 degrees at first lift: v17b 60 / 57 % (MuJoCo / Isaac), V20a 59 / 59, V20b 52 / 54. The upright goal barely changed the grasp. The tilt penalty was about 1 % of the success reward in the training logs, probably too weak.
- The shape input cannot estimate lean (one camera, top and front only).
- The shape input reads differently across renderers (height off by 2-5 mm, bottom-slice width by 2.7 standard deviations at identical starts). Likely why V20b drops in Isaac; not tested.

**Decision.** Stop as planned. v17b stays the reference. No further variants of this idea.

**Question for you.** Grasp-time tipping is still the largest visible problem with cylinders, and more reward shaping on the same fine-tune did not move it. Is there a direction you would defend that does not depend on seeing lean from one camera? Please give the expected gain and the evidence for it from data we already have.

Details: NOTES.md, Step 43; numbers: output/vla/q43/report/screen.md.
