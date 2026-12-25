---
name: finder-labels-approved
description: "25 Dec: simulator true values approved as training answers for the perception networks (dial, panel, lever angle, button, lamp); run-time inputs stay camera + body sensors"
metadata:
  node_type: memory
  type: project
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-25T09:15:31.181Z
---

On 2026-12-25 Claude asked: "May I use the simulator's true positions as training answers for the networks that find the dial and the panel, with the robot getting only its camera and body sensors while working?" The user answered: "ok go with steps and do that, make it as more realstic as possible and it should be ready later for real robot, but real robot for later, so continue".

Approved steps, in order: 1 test the walking trainings; 2 make the walk not lose the panel; 3 learned seeing (dial and panel finder networks instead of colour/depth code); 4 one full inspection round (walk, read gauge, press or turn); 5 VLA instructions. Research question for the paper still open.

**Why:** the user wants everything learned and usable on the real G1 later. They first asked whether simulator positions are cheating; they accept it as a training answer only, never a robot input.

Later on 25 Dec Claude asked about the switch lever angle, button and lamp networks the same way. The user answered: "ok I told you learn everything, if nothing is running try to train those as well, I wnat everything is running, if something is runnig tell me what?" Claude took this as approval and said so to the user.

**How to apply:** covers training answers for the perception networks: dial, panel, gauge value, lever angle, button cap, lamp. A new kind of use (for example a teacher policy with true state) still needs a question. Randomise heavily, keep run-time inputs camera + body sensors, keep networks small enough for the robot. No real-robot tests yet. See [[no-privileged-obs-rule]], [[everything-learned-goal]].
