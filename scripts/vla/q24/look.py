"""Step 25: when to act, abstain or look again. Sensor side only.

Inputs: the selector's own scores (head RGB), the noun parsed from the instruction, the waist-yaw encoder and the
robot's own previous command. No scene handle, object poses, target ids, candidate counts from the scene or outcomes.

Trigger (fixed before any Step 25 test, same 0.5 threshold as the Step 22 holdout diagnostic):
  T1  the selector found exactly one candidate and its shape disagrees with the noun (agreement < 0.5), or
  T2  no candidate was found during the initial selection window (8 capture frames).
Modes:
  none     always act (Steps 22/23 behaviour)
  abstain  on a trigger, hold still for the rest of the episode (counted as not done)
  look     on a trigger, hold the arm, turn the waist to LOOK_YAW at the robot's normal waist speed limit, wait until the
           waist encoder is within YAW_TOL (or TURN_TIMEOUT), re-select on the new image (up to 8 frames), then hand
           over to the expert if the chosen candidate agrees with the noun; otherwise abstain.
The turn direction is fixed calibration, not scene knowledge: at the start pose the head camera covers the expert's
workspace (cube_y [-0.38, 0.10] m) on the left but not its right end (Step 24), so a second view looks right.
Waist yaw is positive to the robot's left, so right is negative.
"""
import torch

INIT, ACT, TURN, SELECT, ABSTAIN = range(5)
NAMES = {INIT: "init", ACT: "act", TURN: "turn", SELECT: "select", ABSTAIN: "abstain"}
LOOK_YAW = -0.35       # rad, inside the expert's own waist-yaw command range (scale 0.4)
YAW_TOL = 0.03         # rad
TURN_TIMEOUT_S = 2.0
SELECT_FRAMES = 8
THRESHOLD = 0.5


class Look:
    def __init__(self, mode, nouns, n, device):
        assert mode in ("none", "abstain", "look")
        self.mode, self.nouns, self.n = mode, nouns, n
        self.phase = torch.full((n,), INIT, dtype=torch.long, device=device)
        self.turn_start = torch.zeros(n, dtype=torch.long, device=device)
        self.select_tries = torch.zeros(n, dtype=torch.long, device=device)
        self.log = [dict(trigger=None, first=None, second=None, turn_steps=None, final=None) for _ in range(n)]

    def agreement(self, i, score):
        cls = self.nouns[i]
        return score if cls == 1 else 1.0 - score

    def need_select(self, identity):
        """Envs that should run identity.initialize on this capture frame."""
        init = (self.phase == INIT) & ~identity.locked & (identity.frame <= 7)
        sel = (self.phase == SELECT) & ~identity.locked & (self.select_tries < SELECT_FRAMES)
        return init | sel

    def after_select(self, identity, attempted, step, arm_cmd):
        """Called right after identity.initialize(); attempted = envs that were offered a frame."""
        newly = identity.locked & attempted
        for i in torch.where(newly)[0].tolist():
            lg = identity.logs[i]
            scores, idx = lg["scores"], lg["index"]
            if self.phase[i] == INIT:
                self.phase[i] = ACT
                self.log[i]["first"] = lg
                if self.mode != "none" and self.nouns[i] is not None and len(scores) == 1 and \
                        self.agreement(i, scores[0]) < THRESHOLD:
                    self._trigger(i, "lone candidate contradicts noun", identity, step, arm_cmd)
            elif self.phase[i] == SELECT:
                self.log[i]["second"] = lg
                ok = self.nouns[i] is None or self.agreement(i, scores[idx]) >= THRESHOLD
                self.phase[i] = ACT if ok else ABSTAIN
                if not ok:
                    identity.locked[i] = False
        # retries
        tried = attempted & ~identity.locked
        self.select_tries[tried & (self.phase == SELECT)] += 1
        for i in torch.where((self.phase == SELECT) & (self.select_tries >= SELECT_FRAMES) & ~identity.locked)[0].tolist():
            self.phase[i] = ABSTAIN
            self.log[i]["second"] = "no candidate"
        if identity.frame >= 7:  # end of the initial window without any candidate
            for i in torch.where((self.phase == INIT) & ~identity.locked)[0].tolist():
                self.phase[i] = ACT  # 'none': the expert runs with no target, as in Steps 22/23
                if self.mode != "none":
                    self._trigger(i, "no candidate", identity, step, arm_cmd)

    def _trigger(self, i, why, identity, step, arm_cmd):
        self.log[i]["trigger"] = why
        identity.locked[i] = False  # the expert gets no target mask while not acting
        if self.mode == "abstain":
            self.phase[i] = ABSTAIN
        else:
            self.phase[i] = TURN
            self.turn_start[i] = step

    def update_turn(self, yaw_enc, step, dt):
        """Waist encoder reached the look yaw (or timeout) -> re-select."""
        turning = self.phase == TURN
        done = turning & (((yaw_enc - LOOK_YAW).abs() < YAW_TOL) | ((step - self.turn_start) * dt > TURN_TIMEOUT_S))
        for i in torch.where(done)[0].tolist():
            self.phase[i] = SELECT
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])

    def override(self, prev_arm, arm_cmd, gc, arm_step):
        """Commands for envs that are turning, selecting or abstaining: hold the arm (from the robot's own last
        command), hand open; while looking, ramp waist yaw (arm_ids[0]) at the normal rate limit."""
        off = (self.phase == TURN) | (self.phase == SELECT) | (self.phase == ABSTAIN)
        if not off.any():
            return arm_cmd, gc, off
        held = prev_arm.clone()
        look = (self.phase == TURN) | (self.phase == SELECT)
        yaw = prev_arm[:, 0] + (LOOK_YAW - prev_arm[:, 0]).clamp(-arm_step[0], arm_step[0])
        held[:, 0] = torch.where(look, yaw, prev_arm[:, 0])
        arm_cmd = torch.where(off[:, None], held, arm_cmd)
        gc = torch.where(off[:, None], torch.full_like(gc, -1.0), gc)
        return arm_cmd, gc, off

    def finish(self):
        for i, lg in enumerate(self.log):
            lg["final"] = NAMES[int(self.phase[i])]
        return self.log
