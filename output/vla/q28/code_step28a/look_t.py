"""Step 26b: timing-corrected act / abstain / look controller (scene_look.py --timing fixed). Sensor side only.

Same trigger, thresholds, turn target and modes as look.py (Step 25, kept unchanged as the 'legacy' reference).
Only WHEN the controller may act on evidence changes:
  1. Delivery. A high-resolution frame captured at step s reaches the selector at s + L_i + COMPUTE_STEPS, where L_i is
     the env's RGB-D delivery latency (the same per-episode draw the expert's camera stream uses) and COMPUTE_STEPS
     covers the selector's own computation. Decisions take effect only then.
  2. Shared initial hold. Every mode, including always-act, holds the arm (own previous command, hand open) until the
     first decision has been delivered.
  3. Fresh estimate before release. After any (re)selection that takes effect at step t, the arm stays held until the
     robot's tracker has accepted a cube detection whose camera capture time is >= t (robot-side timestamps), i.e. a
     detection of the newly selected track. Timeout WAIT_TIMEOUT_S: after the first view release anyway (logged
     'released_stale'); after a second view abstain (logged).
  4. Settle before the second view. The turn ends when the waist-yaw encoder is within YAW_TOL of LOOK_YAW and its
     encoder velocity is below SETTLE_VEL; only frames captured after that are offered. Turn timeout -> abstain,
     logged as 'turn_timeout' (separately from reaching the angle).
Inputs: selector scores on delivered head RGB, the instruction noun, waist encoder position/velocity, the robot's own
commands and its tracker's validity and capture timestamps. No simulator state.
"""
import torch

from look import LOOK_YAW, THRESHOLD, YAW_TOL, TURN_TIMEOUT_S, SELECT_FRAMES

INIT, ACT, TURN, SELECT, ABSTAIN, WAIT = range(6)
NAMES = {INIT: "init", ACT: "act", TURN: "turn", SELECT: "select", ABSTAIN: "abstain", WAIT: "wait"}
COMPUTE_STEPS = 1        # 20 ms selector computation (measured ~6 ms/env batched in sim; robot timing to be measured)
WAIT_TIMEOUT_S = 1.0
SETTLE_VEL = 0.05        # rad/s waist-yaw encoder velocity
INIT_FRAMES = 8          # initial selection window: capture frames 0..7, as legacy


class LookT:
    def __init__(self, mode, nouns, n, device, latency_steps):
        assert mode in ("none", "abstain", "look")
        self.mode, self.nouns, self.n, self.dev = mode, nouns, n, device
        self.delay = latency_steps.to(device).long() + COMPUTE_STEPS  # per env, steps from capture to decision
        self.phase = torch.full((n,), INIT, dtype=torch.long, device=device)
        self.turn_start = torch.zeros(n, dtype=torch.long, device=device)
        self.settle_step = torch.full((n,), 10 ** 9, dtype=torch.long, device=device)
        self.lock_step = torch.full((n,), -1, dtype=torch.long, device=device)
        self.second = torch.zeros(n, dtype=torch.bool, device=device)
        self.select_tries = torch.zeros(n, dtype=torch.long, device=device)
        self.pending = []  # dicts: step, frame, high (uint8 [N,H,W,3]), ok, cand
        self.log = [dict(trigger=None, first=None, second=None, turn_steps=None, turn_end=None, events=[], final=None)
                    for _ in range(n)]

    def agreement(self, i, score):
        return score if self.nouns[i] == 1 else 1.0 - score

    def _ev(self, i, step, what, **kw):
        self.log[i]["events"].append(dict(step=int(step), what=what, **kw))

    # ---- capture side -------------------------------------------------------------------------------------------
    def capture_need(self, identity, step):
        """Envs that may use the frame captured now (decided again at delivery)."""
        init = (self.phase == INIT) & ~identity.locked & (identity.frame < INIT_FRAMES)
        sel = (self.phase == SELECT) & ~identity.locked & (self.select_tries < SELECT_FRAMES) & (step >= self.settle_step)
        return init | sel

    def store(self, step, frame, high_u8, ok, cand):
        self.pending.append(dict(step=step, frame=frame, high=high_u8, ok=ok.clone(), cand=cand.clone()))

    # ---- delivery side ------------------------------------------------------------------------------------------
    def deliver(self, identity, step):
        """Run the selector on frames whose delivery time is now (per env). Call at the start of a step."""
        keep = []
        for it in self.pending:
            due = it["step"] + self.delay == step
            if due.any():
                eligible = ((self.phase == INIT) & (it["frame"] < INIT_FRAMES)) | \
                           ((self.phase == SELECT) & (it["step"] >= self.settle_step))
                offered = due & it["ok"] & it["cand"] & eligible & ~identity.locked
                if offered.any():
                    identity.initialize(it["high"], offered)
                self._after(identity, offered, due, it, step)
            if (it["step"] + self.delay > step).any():
                keep.append(it)
        self.pending = keep

    def _after(self, identity, offered, due, it, step):
        newly = identity.locked & offered
        for i in torch.where(newly)[0].tolist():
            lg = identity.logs[i]
            scores, idx = lg["scores"], lg["index"]
            rec = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]), delivered_step=int(step))
            if self.phase[i] == INIT:
                self.log[i]["first"] = rec
                if self.mode != "none" and self.nouns[i] is not None and len(scores) == 1 and \
                        self.agreement(i, scores[0]) < THRESHOLD:
                    self._trigger(i, "lone candidate contradicts noun", identity, step)
                else:
                    self._wait(i, step, second=False)
            elif self.phase[i] == SELECT:
                self.log[i]["second"] = rec
                if self.nouns[i] is None or self.agreement(i, scores[idx]) >= THRESHOLD:
                    self._wait(i, step, second=True)
                else:
                    identity.locked[i] = False
                    self._abstain(i, step, "second view contradicts noun")
        tried = offered & ~identity.locked & (self.phase == SELECT)
        self.select_tries[tried] += 1
        for i in torch.where((self.phase == SELECT) & (self.select_tries >= SELECT_FRAMES) & ~identity.locked)[0].tolist():
            self.log[i]["second"] = "no candidate"
            self._abstain(i, step, "no candidate in second view")
        # end of the initial window: the last window frame was delivered and nothing was selected
        if it["frame"] >= INIT_FRAMES - 1:
            for i in torch.where(due & (self.phase == INIT) & ~identity.locked)[0].tolist():
                if self.mode == "none":
                    self.phase[i] = ACT  # always-act: the expert runs with no target, as in Steps 22/23
                    self._ev(i, step, "release", reason="no candidate in window")
                else:
                    self._trigger(i, "no candidate", identity, step)

    def _wait(self, i, step, second):
        self.phase[i] = WAIT
        self.lock_step[i] = step
        self.second[i] = second
        self._ev(i, step, "lock", second=bool(second))

    def _abstain(self, i, step, why):
        self.phase[i] = ABSTAIN
        self._ev(i, step, "abstain", reason=why)

    def _trigger(self, i, why, identity, step):
        self.log[i]["trigger"] = why
        identity.locked[i] = False
        self._ev(i, step, "trigger", reason=why)
        if self.mode == "abstain":
            self._abstain(i, step, why)
        else:
            self.phase[i] = TURN
            self.turn_start[i] = step

    # ---- every step, after the RGB-D stream update ------------------------------------------------------------
    def update(self, step, dt, yaw_enc, yaw_vel, est_valid, est_capture_s):
        turning = self.phase == TURN
        reached = turning & ((yaw_enc - LOOK_YAW).abs() < YAW_TOL) & (yaw_vel.abs() < SETTLE_VEL)
        timeout = turning & ~reached & ((step - self.turn_start) * dt > TURN_TIMEOUT_S)
        for i in torch.where(reached)[0].tolist():
            self.phase[i] = SELECT
            self.settle_step[i] = step  # frames captured from now on
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "reached"
            self._ev(i, step, "settled")
        for i in torch.where(timeout)[0].tolist():
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "turn_timeout"
            self._abstain(i, step, "turn_timeout")
        waiting = self.phase == WAIT
        fresh = waiting & est_valid & (est_capture_s >= self.lock_step.double() * dt - 1e-9)
        late = waiting & ~fresh & ((step - self.lock_step) * dt > WAIT_TIMEOUT_S)
        for i in torch.where(fresh)[0].tolist():
            self.phase[i] = ACT
            self._ev(i, step, "release", reason="fresh estimate")
        for i in torch.where(late)[0].tolist():
            if self.second[i]:
                self._abstain(i, step, "no fresh estimate after second view")
            else:
                self.phase[i] = ACT
                self._ev(i, step, "release", reason="released_stale")

    def override(self, prev_arm, arm_cmd, gc, arm_step):
        """Hold (own previous command, hand open) in every phase except ACT; ramp waist yaw while turning/selecting."""
        off = self.phase != ACT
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
