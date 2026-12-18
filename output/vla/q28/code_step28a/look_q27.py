"""Step 27: look_t.py (Step 26b, kept unchanged) with the reviewer's corrections (scene_look.py --timing q27).

Changes against LookT, nothing else:
  1. Settle from the same noisy encoder measurements the motor policy receives (obs joint_pos / joint_vel of
     waist_yaw, i.e. encoder + bias + per-step noise), never the simulator's joint velocity. Causal filter over the last
     SETTLE_WINDOW steps: mean position, velocity = inverse-variance fusion of the least-squares slope of the positions
     and the mean of the velocity samples. Settled when |mean - LOOK_YAW| < YAW_TOL and |velocity| < SETTLE_VEL hold for
     SETTLE_SUSTAIN consecutive steps (all samples taken after the turn started).
  2. First-view timeout without a fresh estimate: abstain ('timeout_no_estimate') unless stale_first='release'
     (the Step 26b behaviour, 'released_stale'), so the expert never reaches without an estimate of the selected track.
  3. Two control modes: 'always' turns and re-selects on every request (whatever the first view showed); 'wait' does
     everything 'look' does but keeps the waist still for DWELL_STEPS instead of turning, then re-selects from the same
     view (same frame budget, same decision rule).
Inputs: selector scores on delivered head RGB, the noun, noisy waist encoder position/velocity, the robot's own
commands, its tracker's validity and capture timestamps. No simulator state.
"""
import torch

from look import LOOK_YAW, YAW_TOL, TURN_TIMEOUT_S
import look_t as LT
from look_t import LookT, INIT, ACT, TURN, SELECT, WAIT

SETTLE_VEL = LT.SETTLE_VEL      # 0.05 rad/s, as Step 26b
SETTLE_WINDOW = 10              # steps (0.2 s)
SETTLE_SUSTAIN = 3              # consecutive steps
DWELL_STEPS = 57                # 'wait': Step 26b median turn (51 steps) + expected filter delay (~6 steps)
POS_NOISE = 0.01 / 3 ** 0.5     # sd of the policy's uniform joint_pos noise (train_noise.joint_pos = 0.01)
VEL_NOISE = 0.3 / 3 ** 0.5      # sd of the policy's uniform joint_vel noise (train_noise.joint_vel = 0.3)


class LookQ27(LookT):
    def __init__(self, mode, nouns, n, device, latency_steps, dt, stale_first="abstain"):
        assert mode in ("none", "abstain", "look", "always", "wait") and stale_first in ("abstain", "release")
        super().__init__("look" if mode in ("always", "wait") else mode, nouns, n, device, latency_steps)
        self.mode, self.stale_first = mode, stale_first
        w = SETTLE_WINDOW
        self.buf_p = torch.zeros(n, w, device=device)
        self.buf_v = torch.zeros(n, w, device=device)
        self.ok_run = torch.zeros(n, dtype=torch.long, device=device)
        t = (torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2) * dt
        self.slope_w = t / (t * t).sum()                       # least-squares slope weights
        var_s = POS_NOISE ** 2 / float((t * t).sum())
        var_m = VEL_NOISE ** 2 / w
        self.a_s = var_m / (var_s + var_m)                     # fusion weight of the slope
        self.trace = dict(v_hat=[], p_hat=[])                  # for the offline check (recording only)

    def _after(self, identity, offered, due, it, step):
        if self.mode == "always":  # every first-view lock turns, whatever the scores
            newly = identity.locked & offered & (self.phase == INIT)
            for i in torch.where(newly)[0].tolist():
                lg = identity.logs[i]
                self.log[i]["first"] = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]),
                                            delivered_step=int(step))
                self._trigger(i, "always", identity, step)
        super()._after(identity, offered, due, it, step)

    def update(self, step, dt, yaw_meas, yaw_vel_meas, est_valid, est_capture_s):
        self.buf_p = torch.roll(self.buf_p, -1, 1)
        self.buf_v = torch.roll(self.buf_v, -1, 1)
        self.buf_p[:, -1] = yaw_meas
        self.buf_v[:, -1] = yaw_vel_meas
        p_hat = self.buf_p.mean(1)
        v_hat = self.a_s * (self.buf_p * self.slope_w).sum(1) + (1 - self.a_s) * self.buf_v.mean(1)
        turning = self.phase == TURN
        full = (step - self.turn_start) >= SETTLE_WINDOW  # window holds only samples taken after the turn started
        if self.mode == "wait":
            ok = torch.zeros_like(turning)
            reached = turning & ((step - self.turn_start) >= DWELL_STEPS)
        else:
            ok = turning & full & ((p_hat - LOOK_YAW).abs() < YAW_TOL) & (v_hat.abs() < SETTLE_VEL)
            self.ok_run = torch.where(ok, self.ok_run + 1, torch.zeros_like(self.ok_run))
            reached = turning & (self.ok_run >= SETTLE_SUSTAIN)
        timeout = turning & ~reached & ((step - self.turn_start) * dt > TURN_TIMEOUT_S)
        for i in torch.where(reached)[0].tolist():
            self.phase[i] = SELECT
            self.settle_step[i] = step
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "dwell_done" if self.mode == "wait" else "reached"
            self._ev(i, step, "settled", p_hat=float(p_hat[i]), v_hat=float(v_hat[i]))
        for i in torch.where(timeout)[0].tolist():
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "turn_timeout"
            self._abstain(i, step, "turn_timeout")
        waiting = self.phase == WAIT
        fresh = waiting & est_valid & (est_capture_s >= self.lock_step.double() * dt - 1e-9)
        late = waiting & ~fresh & ((step - self.lock_step) * dt > LT.WAIT_TIMEOUT_S)
        for i in torch.where(fresh)[0].tolist():
            self.phase[i] = ACT
            self._ev(i, step, "release", reason="fresh estimate")
        for i in torch.where(late)[0].tolist():
            if self.second[i]:
                self._abstain(i, step, "no fresh estimate after second view")
            elif self.stale_first == "release":
                self.phase[i] = ACT
                self._ev(i, step, "release", reason="released_stale")
            else:
                self._abstain(i, step, "timeout_no_estimate")
        self.trace["v_hat"].append(v_hat.cpu())
        self.trace["p_hat"].append(p_hat.cpu())

    def override(self, prev_arm, arm_cmd, gc, arm_step):
        off = self.phase != ACT
        if not off.any():
            return arm_cmd, gc, off
        held = prev_arm.clone()
        if self.mode != "wait":  # 'wait' keeps the waist where it is
            look = (self.phase == TURN) | (self.phase == SELECT)
            yaw = prev_arm[:, 0] + (LOOK_YAW - prev_arm[:, 0]).clamp(-arm_step[0], arm_step[0])
            held[:, 0] = torch.where(look, yaw, prev_arm[:, 0])
        arm_cmd = torch.where(off[:, None], held, arm_cmd)
        gc = torch.where(off[:, None], torch.full_like(gc, -1.0), gc)
        return arm_cmd, gc, off
