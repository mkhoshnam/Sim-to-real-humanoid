"""Step 28A: look_q27.py (Step 27, kept unchanged) plus the controls and options the Step 26-27 review asked for
(scene_look.py --timing q28). Sensor side only.

New modes
  keep   every request: if the first view gives no defensible target (no candidate, or a lone candidate that
         contradicts the noun) abstain; otherwise wait for a fresh RGB-D estimate of the chosen track (else abstain),
         then turn to LOOK_YAW KEEPING the first-view choice (no re-ranking). The
         12 px image window follows the track through the turn by reprojection: the track's last RGB-D estimate in the
         pelvis frame (noisy waist encoders, nominal camera calibration) is projected with the current encoder pose
         before each capture (scene_look.py). Release needs a fresh estimate captured after the settle; else abstain.
  hold   every request: hold still for a per-env duration drawn from the Step 27 always-look turn-time distribution
         (output/vla/q28/hold_steps.json, prespecified; own generator), then re-select from the same view with the
         'wait' rule. The time control for 'always'.
Options (any turning mode)
  clear    before turning, if the own elbow command is below CLEAR_ELBOW (forearm pointing forward, hand over the
           table at object height: Step 27 traces put every turn disturbance there, the right fingers sweeping into the
           right object), move the arm with its own rate-limited commands, wait POSE_SETTLE steps, then turn:
             'down'          to the expert's own 'down' start pose. Dev: the fingers hit the table top on the way down
                             and the waist stalls (kept for the record, not used).
             'raise'         lift the shoulder pitch to RAISE_PITCH (hand ~0.2 m higher); hand over from there.
             'raise_restore' as 'raise', then after the second view is confirmed lower the arm back to the
                             pre-clearance command and wait for a fresh estimate again before handing over.
  ret      after the second-view decision is confirmed by a fresh estimate (or after 'keep' settles), turn the waist
           back to the yaw measured when the turn was triggered (same settle filter), then wait for a fresh estimate
           again before handing over; the window follows the track by reprojection.
  stay     time control for 'ret': after the second view is confirmed, hold still (turned) for a duration drawn
           from the same prespecified distribution as 'hold', then wait for a fresh estimate again before handing over.
  recover  first-view timeout without a fresh estimate: (1) re-select once from the same view (stationary
           reacquisition, new capture stamps), wait for a fresh estimate; (2) if that also times out, take one look
           (turn, re-select) if the mode turns at all; otherwise / after that, abstain.
Step 28A2 additions (opt-in; the defaults reproduce Step 28A except for the 'ret' start-yaw fix)
  rule     the confidence rule of each view. 'legacy' (Steps 25-28A): the first view accepts the better of two
           candidates whatever its score and checks only a lone candidate against THRESHOLD; second views and
           re-acquisitions require the chosen candidate to pass THRESHOLD. 'rank': every view uses the first-view rule.
           'abs': every view requires the chosen candidate to pass THRESHOLD (a first view that fails triggers the
           mode's response: look, abstain, ...).
  cand_meta  log each candidate's bounding box, pixel count and whether it touches the image border (recomputed
             from the same delivered image with the selector's own component rule; logging only).
  start yaw  'ret' returns to the mean of the waist-yaw samples available when the turn starts (Step 28A averaged a
             10-sample window that could still hold its zero initialisation: fixed, reviewer finding).
Inputs: as Step 27 (selector scores on delivered head RGB, the noun, the policy's noisy waist encoder signals, the
robot's own commands, the tracker's validity / capture stamps / pelvis-frame estimate). No simulator state.
"""
import json
from pathlib import Path

import torch

from look import LOOK_YAW, THRESHOLD, YAW_TOL, TURN_TIMEOUT_S, SELECT_FRAMES
import look_t as LT
import look_q27 as Q
from look_t import INIT, ACT, TURN, SELECT, ABSTAIN, WAIT

POSE, RETURN, REACQ, RESTORE, STAY = 6, 7, 8, 9, 10
NAMES = {**LT.NAMES, POSE: "pose", RETURN: "return", REACQ: "reacquire", RESTORE: "restore", STAY: "stay"}
POSE_SETTLE = 10          # steps after the own command reaches the clearance pose
POSE_TIMEOUT_S = 3.0      # the move itself is deterministic (rate-limited own commands, <= ~1.6 s)
CLEAR_ELBOW = 0.6         # rad: pose only if the own elbow command is below this (Step 27: 0/762 turn disturbances
                          # with the elbow bent >= 0.6, 39% of 774 with it straight)
ELBOW = 5                 # index of right_elbow_joint in the arm command
SH_PITCH = 2              # index of right_shoulder_pitch_joint in the arm command
RAISE_PITCH = -0.6        # rad: shoulder pitch that lifts the forward-pointing hand ~0.2 m (fixed calibration)
HOLD_FILE = Path(__file__).resolve().parents[3] / "output/vla/q28/hold_steps.json"


class LookQ28(Q.LookQ27):
    def __init__(self, mode, nouns, n, device, latency_steps, dt, stale_first="abstain", clear=None, ret=False,
                 recover=False, clear_pose=None, seed=0, stay=False, rule="legacy", cand_meta=False):
        assert mode in ("none", "abstain", "look", "always", "wait", "keep", "hold")
        base = {"keep": "look", "hold": "wait"}.get(mode, mode)
        super().__init__(base, nouns, n, device, latency_steps, dt, stale_first)
        self.mode = mode
        if clear is True:
            clear = "down"
        assert clear in (None, False, "down", "raise", "raise_restore")
        self.clear, self.ret, self.recover = (clear or None), ret, recover
        self.pose_tgt = torch.zeros(n, 9, device=device)   # per-env clearance target (own command space)
        self.pre_arm = torch.zeros(n, 9, device=device)    # own command before the clearance move
        self.restored = torch.zeros(n, dtype=torch.bool, device=device)
        assert not (stay and ret)
        self.stay = stay
        self.stayed = torch.zeros(n, dtype=torch.bool, device=device)
        self.turns = mode in ("look", "always", "keep")
        self.clear_pose = clear_pose  # [9] arm command (waist yaw entry ignored)
        self.idn = None
        z = lambda dt_=torch.long, v=0: torch.full((n,), v, dtype=dt_, device=device)  # noqa: E731
        self.keep_mask = z(torch.bool)
        self.returned = z(torch.bool)
        self.pose_done = z(v=-1)
        self.yaw0 = torch.zeros(n, device=device)
        self.recov = z()                      # recovery stage reached: 0 none, 1 reacquire, 2 turned
        self.dwell = z(v=Q.DWELL_STEPS)
        if mode == "hold" or stay:
            steps = json.loads(HOLD_FILE.read_text())["steps"]
            g = torch.Generator().manual_seed(int(seed) + 7001)
            self.dwell = torch.tensor(steps)[torch.randint(len(steps), (n,), generator=g)].to(device)
        self.reproj = z(torch.bool)          # waist moving with a locked track: reproject the window
        self.p_hat = torch.zeros(n, device=device)
        self.last_arm = None
        assert rule in ("legacy", "rank", "abs")
        self.rule, self.cand_meta = rule, cand_meta
        self.n_samp = 0                      # waist samples taken so far (same for every env)
        self.p_init = torch.zeros(n, device=device)  # mean of the available samples (start yaw for 'ret')

    # ---- confidence rule -------------------------------------------------------------------------------------
    def accept(self, i, lg, first):
        """True if the view's choice is defensible under the rule. lg: identity log (scores, index)."""
        if self.nouns[i] is None:
            return True
        sc, idx = lg["scores"], lg["index"]
        if self.rule == "abs" or (self.rule == "legacy" and not first):
            return self.agreement(i, sc[idx]) >= THRESHOLD
        return len(sc) >= 2 or self.agreement(i, sc[idx]) >= THRESHOLD  # first-view rule ('legacy' first, 'rank')

    # ---- capture / delivery (adds REACQ) ----------------------------------------------------------------------
    def capture_need(self, identity, step):
        need = super().capture_need(identity, step)
        return need | ((self.phase == REACQ) & ~identity.locked & (self.select_tries < SELECT_FRAMES) &
                       (step >= self.settle_step))

    def deliver(self, identity, step):
        self.idn = identity
        keep = []
        for it in self.pending:
            due = it["step"] + self.delay == step
            if due.any():
                eligible = ((self.phase == INIT) & (it["frame"] < LT.INIT_FRAMES)) | \
                           (((self.phase == SELECT) | (self.phase == REACQ)) & (it["step"] >= self.settle_step))
                offered = due & it["ok"] & it["cand"] & eligible & ~identity.locked
                if offered.any():
                    was = identity.locked.clone()
                    identity.initialize(it["high"], offered)
                    if self.cand_meta:
                        self._meta(identity, offered & identity.locked & ~was, it["high"])
                self._after(identity, offered, due, it, step)
            if (it["step"] + self.delay > step).any():
                keep.append(it)
        self.pending = keep

    def _meta(self, identity, envs, high):
        import cv2
        import numpy as np
        for i in torch.where(envs)[0].tolist():
            img = high[i].byte().cpu().numpy()
            hue = identity.tokens[i][0][0]
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            h, s_, v = cv2.split(hsv)  # same component rule as vision.patches (q22)
            m = ((abs((h.astype("int16") * 2 - hue + 180) % 360 - 180) <= 22) & (s_ >= 70) & (v >= 32)).astype("uint8")
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
            H, W = m.shape
            out = []
            for k in np.argsort(-st[1:, 4]) + 1:
                x, y, w, b, n_ = (int(t) for t in st[k])
                if n_ < 40:
                    break
                if w < 5 or b < 5:
                    continue
                out.append(dict(bbox=[x, y, w, b], n=n_, uv=[float(ce[k][0]), float(ce[k][1])],
                                edge=bool(x == 0 or y == 0 or x + w >= W or y + b >= H)))
                if len(out) == 2:
                    break
            identity.logs[i]["cands"] = out
            identity.logs[i]["img_wh"] = [W, H]

    def _after(self, identity, offered, due, it, step):
        newly = identity.locked & offered
        # re-acquisition from the same view (recovery stage 1): same rule as a second view
        for i in torch.where(newly & (self.phase == REACQ))[0].tolist():
            lg = identity.logs[i]
            self.log[i]["reacquired"] = dict(lg, capture_step=int(it["step"]), delivered_step=int(step))
            if self.accept(i, lg, first=False):
                self._wait(i, step, second=False)
            else:
                identity.locked[i] = False
                self._abstain(i, step, "reacquired view contradicts noun")
        tried = offered & ~identity.locked & (self.phase == REACQ)
        self.select_tries[tried] += 1
        for i in torch.where((self.phase == REACQ) & (self.select_tries >= SELECT_FRAMES) & ~identity.locked)[0].tolist():
            self._next_recovery(i, step, identity)
        if self.mode == "keep":  # first-view decision: abstain without a defensible target, else turn keeping it
            for i in torch.where(newly & (self.phase == INIT))[0].tolist():
                lg = identity.logs[i]
                self.log[i]["first"] = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]),
                                            delivered_step=int(step))
                if not self.accept(i, lg, first=True):
                    self.log[i]["trigger"] = "lone candidate contradicts noun"
                    identity.locked[i] = False
                    self._abstain(i, step, "keep: no defensible first-view target")
                else:  # confirm the track with a fresh RGB-D estimate first, then turn keeping it
                    self.log[i]["trigger"] = "keep"
                    self._wait(i, step, second=False)
        if self.mode == "hold":  # like 'always': every first-view lock goes to the (stationary) recheck
            for i in torch.where(newly & (self.phase == INIT))[0].tolist():
                lg = identity.logs[i]
                self.log[i]["first"] = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]),
                                            delivered_step=int(step))
                self._trigger(i, "hold", identity, step)
        offered = offered & (self.phase != REACQ)
        if self.mode == "always":  # as LookQ27._after: every first-view lock turns, whatever the scores
            for i in torch.where(identity.locked & offered & (self.phase == INIT))[0].tolist():
                lg = identity.logs[i]
                self.log[i]["first"] = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]),
                                            delivered_step=int(step))
                self._trigger(i, "always", identity, step)
        self._core_after(identity, offered, due, it, step)

    def _core_after(self, identity, offered, due, it, step):
        """look_t.LookT._after with the confidence rule as a parameter ('legacy' = identical decisions)."""
        newly = identity.locked & offered
        for i in torch.where(newly)[0].tolist():
            lg = identity.logs[i]
            rec = dict(lg, capture_step=int(it["step"]), capture_frame=int(it["frame"]), delivered_step=int(step))
            if self.phase[i] == INIT:
                self.log[i]["first"] = rec
                if self.mode != "none" and not self.accept(i, lg, first=True):
                    why = "lone candidate contradicts noun" if len(lg["scores"]) == 1 else "best candidate below threshold"
                    self._trigger(i, why, identity, step)
                else:
                    self._wait(i, step, second=False)
            elif self.phase[i] == SELECT:
                self.log[i]["second"] = rec
                if self.accept(i, lg, first=False):
                    self._wait(i, step, second=True)
                else:
                    identity.locked[i] = False
                    self._abstain(i, step, "second view contradicts noun")
        tried = offered & ~identity.locked & (self.phase == SELECT)
        self.select_tries[tried] += 1
        for i in torch.where((self.phase == SELECT) & (self.select_tries >= SELECT_FRAMES) & ~identity.locked)[0].tolist():
            self.log[i]["second"] = "no candidate"
            self._abstain(i, step, "no candidate in second view")
        if it["frame"] >= LT.INIT_FRAMES - 1:  # end of the initial window with nothing selected
            for i in torch.where(due & (self.phase == INIT) & ~identity.locked)[0].tolist():
                if self.mode == "none":
                    self.phase[i] = ACT
                    self._ev(i, step, "release", reason="no candidate in window")
                else:
                    self._trigger(i, "no candidate", identity, step)

    # ---- transitions ------------------------------------------------------------------------------------------
    def _trigger(self, i, why, identity, step):
        if self.mode == "keep":  # no candidate in the window: nothing to keep
            self.log[i]["trigger"] = why
            identity.locked[i] = False
            self._abstain(i, step, "keep: no defensible first-view target")
            return
        self.log[i]["trigger"] = why
        identity.locked[i] = False
        self._ev(i, step, "trigger", reason=why)
        if self.mode == "abstain":
            self._abstain(i, step, why)
        else:
            self._start_turn(i, step, keep=False)

    def _start_turn(self, i, step, keep):
        self.keep_mask[i] = keep
        self.yaw0[i] = self.p_init[i]
        if keep:
            self._ev(i, step, "turn_keep")
        straight = self.last_arm is None or float(self.last_arm[i, ELBOW]) < CLEAR_ELBOW
        if self.clear and self.mode != "hold" and self.mode != "wait" and straight:
            if self.last_arm is not None:
                self.pre_arm[i] = self.last_arm[i]
            if self.clear == "down":
                self.pose_tgt[i] = self.clear_pose
            else:  # raise: keep the current command, lift the shoulder pitch
                self.pose_tgt[i] = self.pre_arm[i]
                self.pose_tgt[i, SH_PITCH] = RAISE_PITCH
            self.phase[i] = POSE
            self.pose_done[i] = -1
            self.turn_start[i] = step
        else:
            self.phase[i] = TURN
            self.turn_start[i] = step

    def _next_recovery(self, i, step, identity):
        if self.recov[i] == 1 and self.turns and self.mode != "keep" and self.phase[i] != ABSTAIN:
            self.recov[i] = 2
            self._ev(i, step, "recover_turn")
            identity.locked[i] = False
            self._start_turn(i, step, keep=False)
        else:
            self._abstain(i, step, "recovery failed" if self.recov[i] else "timeout_no_estimate")

    # ---- every step -------------------------------------------------------------------------------------------
    def update(self, step, dt, yaw_meas, yaw_vel_meas, est_valid, est_capture_s, arm_cmd_prev=None):
        # filtered waist signals (same filter as Step 27)
        self.buf_p = torch.roll(self.buf_p, -1, 1)
        self.buf_v = torch.roll(self.buf_v, -1, 1)
        self.buf_p[:, -1] = yaw_meas
        self.buf_v[:, -1] = yaw_vel_meas
        p_hat = self.buf_p.mean(1)
        v_hat = self.a_s * (self.buf_p * self.slope_w).sum(1) + (1 - self.a_s) * self.buf_v.mean(1)
        self.p_hat = p_hat
        self.n_samp = min(self.n_samp + 1, self.buf_p.shape[1])
        self.p_init = self.buf_p[:, -self.n_samp:].mean(1)
        if arm_cmd_prev is not None:
            self.last_arm = arm_cmd_prev
        # clearance pose reached (own commands) -> start the turn after POSE_SETTLE steps
        if (self.phase == POSE).any():
            assert arm_cmd_prev is not None
            at = (arm_cmd_prev[:, 1:] - self.pose_tgt[:, 1:]).abs().max(1).values < 1e-4
            first = (self.phase == POSE) & at & (self.pose_done < 0)
            self.pose_done = torch.where(first, torch.full_like(self.pose_done, step), self.pose_done)
            go = (self.phase == POSE) & (self.pose_done >= 0) & (step - self.pose_done >= POSE_SETTLE)
            for i in torch.where(go)[0].tolist():
                self._ev(i, step, "pose_reached", pose_steps=int(step - self.turn_start[i]))
                self.log[i]["pose_steps"] = int(step - self.turn_start[i])
                self.phase[i] = TURN
                self.turn_start[i] = step
                self.ok_run[i] = 0
            late = (self.phase == POSE) & ((step - self.turn_start) * dt > POSE_TIMEOUT_S)
            for i in torch.where(late)[0].tolist():
                self._abstain(i, step, "pose_timeout")
        if (self.phase == RESTORE).any():  # own command back at the pre-clearance arm command -> fresh wait
            at = (arm_cmd_prev[:, 1:] - self.pre_arm[:, 1:]).abs().max(1).values < 1e-4
            first = (self.phase == RESTORE) & at & (self.pose_done < 0)
            self.pose_done = torch.where(first, torch.full_like(self.pose_done, step), self.pose_done)
            go = (self.phase == RESTORE) & (self.pose_done >= 0) & (step - self.pose_done >= POSE_SETTLE)
            for i in torch.where(go)[0].tolist():
                self.restored[i] = True
                self.log[i]["restore_steps"] = int(step - self.turn_start[i])
                self._ev(i, step, "restored")
                self._wait(i, step, True)
        for i in torch.where((self.phase == STAY) & ((step - self.turn_start) >= self.dwell))[0].tolist():
            self.stayed[i] = True
            self.log[i]["stay_steps"] = int(step - self.turn_start[i])
            self._ev(i, step, "stayed")
            self._wait(i, step, True)
        turning = self.phase == TURN
        returning = self.phase == RETURN
        full = (step - self.turn_start) >= Q.SETTLE_WINDOW
        if self.mode in ("wait", "hold"):
            reached = turning & ((step - self.turn_start) >= self.dwell)
            ok = torch.zeros_like(turning)
        else:
            tgt = torch.where(returning, self.yaw0, torch.full_like(p_hat, LOOK_YAW))
            ok = (turning | returning) & full & ((p_hat - tgt).abs() < YAW_TOL) & (v_hat.abs() < Q.SETTLE_VEL)
            self.ok_run = torch.where(ok, self.ok_run + 1, torch.zeros_like(self.ok_run))
            reached = (turning | returning) & (self.ok_run >= Q.SETTLE_SUSTAIN)
        timeout = (turning | returning) & ~reached & ((step - self.turn_start) * dt > TURN_TIMEOUT_S)
        for i in torch.where(reached & returning)[0].tolist():
            self.returned[i] = True
            self.log[i]["return_steps"] = int(step - self.turn_start[i])
            self._ev(i, step, "returned", p_hat=float(p_hat[i]))
            self._wait(i, step, True)
        for i in torch.where(reached & turning)[0].tolist():
            self.settle_step[i] = step
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "dwell_done" if self.mode in ("wait", "hold") else "reached"
            self._ev(i, step, "settled", p_hat=float(p_hat[i]), v_hat=float(v_hat[i]))
            if self.keep_mask[i]:  # no re-ranking: wait for a fresh estimate of the kept track (or return first)
                if self.ret and not self.returned[i]:
                    self.phase[i] = RETURN
                    self.turn_start[i] = step
                    self.ok_run[i] = 0
                    self.second[i] = True
                    self._ev(i, step, "return_start", yaw0=float(self.yaw0[i]))
                else:
                    self._wait(i, step, second=True)
            else:
                self.phase[i] = SELECT
                self.select_tries[i] = 0
        for i in torch.where(timeout)[0].tolist():
            self.log[i]["turn_steps"] = int(step - self.turn_start[i])
            self.log[i]["turn_end"] = "return_timeout" if returning[i] else "turn_timeout"
            self._abstain(i, step, "return_timeout" if returning[i] else "turn_timeout")
        waiting = self.phase == WAIT
        fresh = waiting & est_valid & (est_capture_s >= self.lock_step.double() * dt - 1e-9)
        late = waiting & ~fresh & ((step - self.lock_step) * dt > LT.WAIT_TIMEOUT_S)
        for i in torch.where(fresh)[0].tolist():
            if self.mode == "keep" and not self.keep_mask[i]:  # first-view track confirmed: turn keeping it
                self._ev(i, step, "track_confirmed")
                self._start_turn(i, step, keep=True)
            elif self.clear == "raise_restore" and self.phase[i] == WAIT and self.second[i] and not self.restored[i] \
                    and self.log[i].get("pose_steps") is not None:  # track confirmed: lower the arm back first
                self.phase[i] = RESTORE
                self.turn_start[i] = step
                self.pose_done[i] = -1
                self._ev(i, step, "restore_start")
            elif self.stay and self.second[i] and not self.stayed[i] and self.turns:  # time control for 'ret'
                self.phase[i] = STAY
                self.turn_start[i] = step
                self._ev(i, step, "stay_start", steps=int(self.dwell[i]))
            elif self.ret and self.second[i] and not self.returned[i] and self.turns:  # track confirmed: return
                self.phase[i] = RETURN
                self.turn_start[i] = step
                self.ok_run[i] = 0
                self._ev(i, step, "return_start", yaw0=float(self.yaw0[i]))
            else:
                self.phase[i] = ACT
                self._ev(i, step, "release", reason="fresh estimate")
        for i in torch.where(late)[0].tolist():
            if self.second[i]:
                self._abstain(i, step, "lost track after turn" if self.keep_mask[i] else "no fresh estimate after second view")
            elif self.mode == "keep":
                self._abstain(i, step, "keep: no fresh first-view estimate")
            elif self.stale_first == "release":
                self.phase[i] = ACT
                self._ev(i, step, "release", reason="released_stale")
            elif self.recover and self.recov[i] == 0 and self.idn is not None:
                self.recov[i] = 1
                self._ev(i, step, "recover_reacquire")
                self.idn.locked[i] = False
                self.phase[i] = REACQ
                self.settle_step[i] = step
                self.select_tries[i] = 0
            elif self.recover and self.recov[i] == 1 and self.idn is not None:
                self._next_recovery(i, step, self.idn)
            else:
                self._abstain(i, step, "recovery failed" if self.recov[i] else "timeout_no_estimate")
        self.reproj = ((self.phase == TURN) | (self.phase == RETURN)) & (self.idn.locked if self.idn is not None
                                                                         else torch.zeros_like(turning))
        self.trace["v_hat"].append(v_hat.cpu())
        self.trace["p_hat"].append(p_hat.cpu())

    def override(self, prev_arm, arm_cmd, gc, arm_step):
        off = self.phase != ACT
        if not off.any():
            return arm_cmd, gc, off
        held = prev_arm.clone()
        for ph_, tg_ in ((POSE, self.pose_tgt), (RESTORE, self.pre_arm)):
            m_ = self.phase == ph_
            if m_.any():
                tgt = tg_.clone()
                tgt[:, 0] = prev_arm[:, 0]  # the waist yaw is not part of the arm move
                moved = prev_arm + (tgt - prev_arm).clamp(-arm_step, arm_step)
                held = torch.where(m_[:, None], moved, held)
        if self.mode not in ("wait", "hold"):
            look = (self.phase == TURN) | (self.phase == SELECT)
            yaw = prev_arm[:, 0] + (LOOK_YAW - prev_arm[:, 0]).clamp(-arm_step[0], arm_step[0])
            held[:, 0] = torch.where(look, yaw, held[:, 0])
            back = self.phase == RETURN
            yb = prev_arm[:, 0] + (self.yaw0 - prev_arm[:, 0]).clamp(-arm_step[0], arm_step[0])
            held[:, 0] = torch.where(back, yb, held[:, 0])
        arm_cmd = torch.where(off[:, None], held, arm_cmd)
        gc = torch.where(off[:, None], torch.full_like(gc, -1.0), gc)
        return arm_cmd, gc, off

    def finish(self):
        for i, lg in enumerate(self.log):
            lg["final"] = NAMES[int(self.phase[i])]
        return self.log
