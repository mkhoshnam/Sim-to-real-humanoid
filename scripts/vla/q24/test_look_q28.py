"""Scenario tests for look_q28.LookQ28 (Step 28A). CPU only, scripted fake selector, simulated noisy waist encoder.

Run: python -B scripts/vla/q24/test_look_q28.py   (prints PASS per scenario, raises on failure)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import look_q28 as Q8  # noqa: E402
import look_t as L  # noqa: E402
from test_look_t import FakeIdentity, fresh_after, DT  # noqa: E402

ARM_STEP = torch.tensor([0.5, 0.3, 1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5]) * DT * 0.75  # deploy_spec rate limits
CLEAR = torch.tensor([0.0, 0.0, 0.2, -0.25, 0.0, 1.2, 0.0, 0.0, 0.0])


class Robot:
    """Arm commands follow the controller's override; the waist encoder follows the yaw command (noisy reading)."""

    def __init__(self, seed=0, noise=True):
        self.g = torch.Generator().manual_seed(seed)
        self.cmd = torch.zeros(1, 9)
        self.cmd[0, 5] = 0.05  # straight-elbow start pose
        self.noise = noise
        self.yaw_hist = []

    def meas(self):
        y = self.cmd[0, 0].item()
        u = (lambda a: (torch.rand(1, generator=self.g) * 2 - 1) * a) if self.noise else (lambda a: torch.zeros(1))
        v = (self.yaw_hist[-1] - y) / -DT if self.yaw_hist else 0.0
        self.yaw_hist.append(y)
        return torch.tensor([y]) + u(0.01), torch.tensor([v]) + u(0.3)


def run(mode, script, steps, lat=2, tracker_fn=None, nouns=(1,), seed=0, **kw):
    n = len(nouns)
    idn = FakeIdentity(n, script)
    lk = Q8.LookQ28(mode, list(nouns), n, "cpu", torch.full((n,), lat), DT, clear_pose=CLEAR, seed=seed, **kw)
    rb = Robot(seed)
    hist, cmds = [], []
    for s in range(steps):
        lk.deliver(idn, s)
        if s % 2 == 0:
            cand = lk.capture_need(idn, s)
            if cand.any():
                lk.store(s, idn.frame, torch.full((n, 1, 1, 3), s, dtype=torch.long), torch.ones(n, dtype=torch.bool), cand)
            idn.frame += 1
        y, v = rb.meas()
        valid, cap_s = tracker_fn(s, lk) if tracker_fn else (torch.zeros(n, dtype=torch.bool),
                                                              torch.full((n,), -1e9, dtype=torch.float64))
        prev = rb.cmd.clone()
        lk.update(s, DT, y, v, valid, cap_s, arm_cmd_prev=prev)
        expert = torch.ones(1, 9)  # what the expert would command (detects handover)
        arm, gc, off = lk.override(prev, expert, torch.ones(1, 1), ARM_STEP)
        rb.cmd = arm.clone() if off.any() else prev
        hist.append(Q8.NAMES[int(lk.phase[0])])
        cmds.append(rb.cmd.clone())
    return lk, idn, hist, torch.cat(cmds)


def ev(lk, what):
    return [e for e in lk.log[0]["events"] if e["what"] == what]


def t_clear_pose_before_turn():
    script = {(0, 0): [0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("look", script, 400, tracker_fn=fresh_after(2), clear="down")
    assert "pose" in h and h.index("pose") < h.index("turn")
    t_turn = h.index("turn")
    # the yaw command does not move before the clearance pose is reached; the pose is held while turning
    assert c[:t_turn, 0].abs().max() == 0, c[:t_turn, 0]
    assert torch.allclose(c[t_turn, 1:], CLEAR[1:], atol=1e-4)
    assert lk.log[0]["turn_end"] == "reached" and h[-1] == "act"
    assert lk.log[0]["pose_steps"] >= Q8.POSE_SETTLE
    print(f"   clearance pose took {lk.log[0]['pose_steps']} steps, turn {lk.log[0]['turn_steps']} steps")
    # already bent: no pose phase
    rb_bent = Robot(0)
    lk2 = Q8.LookQ28("look", [1], 1, "cpu", torch.full((1,), 2), DT, clear="down", clear_pose=CLEAR)
    lk2.last_arm = CLEAR[None].clone()
    lk2._start_turn(0, 10, keep=False)
    assert int(lk2.phase[0]) == L.TURN


def t_keep_turns_after_confirmation_without_reselection():
    script = {(0, 0): [0.95, 0.1]}
    lk, idn, h, c = run("keep", script, 400, tracker_fn=fresh_after(2))
    assert lk.log[0]["trigger"] == "keep" and ev(lk, "track_confirmed") and lk.log[0]["turn_end"] == "reached"
    assert len(idn.calls) == 1, idn.calls  # never re-ranked
    assert lk.log[0]["second"] is None and h[-1] == "act"
    assert ev(lk, "release")[0]["step"] > ev(lk, "settled")[0]["step"]


def t_keep_abstains_without_defensible_target():
    lk, idn, h, c = run("keep", {(0, 0): [0.1]}, 200, tracker_fn=fresh_after(2))
    assert h[-1] == "abstain" and "turn" not in h
    lk, idn, h, c = run("keep", {}, 200, tracker_fn=fresh_after(2))
    assert h[-1] == "abstain" and "turn" not in h


def t_keep_lost_track():
    script = {(0, 0): [0.95, 0.1]}

    def tr(s, lk):  # fresh before the turn, nothing after it settles
        ok = (lk.lock_step >= 0) & (lk.keep_mask == False)  # noqa: E712
        return ok, torch.where(ok, torch.tensor(float(s - 2), dtype=torch.float64) * DT, torch.tensor(-1e9, dtype=torch.float64))
    lk, idn, h, c = run("keep", script, 400, tracker_fn=tr)
    assert h[-1] == "abstain" and ev(lk, "abstain")[0]["reason"] == "lost track after turn"


def t_hold_dwell_from_distribution():
    script = {(0, 0): [0.95, 0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("hold", script, 300, tracker_fn=fresh_after(2), seed=3)
    assert lk.log[0]["trigger"] == "hold" and lk.log[0]["turn_end"] == "dwell_done"
    assert lk.log[0]["turn_steps"] == int(lk.dwell[0]) and 48 <= int(lk.dwell[0]) <= 74
    assert c[:, 0].abs().max() == 0  # never turns
    assert h[-1] == "act" and lk.log[0]["second"]["capture_step"] >= ev(lk, "settled")[0]["step"]
    d = [int(Q8.LookQ28("hold", [1] * 64, 64, "cpu", torch.full((64,), 2), DT, seed=s_).dwell.float().median())
         for s_ in range(3)]
    assert all(50 <= x <= 66 for x in d), d


def t_return_before_handover():
    script = {(0, 0): [0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("look", script, 500, tracker_fn=fresh_after(2), ret=True)
    assert ev(lk, "return_start") and ev(lk, "returned") and h[-1] == "act"
    r = ev(lk, "release")[0]["step"]
    assert r > ev(lk, "returned")[0]["step"]
    assert abs(c[r, 0].item() - 0.0) < 0.03, c[r, 0]  # handed over at the initial yaw


def t_recover_reacquire_then_turn():
    script = {(0, 0): [0.95, 0.1]}
    script.update({(0, s): [0.9] for s in range(2, 900, 2)})

    def tr(s, lk):  # no estimate until the robot has turned
        ok = (lk.lock_step >= 0) & (lk.recov >= 2) & lk.second
        return ok, torch.where(ok, torch.tensor(float(s - 2), dtype=torch.float64) * DT, torch.tensor(-1e9, dtype=torch.float64))
    lk, idn, h, c = run("look", script, 600, tracker_fn=tr, recover=True)
    assert ev(lk, "recover_reacquire") and lk.log[0].get("reacquired") and ev(lk, "recover_turn"), lk.log[0]["events"]
    assert h[-1] == "act", lk.log[0]["events"]
    lk, idn, h, c = run("look", {(0, 0): [0.95, 0.1]}, 600, recover=False)
    assert h[-1] == "abstain" and ev(lk, "abstain")[0]["reason"] == "timeout_no_estimate"
    lk, idn, h, c = run("none", script, 600, tracker_fn=tr, recover=True)  # none never turns
    assert h[-1] == "abstain" and ev(lk, "abstain")[0]["reason"] == "recovery failed"


def t_q27_modes_unchanged():
    script = {(0, 0): [0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("look", script, 400, tracker_fn=fresh_after(2))
    assert "pose" not in h and lk.log[0]["turn_end"] == "reached" and h[-1] == "act"
    lk, idn, h, c = run("always", {(0, 0): [0.95, 0.1], **{(0, s): [0.9] for s in range(2, 600, 2)}}, 400,
                        tracker_fn=fresh_after(2))
    assert lk.log[0]["trigger"] == "always" and h[-1] == "act"


def t_equivalent_to_q27_without_options():
    """LookQ28 with no options must make the same decisions as LookQ27 on identical noisy inputs."""
    import look_q27 as Q7
    import random
    rng = random.Random(0)
    for trial in range(60):
        mode = rng.choice(["none", "abstain", "look", "always", "wait"])
        sc = {}
        for s in range(0, 400, 2):
            r = rng.random()
            if r < 0.3:
                sc[(0, s)] = [rng.random()] if rng.random() < 0.5 else [rng.random(), rng.random()]
        lag = rng.choice([0, 1, 3])
        tr = None if rng.random() < 0.3 else fresh_after(lag)
        hs = []
        for cls in (Q7.LookQ27, Q8.LookQ28):
            idn = FakeIdentity(1, sc)
            lk = cls(mode, [rng.choice([0, 1])] if False else [1], 1, "cpu", torch.full((1,), 2), DT)
            rb = Robot(trial)
            h = []
            for s in range(300):
                lk.deliver(idn, s)
                if s % 2 == 0:
                    cand = lk.capture_need(idn, s)
                    if cand.any():
                        lk.store(s, idn.frame, torch.full((1, 1, 1, 3), s, dtype=torch.long), torch.ones(1, dtype=torch.bool), cand)
                    idn.frame += 1
                y, v = rb.meas()
                valid, cap_s = tr(s, lk) if tr else (torch.zeros(1, dtype=torch.bool), torch.full((1,), -1e9, dtype=torch.float64))
                prev = rb.cmd.clone()
                if cls is Q8.LookQ28:
                    lk.update(s, DT, y, v, valid, cap_s, arm_cmd_prev=prev)
                else:
                    lk.update(s, DT, y, v, valid, cap_s)
                arm, gc, off = lk.override(prev, torch.ones(1, 9), torch.ones(1, 1), ARM_STEP)
                rb.cmd = arm.clone() if off.any() else prev
                h.append((int(lk.phase[0]), tuple(rb.cmd[0].tolist())))
            hs.append((h, [(e["what"], e["step"], e.get("reason")) for e in lk.log[0]["events"]]))
        assert hs[0] == hs[1], (trial, mode)


def t_raise_and_restore():
    script = {(0, 0): [0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("look", script, 500, tracker_fn=fresh_after(2), clear="raise")
    t_turn = h.index("turn")
    assert abs(c[t_turn, Q8.SH_PITCH].item() - Q8.RAISE_PITCH) < 1e-4 and c[:t_turn, 0].abs().max() == 0
    assert abs(c[t_turn, Q8.ELBOW].item() - 0.05) < 1e-6  # only the shoulder pitch moved
    assert h[-1] == "act" and "restore" not in h
    lk, idn, h, c = run("look", script, 600, tracker_fn=fresh_after(2), clear="raise_restore")
    assert "restore" in h and h[-1] == "act", h[-1]
    r = ev(lk, "release")[0]["step"]
    assert r > ev(lk, "restored")[0]["step"] and abs(c[r, Q8.SH_PITCH].item() - 0.0) < 1e-4  # back to the start command
    assert abs(c[r, 0].item() - Q8.LOOK_YAW) < 1e-4  # the waist stays turned


def t_stay_matches_return_timing():
    script = {(0, 0): [0.1]}
    script.update({(0, s): [0.9] for s in range(2, 600, 2)})
    lk, idn, h, c = run("look", script, 500, tracker_fn=fresh_after(2), stay=True, seed=5)
    assert "stay" in h and h[-1] == "act" and lk.log[0]["stay_steps"] == int(lk.dwell[0])
    r = ev(lk, "release")[0]["step"]
    assert r > ev(lk, "stayed")[0]["step"] and abs(c[r, 0].item() - Q8.LOOK_YAW) < 1e-4  # stays turned


# ---- Step 28A2 (review of Step 28A) ---------------------------------------------------------------------------------
def t_rule_rank_hold_accepts_weak_pair():
    """Two weak candidates (best 0.4 < 0.5): legacy hold rejects on the recheck, rank accepts (same rule as view 1)."""
    script = {(0, s): [0.4, 0.2] for s in range(0, 600, 2)}
    lk, _, h, _ = run("hold", script, 300, tracker_fn=fresh_after(2), seed=3)
    assert ev(lk, "abstain")[0]["reason"] == "second view contradicts noun", lk.log[0]["events"]
    lk, _, h, _ = run("hold", script, 300, tracker_fn=fresh_after(2), seed=3, rule="rank")
    assert h[-1] == "act" and lk.log[0]["second"]["scores"] == [0.4, 0.2]


def t_rule_rank_lone_still_checked():
    script = {(0, s): [0.3] for s in range(0, 600, 2)}  # lone candidate contradicting the noun: rejected in both views
    lk, _, h, _ = run("hold", script, 300, tracker_fn=fresh_after(2), seed=3, rule="rank")
    assert h[-1] == "abstain"


def t_rule_abs_first_view_triggers_look():
    """abs: a weak best of two triggers the look (legacy would act on it)."""
    script = {(0, 0): [0.4, 0.2]}
    script.update({(0, s): [0.9, 0.1] for s in range(2, 600, 2)})
    lk, _, h, _ = run("look", script, 400, tracker_fn=fresh_after(2))
    assert lk.log[0]["trigger"] is None and "turn" not in h
    lk, _, h, _ = run("look", script, 400, tracker_fn=fresh_after(2), rule="abs")
    assert lk.log[0]["trigger"] == "best candidate below threshold" and "turn" in h and h[-1] == "act"


def t_rule_legacy_matches_q27_reasons():
    script = {(0, 0): [0.4, 0.2]}  # legacy first view: a weak pair is accepted, no trigger
    script.update({(0, s): [0.4, 0.2] for s in range(2, 600, 2)})
    lk, _, h, _ = run("look", script, 300, tracker_fn=fresh_after(2))
    assert lk.log[0]["trigger"] is None and h[-1] == "act"


def t_start_yaw_uses_available_samples():
    lk = Q8.LookQ28("look", [1], 1, "cpu", torch.full((1,), 2), DT, clear_pose=CLEAR, ret=True)
    for s in range(3):
        lk.update(s, DT, torch.tensor([0.04]), torch.zeros(1), torch.zeros(1, dtype=torch.bool),
                  torch.full((1,), -1e9, dtype=torch.float64))
    assert abs(float(lk.p_init[0]) - 0.04) < 1e-6 and abs(float(lk.p_hat[0]) - 0.012) < 1e-6  # p_hat: zeros in window
    lk._start_turn(0, 3, keep=False)
    assert abs(float(lk.yaw0[0]) - 0.04) < 1e-6


def t_none_holds_until_first_decision():
    """--look none under q28: the arm is held (own previous command, hand open) until the first decision is delivered."""
    script = {(0, s): [0.9, 0.1] for s in range(0, 600, 2)}
    lk, _, h, c = run("none", script, 200, lat=6, tracker_fn=fresh_after(2))
    first_act = h.index("act")
    assert first_act > 6 and (c[:first_act] - c[0]).abs().max() == 0 and h[-1] == "act"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("t_"):
            fn()
            print("PASS", name)
