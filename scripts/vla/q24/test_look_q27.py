"""Scenario tests for look_q27.LookQ27 (Step 27). CPU only, scripted fake selector, simulated noisy waist encoder with
the policy's noise model (uniform +-0.01 rad position, +-0.3 rad/s velocity, fixed bias).

Run: python -B scripts/vla/q24/test_look_q27.py   (prints PASS per scenario, raises on failure)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import look_q27 as Q  # noqa: E402
import look_t as L  # noqa: E402
from test_look_t import FakeIdentity, fresh_after, DT  # noqa: E402


def run(mode, script, steps, lat=2, yaw_fn=None, tracker_fn=None, nouns=(1,), stale_first="abstain"):
  n = len(nouns)
  idn = FakeIdentity(n, script)
  lk = Q.LookQ27(mode, list(nouns), n, "cpu", torch.full((n,), lat), DT, stale_first)
  hist = []
  for s in range(steps):
    lk.deliver(idn, s)
    if s % 2 == 0:
      cand = lk.capture_need(idn, s)
      if cand.any():
        lk.store(s, idn.frame, torch.full((n, 1, 1, 3), s, dtype=torch.long), torch.ones(n, dtype=torch.bool), cand)
      idn.frame += 1
    y, v = yaw_fn(s, lk) if yaw_fn else (torch.zeros(n), torch.zeros(n))
    valid, cap_s = tracker_fn(s, lk) if tracker_fn else (torch.zeros(n, dtype=torch.bool),
                                                          torch.full((n,), -1e9, dtype=torch.float64))
    lk.update(s, DT, y, v, valid, cap_s)
    hist.append(L.NAMES[int(lk.phase[0])])
  return lk, idn, hist


class NoisyWaist:
  """True yaw moves toward LOOK_YAW at `rate` rad/step while the controller turns (or drifts at `drift` rad/s);
  measurements carry the policy's noise model."""

  def __init__(self, seed, rate=0.0075, drift=None, bias=0.01):
    self.g = torch.Generator().manual_seed(seed)
    self.y, self.rate, self.drift, self.bias = 0.0, rate, drift, bias
    self.true_v = []

  def __call__(self, s, lk):
    y0 = self.y
    if self.drift is not None:
      if lk.phase[0] == L.TURN:
        self.y += self.drift * DT
    elif lk.phase[0] in (L.TURN, L.SELECT) and lk.mode != "wait":
      self.y = max(Q.LOOK_YAW, self.y - self.rate)
    v = (self.y - y0) / DT
    self.true_v.append(v)
    u = lambda a: (torch.rand(1, generator=self.g) * 2 - 1) * a  # noqa: E731
    return torch.tensor([self.y + self.bias]) + u(0.01), torch.tensor([v]) + u(0.3)


def t_noisy_settle():
  # a clean ramp then rest: the filtered detector settles after the ramp ends, every time, well before the timeout
  delays = []
  for seed in range(200):
    w = NoisyWaist(seed, bias=0.0)
    script = {(0, 0): [0.1]}
    lk, idn, h = run("look", script, 200, yaw_fn=w)
    ev = [e for e in lk.log[0]["events"] if e["what"] == "settled"]
    assert lk.log[0]["turn_end"] == "reached" and ev, (seed, lk.log[0])
    st = ev[0]["step"]
    ramp_end = next(k for k, v in enumerate(w.true_v) if k > lk.turn_start[0] + 2 and v == 0.0)
    assert st >= ramp_end, (seed, st, ramp_end)
    delays.append(st - ramp_end)
  delays.sort()
  assert delays[-1] < 40, delays[-10:]
  print(f"   settle delay after the ramp ends: median {delays[100]} steps, max {delays[-1]}")


def t_raw_threshold_would_fail():
  # sanity: the Step 26b instantaneous rule on the noisy velocity passes rarely at rest (why the filter is needed)
  g = torch.Generator().manual_seed(0)
  v = (torch.rand(10000, generator=g) * 2 - 1) * 0.3
  assert (v.abs() < Q.SETTLE_VEL).float().mean() < 0.2


def t_no_settle_while_moving():
  # a slow drift through the tolerance band (0.15 rad/s) never counts as settled
  for seed in range(50):
    w = NoisyWaist(seed, drift=-0.15, bias=0.0)
    w.y = Q.LOOK_YAW + 0.1  # start just outside the band
    lk, idn, h = run("look", {(0, 0): [0.1]}, 200, yaw_fn=w)
    assert lk.log[0]["turn_end"] == "turn_timeout", (seed, lk.log[0]["turn_end"])


def t_bias_within_tolerance():
  # a 0.015 rad encoder bias (the noise model's maximum) still settles
  w = NoisyWaist(1, bias=0.015)
  lk, idn, h = run("look", {(0, 0): [0.1]}, 200, yaw_fn=w)
  assert lk.log[0]["turn_end"] == "reached"


def t_first_view_timeout():
  lk, idn, h = run("none", {(0, 0): [0.9]}, 200)
  assert h[-1] == "abstain"
  assert [e for e in lk.log[0]["events"] if e["what"] == "abstain"][0]["reason"] == "timeout_no_estimate"
  lk, idn, h = run("none", {(0, 0): [0.9]}, 200, stale_first="release")
  assert h[-1] == "act"
  assert [e for e in lk.log[0]["events"] if e["what"] == "release"][0]["reason"] == "released_stale"
  # with a fresh estimate nothing changes
  lk, idn, h = run("none", {(0, 0): [0.9]}, 200, tracker_fn=fresh_after(2))
  assert [e for e in lk.log[0]["events"] if e["what"] == "release"][0]["reason"] == "fresh estimate"


def t_always_turns_on_agreement():
  w = NoisyWaist(3, bias=0.0)
  script = {(0, 0): [0.95, 0.1]}
  script.update({(0, s): [0.9] for s in range(2, 400, 2)})
  lk, idn, h = run("always", script, 300, yaw_fn=w, tracker_fn=fresh_after(2))
  assert lk.log[0]["trigger"] == "always" and lk.log[0]["first"]["capture_step"] == 0
  settle = [e for e in lk.log[0]["events"] if e["what"] == "settled"][0]["step"]
  assert lk.log[0]["second"]["capture_step"] >= settle and h[-1] == "act"
  lk, idn, h = run("always", {}, 300, yaw_fn=NoisyWaist(4, bias=0.0))
  assert lk.log[0]["trigger"] == "no candidate"


def t_look_does_not_turn_on_agreement():
  lk, idn, h = run("look", {(0, 0): [0.95, 0.1]}, 100, tracker_fn=fresh_after(2))
  assert lk.log[0]["trigger"] is None and h[-1] == "act"


def t_wait_dwells_without_turning():
  script = {(0, 0): [0.1]}
  script.update({(0, s): [0.9] for s in range(2, 400, 2)})
  lk, idn, h = run("wait", script, 300, tracker_fn=fresh_after(2))
  assert lk.log[0]["trigger"] == "lone candidate contradicts noun"
  assert lk.log[0]["turn_end"] == "dwell_done" and lk.log[0]["turn_steps"] == Q.DWELL_STEPS
  settle = [e for e in lk.log[0]["events"] if e["what"] == "settled"][0]["step"]
  assert lk.log[0]["second"]["capture_step"] >= settle and h[-1] == "act"
  # the waist command is held, never ramped
  lk.phase[:] = L.TURN
  prev = torch.full((1, 9), 0.2)
  arm, gc, off = lk.override(prev, torch.ones(1, 9), torch.ones(1, 1), torch.full((9,), 0.01))
  assert off.all() and torch.equal(arm, prev)


def t_abstain_mode_unchanged():
  lk, idn, h = run("abstain", {(0, 0): [0.1]}, 100)
  assert h[-1] == "abstain" and lk.log[0]["trigger"] == "lone candidate contradicts noun"


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("t_"):
      fn()
      print("PASS", name)
