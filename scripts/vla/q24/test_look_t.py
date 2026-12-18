"""Scenario tests for look_t.LookT (Step 26b timing audit, reviewer item 5). CPU only, scripted fake selector.

Run: python -B scripts/vla/q24/test_look_t.py   (prints PASS per scenario, raises on failure)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import look_t as L  # noqa: E402

DT = 0.02


class FakeIdentity:
  """Selector stand-in. script[(env, capture_step)] = list of scores (shape-agreement probs) or [] for no candidate."""

  def __init__(self, n, script):
    self.locked = torch.zeros(n, dtype=torch.bool)
    self.frame = 0
    self.logs = [None] * n
    self.script = script
    self.calls = []

  def initialize(self, rgb, ok):
    for i in torch.where(ok & ~self.locked)[0].tolist():
      cap = int(rgb[i, 0, 0, 0])
      self.calls.append((i, cap))
      sc = self.script.get((i, cap), [])
      if not sc:
        continue
      which = max(range(len(sc)), key=lambda k: sc[k])
      self.logs[i] = dict(frame=self.frame, scores=sc, index=which, uv=[0, 0])
      self.locked[i] = True


def run(mode, script, steps, lat=2, frame_ok=lambda s, i: True, yaw_fn=None, tracker_fn=None, nouns=(1,)):
  n = len(nouns)
  idn = FakeIdentity(n, script)
  lk = L.LookT(mode, list(nouns), n, "cpu", torch.full((n,), lat))
  yaw = torch.zeros(n)
  hist = []
  for s in range(steps):
    lk.deliver(idn, s)
    if s % 2 == 0:  # capture
      cand = lk.capture_need(idn, s)
      if cand.any():
        ok = torch.tensor([frame_ok(s, i) for i in range(n)])
        lk.store(s, idn.frame, torch.full((n, 1, 1, 3), s, dtype=torch.long), ok, cand)
      idn.frame += 1
    y, v = yaw_fn(s, lk) if yaw_fn else (yaw, torch.zeros(n))
    valid, cap_s = tracker_fn(s, lk) if tracker_fn else (torch.zeros(n, dtype=torch.bool), torch.full((n,), -1e9, dtype=torch.float64))
    lk.update(s, DT, y, v, valid, cap_s)
    hist.append(L.NAMES[int(lk.phase[0])])
  return lk, idn, hist


def fresh_after(lag):
  """Tracker delivers a detection captured `lag` steps ago whenever a lock exists (robot-side stamps)."""
  def f(s, lk):
    ok = lk.lock_step >= 0
    return ok, torch.where(ok, torch.tensor(float(s - lag), dtype=torch.float64) * DT, torch.tensor(-1e9, dtype=torch.float64))
  return f


def first(hist, name):
  return hist.index(name) if name in hist else None


def t_delivery_and_fresh_release():
  lk, idn, h = run("none", {(0, 0): [0.9]}, 40, lat=3, tracker_fn=fresh_after(3))
  # frame captured at 0 is decided at 0 + 3 + COMPUTE_STEPS
  assert idn.calls[0] == (0, 0) and first(h, "wait") == 3 + L.COMPUTE_STEPS, h[:8]
  lock = 3 + L.COMPUTE_STEPS
  # release only when the tracker's estimate was captured at or after the lock
  assert first(h, "act") == lock + 3, (first(h, "act"), lock)
  assert all(p in ("init", "wait") for p in h[:lock + 3])


def t_dropped_first_frame():
  lk, idn, h = run("none", {(0, 0): [0.9], (0, 2): [0.9]}, 40, frame_ok=lambda s, i: s != 0, tracker_fn=fresh_after(2))
  assert idn.calls[0] == (0, 2), idn.calls
  assert lk.log[0]["first"]["capture_step"] == 2


def t_contradiction_turn_settle_select():
  # noun 1 (round); lone candidate scores 0.1 -> trigger; second view after settling finds agreeing candidate
  state = {"y": 0.0}

  def yaw_fn(s, lk):
    if lk.phase[0] == L.TURN:
      state["y"] = max(L.LOOK_YAW, state["y"] - 0.0075)
    vel = 0.4 if (lk.phase[0] == L.TURN and state["y"] > L.LOOK_YAW + 1e-9) else 0.0
    return torch.tensor([state["y"]]), torch.tensor([vel])
  script = {(0, 0): [0.1]}
  script.update({(0, s): [0.95, 0.2] for s in range(2, 400, 2)})
  lk, idn, h = run("look", script, 400, yaw_fn=yaw_fn, tracker_fn=fresh_after(2))
  assert lk.log[0]["trigger"] == "lone candidate contradicts noun"
  assert lk.log[0]["turn_end"] == "reached"
  settle = [e for e in lk.log[0]["events"] if e["what"] == "settled"][0]["step"]
  assert lk.log[0]["second"]["capture_step"] >= settle, (lk.log[0]["second"], settle)
  assert h[-1] == "act"


def t_missing_second_view():
  lk, idn, h = run("look", {(0, 0): [0.1]}, 400,
                   yaw_fn=lambda s, lk: (torch.tensor([L.LOOK_YAW]), torch.zeros(1)))
  assert lk.log[0]["second"] == "no candidate" and h[-1] == "abstain"
  ev = [e for e in lk.log[0]["events"] if e["what"] == "abstain"][0]
  assert ev["reason"] == "no candidate in second view"


def t_turn_timeout():
  lk, idn, h = run("look", {(0, 0): [0.1]}, 400, yaw_fn=lambda s, lk: (torch.zeros(1), torch.zeros(1)))
  assert lk.log[0]["turn_end"] == "turn_timeout" and h[-1] == "abstain"
  assert lk.log[0]["second"] is None  # no selection on an unsettled view


def t_stale_track_first_and_second():
  # first view: no fresh estimate -> released after WAIT_TIMEOUT, logged
  lk, idn, h = run("none", {(0, 0): [0.9]}, 200)
  rel = [e for e in lk.log[0]["events"] if e["what"] == "release"][0]
  assert rel["reason"] == "released_stale"
  assert rel["step"] - lk.lock_step[0] > L.WAIT_TIMEOUT_S / DT
  # second view: no fresh estimate -> abstain
  script = {(0, 0): [0.1]}
  script.update({(0, s): [0.95] for s in range(2, 400, 2)})
  lk, idn, h = run("look", script, 400, yaw_fn=lambda s, lk: (torch.tensor([L.LOOK_YAW]), torch.zeros(1)))
  assert h[-1] == "abstain"
  assert [e for e in lk.log[0]["events"] if e["what"] == "abstain"][0]["reason"] == "no fresh estimate after second view"


def t_old_estimate_not_accepted():
  # the tracker holds a valid estimate captured BEFORE the lock (old track): must not release on it
  def tr(s, lk):
    return torch.ones(1, dtype=torch.bool), torch.tensor([0.0], dtype=torch.float64)  # captured at step 0
  lk, idn, h = run("none", {(0, 2): [0.9]}, 200, tracker_fn=tr, frame_ok=lambda s, i: s != 0)
  rel = [e for e in lk.log[0]["events"] if e["what"] == "release"][0]
  assert rel["reason"] == "released_stale"


def t_no_candidate_window():
  lk, idn, h = run("none", {}, 60)
  rel = [e for e in lk.log[0]["events"] if e["what"] == "release"][0]
  # last window frame (captured at 14) delivered at 14 + lat + compute
  assert rel["reason"] == "no candidate in window" and rel["step"] == 14 + 2 + L.COMPUTE_STEPS, rel
  assert all(p == "init" for p in h[:rel["step"]])
  lk, idn, h = run("look", {}, 60)
  assert lk.log[0]["trigger"] == "no candidate"
  lk, idn, h = run("abstain", {}, 60)
  assert h[-1] == "abstain"


def t_override_holds():
  lk = L.LookT("none", [1], 1, "cpu", torch.tensor([2]))
  prev = torch.zeros(1, 9)
  new = torch.ones(1, 9)
  arm, gc, off = lk.override(prev, new, torch.ones(1, 1), torch.full((9,), 0.01))
  assert off.all() and torch.equal(arm, prev) and gc.item() == -1.0  # INIT: held, hand open
  lk.phase[:] = L.ACT
  arm, gc, off = lk.override(prev, new, torch.ones(1, 1), torch.full((9,), 0.01))
  assert not off.any() and torch.equal(arm, new)


if __name__ == "__main__":
  for name, fn in list(globals().items()):
    if name.startswith("t_"):
      fn()
      print("PASS", name)
