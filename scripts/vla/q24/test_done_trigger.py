"""Unit tests for done_trigger.DoneTrigger (synthetic observations; no simulator)."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from done_trigger import DoneTrigger  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
spec = json.loads((ROOT / "output/deploy/v17b5400/deploy_spec.json").read_text())
names = spec["observation"]["obs_joint_names"]
default = torch.tensor([spec["joints"][n]["default_pos"] for n in names])


def obs(n, obj, plate, ok=1.0, age=0.05):
  o = torch.zeros(n, 63)
  o[:, 50:53] = torch.tensor(obj); o[:, 53] = ok; o[:, 54] = age
  o[:, 55:58] = torch.tensor(plate); o[:, 58] = 1.0; o[:, 59] = 0.05
  return o


def site(n=1):
  t = DoneTrigger(n, names, default, "cpu")
  return t, t.fk(torch.zeros(n, 17) + default)["site"][0].tolist()


def t_fires_after_hold_when_carried_placed_and_away():
  t, s = site()
  plate = [s[0] + 0.3, s[1], s[2] - 0.2]
  t.update(obs(1, [plate[0] - 0.2, plate[1], plate[2] + 0.02], plate), 0)        # first sighting on the table
  t.update(obs(1, [plate[0] - 0.1, plate[1], plate[2] + 0.12], plate), 1)        # carried (rose 10 cm)
  fired = [bool(t.update(obs(1, [plate[0], plate[1], plate[2] + 0.02], plate), k)[0]) for k in range(2, 40)]
  assert fired.index(True) == 2 + 24 - 2, fired.index(True)   # 25 consecutive steps -> fires on the 25th
  assert t.fired[0] and t.fire_step[0] == 26 and sum(fired) == 1


def t_never_fires_without_carry():
  t, s = site()
  plate = [s[0] + 0.3, s[1], s[2] - 0.2]
  for k in range(60):
    assert not t.update(obs(1, [plate[0], plate[1], plate[2] + 0.02], plate), k)[0]


def t_hand_near_resets_run():
  t, s = site()
  obj = [s[0] + 0.03, s[1], s[2]]
  plate = [obj[0], obj[1], obj[2] - 0.02]
  t.update(obs(1, [obj[0], obj[1], obj[2] - 0.10], plate), 0)
  t.update(obs(1, obj, plate), 1)                                                  # rose 10 cm: armed
  for k in range(2, 60):                                                           # object within 3 cm of the hand
    assert not t.update(obs(1, obj, plate), k)[0]


def t_stale_or_invalid_estimate_blocks():
  t, s = site()
  plate = [s[0] + 0.3, s[1], s[2] - 0.2]
  t.update(obs(1, [plate[0], plate[1], plate[2] - 0.08], plate), 0)
  for k in range(1, 60):
    assert not t.update(obs(1, [plate[0], plate[1], plate[2] + 0.02], plate, age=0.5), k)[0]


for name, f in list(globals().items()):
  if name.startswith("t_"):
    f(); print("ok", name)
