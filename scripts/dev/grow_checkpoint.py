"""Warm start with new inputs: copy a checkpoint and insert zero-weight input columns (behaviour unchanged).

The source checkpoint is only read. New columns get zero first-layer weights (and zero Adam moments), the
observation normaliser gets mean 0 and the given std for them, so the grown network computes exactly what the old
one did until training uses the new inputs.

  uv run python scripts/dev/grow_checkpoint.py --src <run>/model_3800.pt --dst <new_run>/model_3800.pt \
      --actor_insert 60:3:0.1 --critic_insert 60:3:0.1 --critic_insert 129:5:0.1

--*_insert POS:COUNT:STD (POS in the *new* layout, applied in the given order).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--actor_insert", action="append", default=[])
ap.add_argument("--critic_insert", action="append", default=[])
a = ap.parse_args()

d = torch.load(a.src, map_location="cpu", weights_only=False)


def ins(t: torch.Tensor, dim: int, pos: int, k: int, val: float) -> torch.Tensor:
  shape = list(t.shape)
  shape[dim] = k
  new = torch.full(shape, val, dtype=t.dtype)
  return torch.cat([t.narrow(dim, 0, pos), new, t.narrow(dim, pos, t.shape[dim] - pos)], dim)


opt = d.get("optimizer_state_dict")
for which, specs in (("actor", a.actor_insert), ("critic", a.critic_insert)):
  sd = d[f"{which}_state_dict"]
  for spec in specs:
    pos, k, std = spec.split(":")
    pos, k, std = int(pos), int(k), float(std)
    w_old = sd["mlp.0.weight"]
    sd["mlp.0.weight"] = ins(w_old, 1, pos, k, 0.0)
    sd["obs_normalizer._mean"] = ins(sd["obs_normalizer._mean"], 1, pos, k, 0.0)
    sd["obs_normalizer._var"] = ins(sd["obs_normalizer._var"], 1, pos, k, std**2)
    sd["obs_normalizer._std"] = ins(sd["obs_normalizer._std"], 1, pos, k, std)
    if opt is not None:  # Adam moments of that weight matrix (matched by shape)
      for st in opt["state"].values():
        for key in ("exp_avg", "exp_avg_sq"):
          if key in st and st[key].shape == w_old.shape:
            st[key] = ins(st[key], 1, pos, k, 0.0)
    print(which, "inserted", k, "inputs at", pos, "->", tuple(sd["mlp.0.weight"].shape))

# the two first layers have the same row count (512): make sure each Adam moment went to the right matrix only once
if opt is not None:
  shapes = sorted(tuple(st["exp_avg"].shape) for st in opt["state"].values() if "exp_avg" in st)
  print("optimizer moment shapes:", [s for s in shapes if len(s) == 2 and s[0] == 512])
Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
torch.save(d, a.dst)
print("wrote", a.dst)
