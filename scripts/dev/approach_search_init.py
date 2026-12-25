"""Make a starting checkpoint for the search task (step 56) from a walk-to-panel checkpoint.

  uv run python scripts/dev/approach_search_init.py logs/rsl_rl/g1_approach/<run>/model_X.pt

Actor unchanged except the exploration noise, raised again to 0.25 (it had shrunk to 0.004-0.16); the critic gets one
more input (zero weights); the optimizer's running averages are dropped.
"""

import sys
from pathlib import Path

import torch

src = Path(sys.argv[1])
c = torch.load(src, map_location="cpu", weights_only=False)
a, v = c["actor_state_dict"], c["critic_state_dict"]
cat = torch.cat
a["distribution.std_param"] = torch.full_like(a["distribution.std_param"], 0.25)
for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
  v[key] = cat((v[key], torch.full((1, 1), fill)), dim=1)
v["mlp.0.weight"] = cat((v["mlp.0.weight"], torch.zeros(v["mlp.0.weight"].shape[0], 1)), dim=1)
c["optimizer_state_dict"]["state"] = {}
out = Path("logs/rsl_rl/g1_approach_search") / f"2026-12-25_00-00-00_init_from_{src.stem}"
out.mkdir(parents=True, exist_ok=True)
torch.save(c, out / src.name)
print(out.name, src.name)
