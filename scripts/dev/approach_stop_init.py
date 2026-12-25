"""Make a starting checkpoint for the stop-decision task from a walk-to-panel checkpoint.

  uv run python scripts/dev/approach_stop_init.py logs/rsl_rl/g1_approach/<run>/model_X.pt

Adds the sixth output to the actor (zero weights, small negative bias: it starts by rarely committing), two critic
inputs (zero weights), and drops the optimizer's running averages.
"""

import sys
from pathlib import Path

import torch

src = Path(sys.argv[1])
c = torch.load(src, map_location="cpu", weights_only=False)
a, v = c["actor_state_dict"], c["critic_state_dict"]
cat = torch.cat
a["distribution.std_param"] = cat((a["distribution.std_param"], torch.tensor([0.6])))
a["mlp.4.weight"] = cat((a["mlp.4.weight"], torch.zeros(1, a["mlp.4.weight"].shape[1])))
a["mlp.4.bias"] = cat((a["mlp.4.bias"], torch.tensor([-0.1])))
for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
  v[key] = cat((v[key], torch.full((1, 2), fill)), dim=1)
v["mlp.0.weight"] = cat((v["mlp.0.weight"], torch.zeros(v["mlp.0.weight"].shape[0], 2)), dim=1)
c["optimizer_state_dict"]["state"] = {}
out = Path("logs/rsl_rl/g1_approach_stop") / f"2026-12-25_00-00-00_init_from_{src.stem}"
out.mkdir(parents=True, exist_ok=True)
torch.save(c, out / src.name)
print(out.name, src.name)
