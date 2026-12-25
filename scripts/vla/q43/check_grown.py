"""Step 43: the grown copy of v17b must compute exactly v17b's actions before training (new input columns are zero)."""
import sys

import torch

old, new = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])


def mlp(sd, x):
  x = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
  for i in range(0, 8, 2):
    x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
    if i < 6:
      x = torch.nn.functional.elu(x)
  return x


torch.manual_seed(0)
for which, n_old in (("actor", 63), ("critic", None)):
  a, b = old[f"{which}_state_dict"], new[f"{which}_state_dict"]
  n_old = a["mlp.0.weight"].shape[1]
  k = b["mlp.0.weight"].shape[1] - n_old
  x = torch.randn(1000, n_old)
  xb = torch.cat([x[:, :63], torch.randn(1000, k) * 3, x[:, 63:]], 1)
  d = (mlp(a, x) - mlp(b, xb)).abs().max().item()
  print(f"{which}: {n_old} -> {n_old + k} inputs, max output difference {d:.2e}")
  assert d < 1e-5
print("OK")
