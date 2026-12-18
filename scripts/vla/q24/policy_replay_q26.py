"""Step 26 policy audit: feed recorded closed-loop observations back to the frozen expert, offline.

For each trace (output/vla/q26/*_trace.npz) the recorded observation of every step is run through the same torch ONNX
executor the scene uses, with the same batch shape [64, 63], on cuda:0, cuda:1 and cpu, twice each; a batch-size
variant (all steps of a run in one batch) shows whether kernel selection by batch size changes the bits. Compares
with the action recorded in the loop. Writes output/vla/q26/policy_replay.md. MLP expert (no hidden state).
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from g1pp.runtime import OnnxPolicy  # noqa: E402

R = ROOT / "output/vla/q26"
files = sorted(R.glob("*_g?_r?_trace.npz"))
devs = [d for d in ("cuda:0", "cuda:1", "cpu") if d == "cpu" or int(d[-1]) < torch.cuda.device_count()]
pols = {d: OnnxPolicy(ROOT / "output/deploy/v17b5400/policy.onnx", d) for d in devs}
assert not pols["cpu"].recurrent
stats = {}  # (device, mode) -> [n_rows, n_rows_bit_equal, max_abs]
rec_gpu = {}
with torch.inference_mode():
  for f in files:
    z = np.load(f)
    obs, act = z["obs"], z["act"]  # [T, N, 63], [T, N, 10]; act = the loop's policy output (look none: last_act = a)
    g = int(f.stem.split("_g")[1][0])
    for d in devs:
      for rep in (0, 1):
        out = np.stack([pols[d](torch.from_numpy(o).to(d)).cpu().numpy() for o in obs])
        k = (d, "batch64", rep)
        s = stats.setdefault(k, [0, 0, 0.0])
        s[0] += out.shape[0] * out.shape[1]
        s[1] += int((out == act).all(-1).sum())
        s[2] = max(s[2], float(np.abs(out - act).max()))
        if rep == 0:
          rec_gpu.setdefault((d, g), [0, 0])
          rec_gpu[(d, g)][0] += out.shape[0] * out.shape[1]
          rec_gpu[(d, g)][1] += int((out == act).all(-1).sum())
      big = pols[d](torch.from_numpy(obs.reshape(-1, obs.shape[-1])).to(d)).cpu().numpy().reshape(act.shape)
      s = stats.setdefault((d, "one_batch", 0), [0, 0, 0.0])
      s[0] += big.shape[0] * big.shape[1]
      s[1] += int((big == act).all(-1).sum())
      s[2] = max(s[2], float(np.abs(big - act).max()))
    print(f.name, flush=True)
L = ["# Step 26 policy replay", "", f"{len(files)} traces; recorded observations -> frozen expert offline; "
     "compared with the action recorded in the closed loop.", "",
     "| device | batching | pass | rows | bit-identical | max abs diff |", "|---|---|---|---|---|---|"]
for (d, m, rep), (n, eq, mx) in sorted(stats.items()):
  L.append(f"| {d} | {m} | {rep} | {n} | {eq} ({eq / n:.2%}) | {mx:.3g} |")
L += ["", "By the GPU that recorded the run (batch 64, pass 0):", ""]
for (d, g), (n, eq) in sorted(rec_gpu.items()):
  L.append(f"- replay on {d}, recorded on GPU{g}: {eq}/{n} bit-identical")
(R / "policy_replay.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
