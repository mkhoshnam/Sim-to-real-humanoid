"""Step 60, trial and error for "when to stop walking": start work at random moments and note whether it worked.

  uv run python scripts/stop/data.py --steer <model> --switch <model> --finder --rollouts 20 --out output/when_to_work/data.pt

Every robot walks with the learned steering policy and starts the learned switch policy at a random moment: half of
them at a time drawn over the whole 1-14 s, half a random 0-5 s after the camera first has the panel roughly in reach.
Kept per robot: the network's inputs at that moment and one bit, the switch ended up turned (without a fall).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from g1pp.video import use_cpu_gl

use_cpu_gl()

import mjlab  # noqa: E402,F401
import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from g1pp import when_to_work as WW  # noqa: E402
from g1pp.tasks.approach.mdp import FrozenActor  # noqa: E402
from g1pp.tasks.approach.round import FrozenGRUActor, make_round_cfg  # noqa: E402
from g1pp.tasks.switch import mdp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--steer", required=True)
ap.add_argument("--switch", required=True)
ap.add_argument("--finder", action="store_true")
ap.add_argument("--num_envs", type=int, default=1024)
ap.add_argument("--rollouts", type=int, default=20)
ap.add_argument("--seed", type=int, default=2000)
ap.add_argument("--out", default="output/when_to_work/data.pt")
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()

cfg = make_round_cfg(num_envs=args.num_envs)
if args.finder:
  cfg.observations["actor"].terms["switch"].params["finder"] = True
  cfg.observations["steer"].terms["switch"].params["finder"] = True
cfg.seed = args.seed
env = ManagerBasedRlEnv(cfg, device=args.device)
N, dev = env.num_envs, env.device
torch.manual_seed(args.seed)
steer = FrozenGRUActor(Path(args.steer), N, dev)
hand = FrozenActor(Path(args.switch)).to(dev)
legs = env.action_manager.get_term("steer")
T = int(20.0 / env.step_dt)  # work starts by 14 s; a turn takes a few seconds at most

X, Y, WHEN = [], [], []
with torch.inference_mode():
  for k in range(args.rollouts):
    t0 = time.time()
    obs, _ = env.reset()
    steer.h.zero_()
    history = WW.History(N, obs["steer"].shape[1], env.step_dt, dev)
    by_clock = torch.rand(N, device=dev) < 0.5
    at_time = 1.0 + 13.0 * torch.rand(N, device=dev)
    delay = 5.0 * torch.rand(N, device=dev)
    first_near = torch.full((N,), float("inf"), device=dev)
    feats = torch.zeros(N, obs["steer"].shape[1] * len(WW.LAGS), device=dev)
    when = torch.full((N,), float("nan"), device=dev)
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    live = torch.ones(N, dtype=torch.bool, device=dev)
    for step in range(T):
      t = step * env.step_dt
      seen = obs["steer"]
      v = seen[:, -12:]  # plate centre 3, facing 3, seen, age, lever 2, seen, age
      near = (v[:, 6] > 0.5) & (v[:, 0] > 0.2) & (v[:, 0] < 0.7) & (v[:, 1].abs() < 0.35)
      first_near = torch.where(near & torch.isinf(first_near), torch.full_like(first_near, t), first_near)
      f = history.push(seen)
      due = torch.where(by_clock, at_time <= t, first_near + delay <= t)
      go = (~legs.working) & (due | (t >= 14.0))
      if bool(go.any()):
        ids = go.nonzero().flatten()
        legs.start_work(ids)
        feats[ids], when[ids] = f[ids], t
      steering = steer(seen)
      act = torch.where(legs.working[:, None], hand(obs["actor"]), torch.zeros(N, 16, device=dev))
      at = mdp.at_goal(env) > 0.5
      obs, _, term, trunc, _ = env.step(torch.cat((act, steering), dim=-1))
      fell |= live & env.termination_manager.get_term("robot_fell")
      live &= ~(term | trunc)
    ok = at & ~fell
    X.append(feats.cpu())
    Y.append(ok.cpu())
    WHEN.append(when.cpu())
    print(f"rollout {k + 1}/{args.rollouts}: worked {float(ok.float().mean()):.3f} (clock starts "
          f"{float(ok[by_clock].float().mean()):.3f}, near starts {float(ok[~by_clock].float().mean()):.3f}), "
          f"{time.time() - t0:.0f} s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": torch.cat(X), "y": torch.cat(Y), "when": torch.cat(WHEN), "args": vars(args)}, out)
