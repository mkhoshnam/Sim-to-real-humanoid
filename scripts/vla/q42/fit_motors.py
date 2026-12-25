"""Step 42: fit command -> encoder models from free-space motion and validate them on other command sequences.

  uv run python scripts/vla/q42/fit_motors.py <domain> [--pose]     # domain: isaac, P1 ... P5  (reference is always nom)
Fit sequences: seed 13, validation: seed 14 (both replayed in free space in the domain and in nominal MuJoCo).
-> output/vla/q42/models/<domain>.npz and <domain>_validation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from g1pp.motor_match import Commands, Model, Rollout, Spec, pose_features  # noqa: E402

Q = ROOT / "output/vla/q42"
SPEC = str(ROOT / "output/deploy/v17b5400/deploy_spec.json")
OBJS = ["cyl46x70", "cyl46x58", "cyl54x58", "box46x46x70"]
DEV = "cpu"
torch.set_num_threads(4)  # shared machine
SP = Spec(SPEC, 0.75, DEV)


def upright(domain, seed, o):
  """Calibration sequences where the robot never leaned more than 0.2 rad (from its own gravity estimate)."""
  obs = np.load(Q / f"runs/{domain}_cal_{o}_s{seed}_trace.npz")["obs"]
  return (obs[:, :, 39] < -np.cos(0.2)).all(0)


def load(domain, seed, other="nom"):
  """(q, v, u, u0): readings (T, N, J) and commands, for sequences upright in both `domain` and `other`."""
  Qs, Vs, Us, U0 = [], [], [], []
  for o in OBJS:
    z = np.load(Q / f"runs/{domain}_cal_{o}_s{seed}_trace.npz")
    obs = torch.tensor(z["obs"], dtype=torch.float32, device=DEV)
    up = torch.tensor(upright(domain, seed, o) & upright(other, seed, o), device=DEV)
    obs = obs[:, up]
    c = Commands(SP)
    u0 = c.start(obs[0])
    U = torch.stack([c.step(obs[t + 1, :, SP.last_idx:SP.last_idx + 10]) for t in range(obs.shape[0] - 1)])
    Qs.append(obs[:-1, :, SP.pos_idx]); Vs.append(obs[:-1, :, SP.vel_idx]); Us.append(U); U0.append(u0)
  return tuple(torch.cat(x, k).numpy() for x, k in ((Qs, 1), (Vs, 1), (Us, 1), (U0, 0)))


def _ar2(z1, z2):
  """Any (z1, z2) -> a stable second-order recursion x[t] = a1 x[t-1] + a2 x[t-2] + input."""
  a2 = 0.998 * np.tanh(z2)
  return 0.999 * (1 - a2) * np.tanh(z1), a2


def _inv_ar2(a1, a2):
  a2 = np.clip(a2, -0.95, 0.95)
  return np.arctanh(np.clip(a1 / (1 - a2) / 0.999, -0.99, 0.99)), np.arctanh(a2 / 0.998)


def _filter(a1, a2, x, y0):
  """y[t] = x[t] + a1 y[t-1] + a2 y[t-2] along axis 0, with y[-1] = y[-2] = y0."""
  zi = np.stack([(a1 + a2) * y0, a2 * y0])
  return lfilter([1.0], [1.0, -a1, -a2], x, axis=0, zi=zi)[0]


def fit(q, v, u, u0, pose=False):
  """Per joint: least-squares start, then minimise the OPEN-LOOP error (the quantity used at run time).
  q, v, u: (T, N, J) numpy; u0: (N, J). -> P, V (J, 6) in the layout of motor_match.Model."""
  T, N, J = q.shape
  U = np.concatenate([u0[None], u0[None], u], 0)  # U[t + 2] = u[t]
  Qm = np.concatenate([q[:1], q], 0)  # Qm[t + 1] = q[t]
  P, V = np.zeros((J, 6), np.float32), np.zeros((J, 6), np.float32)
  Phi = pose_features(torch.tensor(u.reshape(-1, J)[:, :9]) + SP.default[:9]).numpy().reshape(T, N, -1)[:T - 1]
  F = Phi.shape[2]
  W = np.zeros((J, F), np.float32)
  for j in range(J):
    q_, v_ = q[:, :, j], v[:, :, j]
    u1, u2, u3 = U[2:T + 1, :, j], U[1:T, :, j], U[0:T - 1, :, j]  # u[t], u[t-1], u[t-2] for t = 0..T-2
    one = np.ones_like(u1)

    def lstsq(cols, y):
      X = np.stack(cols, -1).reshape(-1, len(cols))
      R = ridge * np.eye(len(cols)) * len(X)
      return np.linalg.solve(X.T @ X + R, X.T @ y.reshape(-1))

    extra = [Phi[:, :, k] for k in range(F)] if pose and j < SP.n_arm else []
    ridge = 1e-5 if extra else 1e-6
    c, a1, a2, b1, b2, b3, *w = lstsq([one, q_[:-1], Qm[:T - 1, :, j], u1, u2, u3, *extra], q_[1:])
    qs = max((q_ - q_[0]).std(), 0.02)

    def p_of(th):
      a1_, a2_ = _ar2(th[0], th[1])
      x = th[2] + th[3] * u1 + th[4] * u2 + th[5] * u3
      if extra:
        x = x + Phi @ th[6:]
      return np.concatenate([q_[:1], _filter(a1_, a2_, x, q_[0])], 0)

    th0 = np.array([*_inv_ar2(a1, a2), c, b1, b2, b3, *w])
    reg = 0.01 * np.sqrt(q_.size)  # small ridge on the pose weights (they are nearly collinear with the commands)
    sol = least_squares(lambda th: np.concatenate([((p_of(th) - q_) / qs)[1:].ravel(), reg * th[6:]]), th0, max_nfev=40)
    th = sol.x
    ph = p_of(th)
    P[j] = [th[2], *_ar2(th[0], th[1]), th[3], th[4], th[5]]
    if extra:
      W[j] = th[6:]
    ridge = 1e-6
    # velocity: v[t+1] = d + e1 v[t] + e2 v[t-1] + f1 (p[t+1]-p[t]) + f2 (p[t]-p[t-1]) + f3 (u[t]-p[t])
    pm = np.concatenate([ph[:1], ph], 0)
    d1, d2, d3 = ph[1:] - ph[:-1], ph[:-1] - pm[:T - 1], u1 - ph[:-1]
    vm = np.concatenate([v_[:1], v_], 0)
    d, e1, e2, f1, f2, f3 = lstsq([one, v_[:-1], vm[:T - 1], d1, d2, d3], v_[1:])
    vs = max(v_.std(), 0.05)

    def v_of(th):
      a1_, a2_ = _ar2(th[0], th[1])
      x = th[2] + th[3] * d1 + th[4] * d2 + th[5] * d3
      zero = np.zeros(N)
      return np.concatenate([zero[None], _filter(a1_, a2_, x, zero)], 0)

    th0 = np.array([*_inv_ar2(e1, e2), d, f1, f2, f3])
    th = least_squares(lambda th: ((v_of(th) - v_) / vs)[1:].ravel(), th0, max_nfev=40).x
    V[j] = [th[2], *_ar2(th[0], th[1]), th[3], th[4], th[5]]
  return P, V, W


def rollout(m, q, v, u, u0):
  """Open-loop prediction from commands only, with the run-time code (motor_match.Rollout)."""
  r = Rollout(m, torch.tensor(q[0]), torch.tensor(u0))
  p, vh = [r.p1.numpy()], [r.v1.numpy()]
  for t in range(q.shape[0] - 1):
    r.step(torch.tensor(u[t]))
    p.append(r.p1.numpy()); vh.append(r.v1.numpy())
  return np.stack(p), np.stack(vh)


def main():
  dom = sys.argv[1]
  pose = "--pose" in sys.argv  # the one allowed model upgrade (protocol stage 1)
  out = Q / "models"
  out.mkdir(parents=True, exist_ok=True)
  models = {}
  for tag, d in (("ref", "nom"), ("loc", dom)):
    q, v, u, u0 = load(d, 13, dom if d == "nom" else "nom")
    if pose:  # 28 parameters per arm joint: every third sequence is plenty and three times faster
      q, v, u, u0 = q[:, ::3], v[:, ::3], u[:, ::3], u0[::3]
    P, V, W = fit(q, v, u, u0, pose=pose)
    models[tag] = Model(torch.tensor(P), torch.tensor(V), torch.tensor(W) if pose else None, SP.default)
  np.savez(out / f"{dom}.npz", joints=np.array(SP.joints),
           **{f"{k}_{n}": getattr(m, n).cpu().numpy() for k, m in models.items() for n in ("P", "V", "W")
              if getattr(m, n) is not None})
  qr, vr, ur, u0r = load("nom", 14, dom)
  ql, vl, ul, u0l = load(dom, 14)
  n = min(qr.shape[1], ql.shape[1])
  assert qr.shape[1] == ql.shape[1] and np.allclose(ur, ul, atol=1e-5), "validation commands differ between domains"
  pr, prv = rollout(models["ref"], qr, vr, ur, u0r)
  pl, plv = rollout(models["loc"], ql, vl, ul, u0l)
  res = {"domain": dom, "sequences": n}
  groups = {"arm": slice(0, SP.n_arm), "finger": slice(SP.n_arm, len(SP.joints))}
  for g, s in groups.items():
    for name, o_l, o_r, a, b in (("position", ql, qr, pl, pr), ("velocity", vl, vr, plv, prv)):
      raw = float(np.abs(o_l - o_r)[2:, :, s].mean())
      cor = float(np.abs(o_l - (a - b) - o_r)[2:, :, s].mean())
      res[f"{g} {name}"] = {"reading_difference": raw, "after_sense_correction": cor,
                            "removed": 1 - cor / max(raw, 1e-9),
                            "model_error_local": float(np.abs(o_l - a)[2:, :, s].mean()),
                            "model_error_reference": float(np.abs(o_r - b)[2:, :, s].mean())}
  (out / f"{dom}_validation{'_pose' if pose else ''}.json").write_text(json.dumps(res, indent=1))
  print(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
