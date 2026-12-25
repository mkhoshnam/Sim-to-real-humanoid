"""The gauge part of the full inspection round (step 58), used by ``eval_round.py --gauge``.

Robot side: while walking up, once a second, and at the moment it starts to work, the robot takes a full-resolution
still with its head camera if its walking camera currently sees the panel within 1.2 m. Each still is read; a value is
reported only if two stills agree within 2 % of full scale ("two views agree", the rule of step 45), otherwise "not
sure". Inputs of the reading: the still (with camera errors), measured waist angles, the IMU's gravity estimate and the
operator's scale. Two readers on the same stills: ``gauge_net`` (hand-written finding, step 50) and ``gauge_found``
(learned finder, step 57).

World side: the gauge's face, value and needle are chosen at random per round; truth is used only to score.
"""

from __future__ import annotations

import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent / "inspect"))

W, H = 1280, 720
TOL = 0.02
GAUGE_Y, GAUGE_Z = (0.14, 0.32), (-0.06, 0.18)  # gauge centre from the switch: robot's left, up (metres)
AFTER_START = 5.0  # seconds of pictures after the robot started to work (it stands still then)
FACES = 12
READERS = ("gauge_net", "gauge_found")


class GaugeRound:
  @staticmethod
  def build(cfg, num_envs: int, seed: int):
    import io

    import world as W_
    from g1pp.tasks.approach.inspect_world import CENTRE, with_gauge

    self = GaugeRound()
    self.scales, self.needles, faces = [], [], []
    for k in range(FACES):
      sc = W_.sample(800000 + k, True)
      b = io.BytesIO()
      W_.face_png(sc, 768).convert("RGB").save(b, format="png")
      faces.append(b.getvalue())
      self.scales.append(tuple(float(x) for x in sc["spec"]))  # (vmin, vmax, start_deg, sweep_deg): the operator's
      st = sc["style"]  # the needle belongs to the face: a black dial has a light needle
      self.needles.append((tuple(c / 255 for c in st["needle"]), float(st["length"]), float(st["half_width"])))
    r = np.random.default_rng(seed + 11)
    self.face = r.integers(FACES, size=num_envs)
    self.frac = r.uniform(0.0, 1.0, size=num_envs)
    self.seed = seed
    p = np.random.default_rng(seed + 13)
    y, z = p.uniform(*GAUGE_Y, size=num_envs), p.uniform(*GAUGE_Z, size=num_envs)
    self.offset = np.stack((np.zeros(num_envs), y - CENTRE[1], z - CENTRE[2]), axis=1)  # from the default place
    return with_gauge(cfg, faces), self

  def start(self, env, walking_camera, legs, device):
    from g1pp.tasks.walk.env_cfg import WAIST_JOINTS

    self.env, self.cam, self.legs = env, walking_camera, legs
    m = env.sim.mj_model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    self.m = m
    self.jobs, self.seen_at, self.log = [], {}, []
    # move the gauge in every simulated world too, so the walking camera sees it where the stills show it
    ids = [m.geom(f"switch/{n}").id for n in ("bezel_vis", "dial_vis", "needle_vis")]
    self.home = np.array(m.geom_pos[ids])
    env.sim.expand_model_fields(("geom_pos",))
    offset = torch.as_tensor(self.offset, dtype=torch.float32, device=env.device)
    home = torch.as_tensor(self.home, dtype=torch.float32, device=env.device)
    env.sim.model.geom_pos[:, torch.as_tensor(ids, device=env.device)] = home[None] + offset[:, None]
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(WAIST_JOINTS, preserve_order=True)
    self.waist_ids = ids
    n = env.num_envs
    self.readings = [{r: [] for r in READERS} for _ in range(n)]
    self.stills = [[] for _ in range(n)]  # (step, small picture, caption) for the video
    self.raw = [[] for _ in range(n)]  # (step, {reader: [value_frac, conf, radius_px, view_deg]})
    from g1pp import gauge_trust as GT

    self.trust = GT.Trust() if GT.WEIGHTS.exists() else None  # step 62: the learned "which reading to trust"
    self.next_still = np.zeros(n)
    self.work_from = np.full(n, np.inf)

  def set_scene(self, m, i: int):
    from g1pp.tasks.approach.inspect_world import needle_pose, needle_size

    dial, needle, mats = self.ids
    k = int(self.face[i])
    m.geom_matid[dial] = mats[k]
    bezel = m.geom("switch/bezel_vis").id
    m.geom_pos[[bezel, dial]] = self.home[:2] + self.offset[i]
    _, _, start, sweep = self.scales[k]
    rgb, length, half_width = self.needles[k]
    pos, q = needle_pose(float(self.frac[i]), start, sweep, length)
    m.geom_pos[needle], m.geom_quat[needle] = pos + self.offset[i], q
    m.geom_size[needle] = needle_size(length, half_width)
    m.geom_rgba[needle] = (*rgb, 1.0)

  def step(self, step: int, t: float, go, live):
    """Called once per control step, before the step is taken."""
    v = self.cam.stream.tracker
    near = (v.valid[:, 0] & (v.age[:, 0] < 0.3) & (v.plate[:, :3].norm(dim=-1) < 1.2)).cpu().numpy()
    walking = (~self.legs.working & live).cpu().numpy()
    starts = go.cpu().numpy() & live.cpu().numpy()
    self.work_from[starts] = np.minimum(self.work_from[starts], t)
    just_started = (t - self.work_from >= 0) & (t - self.work_from <= AFTER_START) & live.cpu().numpy()
    due = ((walking | just_started) & near & (t >= self.next_still)) | starts
    ids = np.flatnonzero(due)
    if not len(ids):
      return
    self.next_still[ids] = t + 1.0
    sd = self.env.sim.data
    qpos, mpos, mquat = sd.qpos.cpu().numpy(), sd.mocap_pos.cpu().numpy(), sd.mocap_quat.cpu().numpy()
    waist = self.env.scene["robot"].data.joint_pos_biased[:, self.waist_ids].cpu().numpy()
    grav = self.env._g1pp_gravity.cpu().numpy()
    plate = v.plate[:, :3].norm(dim=-1).cpu().numpy()
    for i in ids:
      self.jobs.append((int(i), step, qpos[i].copy(), mpos[i].copy(), mquat[i].copy(), waist[i].copy(), grav[i].copy()))
      self.seen_at[(int(i), step)] = (round(float(plate[i]), 3), bool(walking[i]))

  def _process(self):
    """Draw and read the queued stills in parallel worker processes."""
    ids = (self.m.geom("switch/dial_vis").id, self.m.geom("switch/needle_vis").id)
    self.ids = (*ids, [self.m.material(f"switch/face{k}").id for k in range(FACES)])
    workers = min(24, len(self.jobs), os.cpu_count() or 1)
    if not workers:
      return
    with tempfile.TemporaryDirectory(prefix="g1pp_stills_") as tmp:
      tmp = Path(tmp)
      mujoco.mj_saveModel(self.m, str(tmp / "model.mjb"))
      shared = {"ids": self.ids, "face": self.face, "frac": self.frac, "scales": self.scales, "needles": self.needles, "offset": self.offset, "home": self.home,
                "seed": self.seed}
      (tmp / "shared.pkl").write_bytes(pickle.dumps(shared))
      env = {**os.environ, "OMP_NUM_THREADS": "1", "LP_NUM_THREADS": "1", "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": ""}
      procs = []
      for w in range(workers):
        (tmp / f"jobs{w}.pkl").write_bytes(pickle.dumps(self.jobs[w::workers]))
        procs.append(subprocess.Popen([sys.executable, "-X", "faulthandler", __file__, str(tmp), str(w)], env=env,
                                      stdout=subprocess.DEVNULL, stderr=open(tmp / f"err{w}.txt", "w")))
      for w, p in enumerate(procs):
        p.wait()
        if not (tmp / f"done{w}.pkl").exists():
          raise RuntimeError(f"still worker {w} ended with {p.returncode}:\n" + "\n".join(l for l in (tmp / f"err{w}.txt").read_text().splitlines() if "EGL" not in l and "frozen" not in l)[:6000])
      done = [x for w in range(workers) for x in pickle.loads((tmp / f"done{w}.pkl").read_bytes())]
    for i, step, fracs, small, said, raw in sorted(done, key=lambda x: (x[0], x[1])):
      for name, f in fracs.items():
        self.readings[i][name].append(f)
      dist, walking = self.seen_at[(i, step)]
      self.log.append({"round": i, "step": step, "plate_m": dist, "walking": walking, "face": int(self.face[i]),
                       "value": round(float(self.frac[i]), 4), "raw": raw,
                       **{f"{k}_error": round(float(f - self.frac[i]), 4) for k, f in fracs.items()}})
      self.stills[i].append((step, small, said))
      self.raw[i].append((step, raw))

  def answer(self, i: int, name: str):
    """The value (fraction of the scale) two stills agree on, or None."""
    got = self.readings[i][name]
    best = None
    for a in range(len(got)):
      for b in range(a + 1, len(got)):
        if abs(got[a] - got[b]) <= TOL:
          best = 0.5 * (got[a] + got[b])  # the latest agreeing pair wins: the closest views
    return best

  def trusted(self, i: int, step: int | None = None):
    """The learned rule's value (fraction of the scale) from the readings made up to ``step``, or None."""
    got = {name: [raw[name] for at, raw in self.raw[i] if name in raw and (step is None or at <= step)]
           for name in READERS}
    return self.trust.answer(got)

  def results(self, turned: np.ndarray) -> dict:
    self._process()
    n = len(self.frac)
    out = {"gauge_stills_per_round_median": float(np.median([len(s) for s in self.stills]))}
    self.correct = {}
    for name in (*READERS, *(("learned trust",) if self.trust else ())):
      ans = [self.trusted(i) if name == "learned trust" else self.answer(i, name) for i in range(n)]
      right = np.array([a is not None and abs(a - self.frac[i]) <= TOL for i, a in enumerate(ans)])
      wrong = np.array([a is not None and abs(a - self.frac[i]) > TOL for i, a in enumerate(ans)])
      self.correct[name] = right
      out[f"gauge ({name})"] = {"read_correctly": round(float(right.mean()), 4), "read_wrong": round(float(wrong.mean()), 4),
                                "not_sure": round(float(1 - right.mean() - wrong.mean()), 4),
                                "wrong_sizes_pct_of_scale": sorted(round(100 * abs(ans[i] - self.frac[i]), 1)
                                                                   for i in np.flatnonzero(wrong))}
      out[f"full_round ({name}): gauge right and switch turned"] = round(float((right & turned).mean()), 4)
    return out

  def full_success(self, turned: np.ndarray) -> np.ndarray:
    return self.correct["learned trust" if self.trust else "gauge_net"] & turned

  def caption(self, img: Image.Image, i: int, step: int, font):
    dr = ImageDraw.Draw(img)
    vmin, vmax = self.scales[int(self.face[i])][:2]
    past = [x for x in self.stills[i] if x[0] <= step]
    text = f"gauge: true {vmin + self.frac[i] * (vmax - vmin):.3g}"
    if past:
      img.paste(Image.fromarray(past[-1][1]), (390, 50))
      said = past[-1][2]
      if self.trust:
        best = self.trusted(i, step)
        said = "not sure" if best is None else f"{vmin + best * (vmax - vmin):.3g}"
      dr.text((390, 188), f"robot reports: {said}", fill=(255, 255, 255), font=font)
    dr.rectangle((0, 30, 300, 58), fill=(0, 0, 0))
    dr.text((8, 34), text, fill=(255, 255, 255), font=font)


def _worker(folder: Path, w: int):
  # load torch's compiler (triton, with its own LLVM) before a drawing context loads Mesa's LLVM: the other way round
  # segfaults, and torch would otherwise import it lazily in the middle of the first reading
  import tensordict  # noqa: F401
  import torch._dynamo  # noqa: F401

  from g1pp import gauge_found as GF
  from g1pp import gauge_net as GN
  from g1pp.video import use_cpu_gl

  use_cpu_gl()
  torch.set_num_threads(1)
  G = GaugeRound()
  sh = pickle.loads((folder / "shared.pkl").read_bytes())
  G.ids, G.face, G.frac, G.scales, G.needles = sh["ids"], sh["face"], sh["frac"], sh["scales"], sh["needles"]
  G.offset, G.home = sh["offset"], sh["home"]
  m = mujoco.MjModel.from_binary_path(str(folder / "model.mjb"))
  d = mujoco.MjData(m)
  ren = mujoco.Renderer(m, H, W)
  opt = mujoco.MjvOption()
  opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  fovy = float(m.cam_fovy[m.camera("robot/d435").id])
  f = 0.5 * H / math.tan(math.radians(fovy) / 2)
  intr = (f, f, W / 2, H / 2)
  # draw everything first, then read
  drawn, out = [], []
  for i, step, qpos, mpos, mquat, waist, grav in pickle.loads((folder / f"jobs{w}.pkl").read_bytes()):
    r = np.random.default_rng((sh["seed"] + 12, i, step))  # camera errors of this still
    d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = qpos, mpos, mquat
    G.set_scene(m, i)  # before mj_forward, which places the geoms
    mujoco.mj_forward(m, d)
    ren.update_scene(d, camera="robot/d435", scene_option=opt)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    rgb = ren.render().astype(np.float32)
    ren.enable_depth_rendering()
    ren.update_scene(d, camera="robot/d435", scene_option=opt)
    depth = ren.render().astype(np.float32).copy()
    ren.disable_depth_rendering()
    # camera errors, as in the gauge tests: exposure, blur, pixel noise, depth noise
    rgb = rgb * r.uniform(0.7, 1.2)
    blur = r.uniform(0.0, 1.2)
    if blur > 0.2:
      rgb = ndimage.gaussian_filter(rgb, (blur, blur, 0))
    rgb = np.clip(rgb + r.normal(0, r.uniform(1.0, 5.0), rgb.shape), 0, 255).astype(np.uint8)
    depth = np.where(depth < 10.0, depth + r.normal(0, 1, depth.shape).astype(np.float32) * 0.0015 * depth**2, 0.0)
    depth = depth.astype(np.float32)
    drawn.append((i, step, rgb, depth, waist, grav, r))
  ren.close()
  for i, step, rgb, depth, waist, grav, r in drawn:
    up = GN.camera_up(waist + r.uniform(-0.01, 0.01, 3), grav / np.linalg.norm(grav))
    vmin, vmax, start, sweep = G.scales[int(G.face[i])]
    spec = GN.GaugeSpec(vmin, vmax, start, sweep)
    fracs, said, raw = {}, [], {}
    for name, reader in (("gauge_net", GN), ("gauge_found", GF)):
      got = reader.read_gauge(rgb, depth, intr, up, spec)
      if got is not None:  # every reading, also the unsure ones: the learned trust rule (step 62) reads these
        raw[name] = [(got["value"] - vmin) / (vmax - vmin), got["conf"], float(got["radius_px"]), float(got["view_deg"])]
      if got is not None and reader.accept(got):
        fracs[name] = (got["value"] - vmin) / (vmax - vmin)
        said.append(f"{got['value']:.3g}")
      else:
        said.append("not sure")
    out.append((i, step, fracs, np.asarray(Image.fromarray(rgb).resize((240, 135))), said[0], raw))
  (folder / f"done{w}.pkl").write_bytes(pickle.dumps(out))


if __name__ == "__main__":
  _worker(Path(sys.argv[1]), int(sys.argv[2]))
