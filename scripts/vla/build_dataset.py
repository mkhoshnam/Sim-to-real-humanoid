"""VLA Step 2/3: raw Isaac recordings (scripts/vla/isaac_vla_scene.py --record) -> GR00T LeRobot v2 dataset with the
pretrained REAL_G1 keys (embodiment tag real_g1_relative_eef_relative_joints).

Per frame (25 Hz):
  observation.state = [left_wrist_eef_9d, right_wrist_eef_9d, left_hand 7, right_hand 7, left_arm 7, right_arm 7, waist 3]
  action            = same layout from the commanded joint targets + base_height_command 1 + navigate_command 3
Wrist poses: MuJoCo forward kinematics of the G1 MJCF from the joint *encoder* readings (state) or the commanded
targets (action), in the pelvis frame; xyz + rot6d (first two rows of R, GR00T's convention). All inputs are robot
signals. Hand order = REAL_G1's (inferred from its joint ranges): index_0, index_1, middle_0, middle_1, thumb_0..2.

  ssh denver 'cd ~/Mohammad/pick_place && uv run --with pyarrow python scripts/vla/build_dataset.py \
      --raw ~/Mohammad/vla/raw/v1 --out ~/Mohammad/vla/datasets/g1_pickplace_v1 [--clean_only]'
Rebalancing (2026-12-13 review: ~75% of v3's frames were after the first success):
  --post_success_s S          keep each demo only until S s after its first success (trimmed videos are re-encoded;
                              needs `--with imageio --with imageio-ffmpeg`)
  --drop_dagger_after_success skip DAgger clips whose first saved frame is already at/after the first success
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
HAND = ["index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
STATE_KEYS = [("left_wrist_eef_9d", 9), ("right_wrist_eef_9d", 9), ("left_hand", 7), ("right_hand", 7), ("left_arm", 7),
              ("right_arm", 7), ("waist", 3)]
ACTION_KEYS = STATE_KEYS + [("base_height_command", 1), ("navigate_command", 3)]
BASE_HEIGHT_CMD = 0.74  # standing (REAL_G1 range 0.2-0.74); constant: our robot does not crouch or walk
FPS = 25
CHUNK = 1000


def success_frame(m):
  """First recorded (local) frame at or after the first success, or None. Frames are every 2nd 50 Hz step."""
  if m.get("t_success") is None:
    return None
  return max(0, -(-round(50 * m["t_success"]) // 2) - m.get("first_frame", 0))


def _trim_video(job):
  src, dst, n = job
  import imageio
  r = imageio.get_reader(str(src))
  w = imageio.get_writer(str(dst), fps=FPS, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p")
  k = 0
  for f in r:
    if k >= n:
      break
    w.append_data(f)
    k += 1
  w.close()
  r.close()
  assert k == n, (src, k, n)
  return n


class FK:
  def __init__(self, joint_names):
    self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/g1_dex3/g1_dex3.xml"))
    self.d = mujoco.MjData(self.m)
    self.adr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in joint_names])
    self.pel = self.m.body("pelvis").id
    self.wr = {s: self.m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}

  def eef9(self, q):  # q [T, nj] in joint_names order -> {side: [T, 9]}
    out = {s: np.zeros((len(q), 9), np.float32) for s in self.wr}
    for t, qt in enumerate(q):
      self.d.qpos[:] = self.m.qpos0
      self.d.qpos[self.adr] = qt
      mujoco.mj_kinematics(self.m, self.d)
      Rp, pp = self.d.xmat[self.pel].reshape(3, 3), self.d.xpos[self.pel]
      for s, b in self.wr.items():
        R = Rp.T @ self.d.xmat[b].reshape(3, 3)
        out[s][t] = np.concatenate([Rp.T @ (self.d.xpos[b] - pp), R[:2].reshape(-1)])
    return out


def layout(q, names, fk, action):
  ix = {n: i for i, n in enumerate(names)}
  e = fk.eef9(q)
  parts = [e["left"], e["right"]]
  for s in ("left", "right"):
    parts.append(q[:, [ix[f"{s}_hand_{h}_joint"] for h in HAND]])
  for s in ("left", "right"):
    parts.append(q[:, [ix[f"{s}_{a}_joint"] for a in ARM]])
  parts.append(q[:, [ix[w] for w in WAIST]])
  if action:
    parts += [np.full((len(q), 1), BASE_HEIGHT_CMD, np.float32), np.zeros((len(q), 3), np.float32)]
  return np.concatenate(parts, 1).astype(np.float32)


def modality(keys):
  out, i = {}, 0
  for k, n in keys:
    out[k] = {"start": i, "end": i + n}
    i += n
  return out, i


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--raw", nargs="+", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--clean_only", action="store_true", help="skip episodes where another object was moved > 3 cm")
  ap.add_argument("--max_episodes", type=int, default=None)
  ap.add_argument("--post_success_s", type=float, default=None, help="keep only S s after the first success")
  ap.add_argument("--drop_dagger_after_success", action="store_true")
  ap.add_argument("--workers", type=int, default=16, help="processes for re-encoding trimmed videos")
  a = ap.parse_args()
  metas = sorted(p for r in a.raw for p in Path(r).expanduser().glob("*.json"))
  out = Path(a.out).expanduser()
  if out.exists():
    shutil.rmtree(out)
  (out / "meta").mkdir(parents=True)
  tasks, eps, fk, gidx, n_ep, skipped = {}, [], None, 0, 0, 0
  trim_jobs, n_drop_dag, n_post, n_pre = [], 0, 0, 0
  for mp in metas:
    m = json.loads(mp.read_text())
    if a.clean_only and not m["clean"]:
      skipped += 1
      continue
    if a.max_episodes and n_ep >= a.max_episodes:
      break
    sf = success_frame(m)
    if a.drop_dagger_after_success and m.get("dagger_switch_s") is not None and sf == 0:
      n_drop_dag += 1
      continue
    z = np.load(mp.with_suffix(".npz"))
    T0 = len(z["q"])
    T = T0 if (a.post_success_s is None or sf is None) else min(T0, sf + round(a.post_success_s * FPS) + 1)
    fk = fk or FK(m["joint_names"])
    st = layout(z["q"][:T], m["joint_names"], fk, action=False)
    ac = layout(z["cmd"][:T], m["joint_names"], fk, action=True)
    if sf is not None:
      n_pre, n_post = n_pre + min(sf, T), n_post + max(0, T - sf)
    ti = tasks.setdefault(m["instruction"], len(tasks))
    cols = {
      "observation.state": pa.array(list(st), type=pa.list_(pa.float32())),
      "action": pa.array(list(ac), type=pa.list_(pa.float32())),
      "timestamp": pa.array(np.arange(T, dtype=np.float32) / FPS),
      "frame_index": pa.array(np.arange(T, dtype=np.int64)),
      "episode_index": pa.array(np.full(T, n_ep, np.int64)),
      "index": pa.array(np.arange(gidx, gidx + T, dtype=np.int64)),
      "task_index": pa.array(np.full(T, ti, np.int64)),
      "annotation.human.task_description": pa.array(np.full(T, ti, np.int64)),
      "next.reward": pa.array(np.zeros(T, np.float32)),
      "next.done": pa.array(np.arange(T) == T - 1),
    }
    ch = n_ep // CHUNK  # LeRobot v2: chunks_size episodes per chunk folder
    ddir, vdir = out / f"data/chunk-{ch:03d}", out / f"videos/chunk-{ch:03d}/observation.images.ego_view"
    ddir.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), ddir / f"episode_{n_ep:06d}.parquet")
    if T < T0:  # trimmed: re-encode the first T frames (after the loop, in parallel)
      trim_jobs.append((mp.with_suffix(".mp4"), vdir / f"episode_{n_ep:06d}.mp4", T))
    else:
      try:  # hardlink (no extra disk quota); copy if on another filesystem
        os.link(mp.with_suffix(".mp4"), vdir / f"episode_{n_ep:06d}.mp4")
      except OSError:
        shutil.copy(mp.with_suffix(".mp4"), vdir / f"episode_{n_ep:06d}.mp4")
    eps.append({"episode_index": n_ep, "tasks": [m["instruction"]], "length": T, "source": mp.stem,
                "clean": m["clean"], "noise": m["noise"], "trimmed_from": T0 if T < T0 else None,
                "dagger": m.get("dagger_switch_s") is not None})
    gidx += T
    n_ep += 1
  if trim_jobs:
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
      for k, _ in enumerate(pool.imap_unordered(_trim_video, trim_jobs, chunksize=8)):
        if k % 500 == 0:
          print(f"re-encoded {k}/{len(trim_jobs)}", flush=True)
  smod, sdim = modality(STATE_KEYS)
  amod, adim = modality(ACTION_KEYS)
  (out / "meta/modality.json").write_text(json.dumps({
    "state": smod, "action": amod, "video": {"ego_view": {"original_key": "observation.images.ego_view"}},
    "annotation": {"human.task_description": {"original_key": "task_index"}}}, indent=2))
  (out / "meta/tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items()))
  (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
  vid = {"dtype": "video", "shape": [256, 456, 3], "names": ["height", "width", "channels"],
         "info": {"video.height": 256, "video.width": 456, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                  "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}}
  sc = lambda n: {"dtype": n, "shape": [1], "names": None}  # noqa: E731
  (out / "meta/info.json").write_text(json.dumps({
    "codebase_version": "v2.1", "robot_type": "unitree_g1_dex3_sim", "total_episodes": n_ep, "total_frames": gidx,
    "total_tasks": len(tasks), "chunks_size": CHUNK, "fps": FPS, "splits": {"train": f"0:{n_ep}"},
    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    "features": {"action": {"dtype": "float32", "shape": [adim], "names": None},
                 "observation.state": {"dtype": "float32", "shape": [sdim], "names": None},
                 "observation.images.ego_view": vid, "timestamp": sc("float32"), "frame_index": sc("int64"),
                 "episode_index": sc("int64"), "index": sc("int64"), "task_index": sc("int64")},
    "total_chunks": (n_ep + CHUNK - 1) // CHUNK, "total_videos": n_ep}, indent=2))
  print(json.dumps({"episodes": n_ep, "frames": gidx, "tasks": len(tasks), "skipped_not_clean": skipped,
                    "dagger_dropped_after_success": n_drop_dag, "trimmed": len(trim_jobs),
                    "frames_before_success": n_pre, "frames_at_or_after_success": n_post,
                    "post_success_fraction": round(n_post / max(n_pre + n_post, 1), 3), "out": str(out)}))


if __name__ == "__main__":
  main()
