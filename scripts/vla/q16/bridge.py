"""VLA Step 5: GR00T policy server for the Isaac closed-loop test (runs in the GR00T env, ~/Mohammad/vla/Isaac-GR00T).

The Isaac env is read-only and has no zmq, so the client (scripts/vla/isaac_vla_scene.py --vla) talks to this server over
a local TCP socket with length-prefixed pickles (trusted, localhost only).

Request:  {"q": [B, nj] float32 encoder readings (deploy-spec joint order), "joint_names": [...],
           "video": [B, 2, H, W, 3] uint8 (VLA camera frames t-20 and t at 25 Hz), "instruction": [B] str}
         optional "rtc": {"prev": {key: [B, T, D]} the chunk being executed (absolute, as replied), "offset": its index at
           observation time, "frozen": steps executed before the reply can be used, "overlap": steps to inpaint, "ramp": rate}
           -> GR00T's built-in real-time chunking: the previous chunk (re-expressed relative to the new state and
           normalized exactly like training actions by the processor) is inpainted into the new one
Reply:    {key: [B, T, D] float32} = Gr00tPolicy.get_action() output (absolute targets, physical units)
The REAL_G1 state is built with the same code as the dataset (build_dataset.layout: MuJoCo FK from encoders).

  source ~/Mohammad/vla/env.sh && uv run --no-sync python ~/Mohammad/pick_place/scripts/vla/gr00t_bridge_server.py \
      --model-path <checkpoint> --port 5591
"""

from __future__ import annotations

import argparse
import pickle
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_dataset import ACTION_KEYS, FK, STATE_KEYS, layout  # noqa: E402


def recv_msg(c):
  n = struct.unpack("!Q", _recv(c, 8))[0]
  return pickle.loads(_recv(c, n))


def _recv(c, n):
  buf = bytearray()
  while len(buf) < n:
    chunk = c.recv(min(1 << 22, n - len(buf)))
    if not chunk:
      raise ConnectionError("client closed")
    buf += chunk
  return bytes(buf)


def send_msg(c, obj):
  b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
  c.sendall(struct.pack("!Q", len(b)) + b)


def rtc_get_action(policy, obs, rtc):
  """Gr00tPolicy._get_action with the previous chunk as an inpainting prior (gr00t_n1d7 action head, "action" input)."""
  import torch
  from gr00t.data.types import MessageType, VLAStepData
  from gr00t.policy.gr00t_policy import _rec_to_dtype

  H = next(iter(rtc["prev"].values())).shape[1]
  idx = np.minimum(rtc["offset"] + np.arange(H), H - 1)  # shifted so index 0 = the step the new chunk starts at
  prev = {k: np.asarray(v, np.float32)[:, idx] for k, v in rtc["prev"].items()}
  if "limited" in rtc:
    # Recompute both wrist FK channels and all action fields from the actual controller targets.
    q = rtc["limited"]
    b, t, d = q.shape
    assert t == rtc["overlap"] == rtc["frozen"]
    ac = layout(q.reshape(-1, d), rtc["names"], rtc["fk"], action=True).reshape(b, t, -1)
    col = 0
    for key, width in ACTION_KEYS:
      prev[key][:, :t] = ac[:, :, col:col+width]
      col += width
  ov = int(min(rtc["overlap"], H - rtc["offset"]))
  opts = {"action_horizon": ov, "rtc_overlap_steps": ov, "rtc_frozen_steps": int(min(rtc["frozen"], ov)),
          "rtc_ramp_rate": float(rtc["ramp"])}
  items, states = [], []
  for i, o in enumerate(policy._unbatch_observation(obs)):
    sd = VLAStepData(images=o["video"], states=o["state"], actions={k: v[i] for k, v in prev.items()},
                     text=o["language"][policy.language_key][0], embodiment=policy.embodiment_tag)
    states.append(sd.states)
    items.append(policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": sd}]))
  inp = _rec_to_dtype(policy.collate_fn(items), dtype=torch.bfloat16)
  with torch.inference_mode():
    pred = policy.model.get_action(**inp, options=opts)
  bs = {k: np.stack([s[k] for s in states], 0) for k in policy.modality_configs["state"].modality_keys}
  out = policy.processor.decode_action(pred["action_pred"].float().cpu().numpy(), policy.embodiment_tag, bs)
  return {k: v.astype(np.float32) for k, v in out.items()}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model-path", required=True)
  ap.add_argument("--embodiment-tag", default="REAL_G1")
  ap.add_argument("--modality-config", default=str(Path.home() / "Mohammad/vla/tools/real_g1_config.py"))
  ap.add_argument("--port", type=int, default=5591)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--denoise-steps", type=int, choices=range(1, 5), help="Override the action head at inference only")
  ap.add_argument("--action-seed", type=int, help="Seed policy sampling once per client connection")
  ap.add_argument("--profile", action="store_true", help="Allow the local batch-one timing client")
  a = ap.parse_args()
  import importlib.util

  spec = importlib.util.spec_from_file_location("real_g1_config", a.modality_config)
  spec.loader.exec_module(importlib.util.module_from_spec(spec))  # registers the REAL_G1 modality config
  from gr00t.policy import Gr00tPolicy

  policy = Gr00tPolicy(model_path=a.model_path, embodiment_tag=a.embodiment_tag, device=a.device, strict=True)
  head = policy.model.action_head
  if a.denoise_steps is not None:
    head.num_inference_timesteps = a.denoise_steps
  print(f"denoising steps {head.num_inference_timesteps}, action seed {a.action_seed}", flush=True)
  if a.profile:
    from profile_v7 import GpuTimer
    timer = GpuTimer(policy.model)
  fk = None
  srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  srv.bind(("127.0.0.1", a.port))
  srv.listen(1)
  print(f"READY port {a.port} model {a.model_path}", flush=True)
  while True:
    c, _ = srv.accept()
    if a.action_seed is not None:
      import torch
      torch.manual_seed(a.action_seed)
    print("client connected", flush=True)
    try:
      while True:
        req = recv_msg(c)
        if req.get("cmd") == "close":
          break
        t0 = time.time()
        if a.profile:
          head.num_inference_timesteps = req["steps"]
          if req["measure"]:
            timer.start()
        fk = fk or FK(req["joint_names"])
        q = np.asarray(req["q"], np.float32)
        st = np.stack([layout(q[i:i + 1], req["joint_names"], fk, action=False)[0] for i in range(len(q))])
        state, i0 = {}, 0
        for k, n in STATE_KEYS:
          state[k] = st[:, None, i0:i0 + n].astype(np.float32)
          i0 += n
        obs = {"video": {"ego_view": np.asarray(req["video"], np.uint8)}, "state": state,
               "language": {"annotation.human.task_description": [[s] for s in req["instruction"]]}}
        if req.get("rtc") is not None:
          if "limited" in req["rtc"]:
            req["rtc"].update(fk=fk, names=req["joint_names"])
          act = rtc_get_action(policy, obs, req["rtc"])
        else:
          act, _ = policy.get_action(obs)
        result = {k: np.asarray(v, np.float32) for k, v in act.items()}
        if a.profile and req["measure"]:
          result = (result, timer.stop(head.num_inference_timesteps))
        send_msg(c, result)
        print(f"batch {len(q)} {time.time() - t0:.2f}s", flush=True)
    except ConnectionError as e:
      print("disconnected:", e, flush=True)
    finally:
      c.close()


if __name__ == "__main__":
  main()
