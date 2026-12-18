---
name: g1-pick-place-setup
description: "Where/how the G1 pick-place project runs (Denver server, own uv env, Isaac read-only, GPU etiquette)"
metadata:
  node_type: memory
  type: project
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-04T10:52:28.959Z
---

Project started 2026-12-04: Unitree G1 + Dex3 pick-and-place PPO policy, MuJoCo (mjlab 1.6.0) first, then zero-shot sim-to-sim to Isaac Lab, aimed at sim-to-real. User said "make a new env if you want to install something".

- Local path `/home/mohammad/Denver/...` is an sshfs mount of the shared server `denver` (2x A40). Run all Python/training ON Denver via `ssh denver` (uv at `~/.local/bin/uv`); project at `~/Mohammad/pick_place` with its own `.venv`.
- Isaac Sim 5.1 / Isaac Lab 2.3.2 live in `~/Mohammad/isaaclab_ws/env_isaaclab` (python 3.11) — use read-only, never install into it (same rule as the user's carry project).
- Denver is shared: nvidia-smi before launching, never kill jobs we didn't start; our tmux sessions are named `pp_*`.
- Headless MuJoCo rendering on Denver needs Mesa EGL (`g1pp.video.use_cpu_gl()`); NVIDIA EGL fails there.

**Why:** two machines + shared GPUs; the user's other workspace (humanoid_carry_ws) has the same conventions.
**How to apply:** launch with `scripts/train.sh <run> <gpus>`; see [[no-privileged-obs-rule]].
