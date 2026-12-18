# Project notes for Claude
- On a new machine, read HANDOFF.md first (setup, what is not in git, how the denver-specific rules below translate).
- HARD RULE: the actor policy may only use real-robot inputs (encoders, IMU, own last action, camera-derived estimates
  via `src/g1pp/perception.py`). Sim state is allowed in critic observations and rewards only. "Anything means anything": no simulator labels or
  ground truth in the actor even with noise added (e.g. masks must come from colour thresholding of rendered RGB, never
  from the simulator's segmentation). Update the table in
  docs/DESIGN.md whenever an actor input changes.
- Run all Python on `denver` via `ssh denver` (`export PATH=$HOME/.local/bin:$PATH; uv run ...`). The local path is an
  sshfs mount. Headless rendering: `g1pp.video.use_cpu_gl()` (Mesa EGL). EGLError tracebacks at exit are harmless.
- Shared GPUs: check `nvidia-smi` first. Our tmux sessions are `pp_*`. Never touch other users' jobs.
- Isaac Lab (`~/Mohammad/isaaclab_ws/env_isaaclab`) is read-only. Never install into it.
- Read NOTES.md first: it holds the current status, runs and lessons. Keep it updated after each meaningful step, and
  delete runs, scripts and files that are not useful anymore (the user's preference).
