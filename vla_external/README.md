# VLA (GR00T) side of the project: what is saved here

On denver the VLA work lived outside this repository, in `~/Mohammad/vla/` (about 58 GB). This folder keeps the small
files needed to understand and redo it. The large parts are not in git (sizes on Dec 18, 2026):

| On denver | Size | What it is | How to get it back |
|---|---|---|---|
| `vla/Isaac-GR00T/` | 16 GB (incl. its env) | NVIDIA Isaac-GR00T clone at commit `gr00t_commit.txt`, with local changes | `git clone https://github.com/NVIDIA/Isaac-GR00T.git`, `git checkout $(cat gr00t_commit.txt)`, `git apply gr00t_local_changes.diff` |
| `vla/checkpoints/GR00T-N1.7-3B*` | 6.6 GB | Base GR00T N1.7 3B model | Hugging Face `nvidia/GR00T-N1.7-3B` (see Isaac-GR00T README) |
| `vla/datasets/g1_pickplace_v3, v5, v8` | 8.8 GB | LeRobot-format demos from the RL expert in Isaac | Rebuild: `scripts/vla/build_dataset.py` from recorded rollouts (`scene_look.py --record`), see NOTES.md VLA steps |
| `vla/raw/` | 0.2 GB | Recorded expert rollouts (mp4 + joints) | `scene_look.py --record` |
| `vla/runs/v4 ... v8` | 26 GB | Fine-tuned GR00T checkpoints | Retrain with `step4_train.sh` / `chain_v*.sh` (VLA v7 two-step A is the reference VLA in NOTES.md) |
| `vla/ffmpeg_env/` | 0.6 GB | conda ffmpeg for video decoding | `conda create -p ffmpeg_env -c conda-forge ffmpeg` |

Saved here:
- `chain_v5.sh … chain_v9_full.sh`, `step4_train.sh`: the dataset → fine-tune → evaluation chains for VLA v1–v9.
- `env.sh`: environment used on denver (GPU 1, CUDA 12.1, ffmpeg path). It deliberately disables the expired HF token.
- `step13_gr00t.patch`, `gr00t_local_changes.diff`, `gr00t_git_status.txt`: our changes to Isaac-GR00T (the full diff
  was taken on Dec 18, 2026; the patch is the Step 13 subset).
- `tools/`: helper scripts (relative action statistics, phase weights, the G1 data config, a test-only launcher).
- `logs/`: training and bridge logs of every VLA step.

The evaluation side (Isaac scene, bridge server, reports) is in the main repository: `scripts/vla/`. The VLA work is
paused (see NOTES.md); VLA v7 stays the frozen reference.
