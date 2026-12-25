# G1 humanoid: learned manipulation and inspection (simulation)

A Unitree G1 with a Dex3 right hand learns to walk to a panel, read a gauge, turn a switch or press a button, and to
pick an object and place it on a plate. The robot uses **only what a real robot has** (head camera, joint encoders,
IMU, its own commands): no simulator information in any policy or run-time decision. All results are in simulation
(MuJoCo / mjlab, checks in Isaac Lab).

| Task | Result | Video |
|---|---|---|
| Full round: walk, read gauge, turn switch | 83.6% of 256 rounds, 0 wrong readings, 0 falls | [video](output/video/learned_round/round_j_lever_net.mp4) |
| Turn a selector switch | 98.8% of 512 | [video](output/video/selector_switch/learned_finder_lever_it500_learned_legs.mp4) |
| Press a button | 100% of 512 | [video](output/video/push_button/learned_finder_it600_learned_legs.mp4) |
| Walk to the panel | 95.5% of 512 | [folder](output/video/walk_to_panel/) |
| Pick and place | see HANDOFF.md | [folder](output/video/pick_place/) |

## Documents

| File | What it holds |
|---|---|
| [HANDOFF.md](HANDOFF.md) | **Start here:** status, rules, how to run and train, what is not in git, next steps |
| [NOTES.md](NOTES.md) | The lab notebook: every step, run, result, mistake and review, with a step index |
| [docs/SCRIPTS.md](docs/SCRIPTS.md) | What every script and module does |
| [docs/DESIGN.md](docs/DESIGN.md) | Every input of the robot's policies and where it comes from |
| [docs/CANDIDATES.md](docs/CANDIDATES.md) | Frozen pick-and-place policies and how to reproduce them |
| [output/video/README.md](output/video/README.md) | All videos and what moves the robot in each |

## Quick start

```bash
uv sync     # Python 3.12, mjlab 1.6.0, MuJoCo Warp; needs an NVIDIA GPU
uv run python scripts/eval_skill.py --task switch --legs learned --finder --lever \
  --run logs/rsl_rl/g1_switch_legs/2026-12-25_00-30-48_switch_legs_v1 --checkpoint model_500.pt
```
