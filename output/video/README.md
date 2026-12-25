# Videos, one folder per task (all simulation)

| Task | Newest learned video | Older, for comparison |
|---|---|---|
| Full inspection round (walk, read gauge, turn switch) | `learned_round/round_j_lever_net.mp4` (successes and failures) | `learned_round/round_i_all_learned.mp4`, `round_g_gauge.mp4`; `inspection_round/` (hand-written, gauge and button); `round_g_gauge_black_needle_bug.mp4` (needle drawn wrongly) |
| Walk + turn switch | `learned_round/round_h_learned_start.mp4` | `learned_round/round_a.mp4` ... `round_f_finder.mp4` |
| Turn the selector switch | `selector_switch/learned_finder_lever_it500_learned_legs.mp4` | `learned_finder_it500_learned_legs.mp4`, `selector_switch/success_*`, `failed_attempt_*` (hand-written) |
| Press the button | `push_button/learned_finder_it600_learned_legs.mp4` | `learned_it600_learned_legs.mp4`; `button_press/` (hand-written) |
| Walk to the panel | `walk_to_panel/learned_it3000.mp4`, `walk_to_panel/learned_stop_it2200.mp4` | `walk_to_panel/learned_it200.mp4` ... |
| Walking | `walking/walking_mujoco.mp4` | |
| Read a gauge | `gauge_reading/learned_gauge_net_mujoco.mp4`, `..._isaac.mp4` | `gauge_reading/gauge_reading_*.mp4` (hand-written) |
| Pick and place | `pick_place/` | files at the top level of this folder |
| Pick and place from a sentence | `vla/` | files at the top level of this folder |

## What is in control

| Videos | What moves the robot | Other parts |
|---|---|---|
| `learned_round/` | RL (PPO): walking, steering, standing, switch hand | Switch seen by the trained finder from `round_f` on. Start of work hand-written except `round_d`, `round_h`, `round_i`; `round_i`, `round_j` also have the learned gauge trust; `round_j` also the learned lever reader. |
| `selector_switch/learned_*`, `push_button/learned_*` | RL (PPO) | Colour and dark-pixel rules, except `learned_finder_*` (trained finder; `_lever_` also the trained lever reader) |
| `walk_to_panel/` | RL (PPO) | `learned_stop_*`: stop learned too |
| `walking/` | RL (PPO) | |
| `gauge_reading/learned_*` | reading only | Trained needle network, hand-written dial search |
| `pick_place/` | RL (PPO) | Colour detection |
| `vla/` | VLA: NVIDIA GR00T N1.7, fine-tuned | Pick and place from a sentence |
| `selector_switch/success_*`, `failed_*`, `button_press/`, `inspection_round/`, `gauge_reading/gauge_reading_*` | Hand-written (walking in the full rounds is learned) | For comparison |

New videos go into the task's folder; older ones are kept.
