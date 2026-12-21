# Step 35D: which input group carries the engine difference in the first local decision? (exploratory)

Matched 35C pairs (MuJoCo vs Isaac; same source, object, rate, run, layout) at the first local tick after the hand-over. Frozen v17b 5400 ONNX policy evaluated in numpy on the recorded observations. Grip = clip(a9, -1, 1). Attribution = mean of the two swap directions. `scripts/vla/q24/analyze_q35d.py`.

Validation (35A base cyl46x70 run 1, |pi(obs[t]) - logged action| at t = 5/50/100/200): MuJoCo ['1.1e-06', '1.5e-06', '2.1e-06', '1.4e-06'], Isaac ['1.1e-06', '1.3e-06', '9.3e-07', '1.3e-06'].

## Switch end

Mean grip difference MuJoCo minus Isaac at the first local tick, and the part attributed to each group (pooled over sources and objects; pairs in brackets):

| rate | pairs | full | arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate | interaction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c07 | 1980 | +0.136 | +0.026 | +0.038 | -0.023 | +0.066 | +0.012 | +0.000 | +0.022 | -0.018 | +0.014 |
| base | 1987 | +0.231 | +0.056 | +0.021 | -0.006 | +0.105 | +0.007 | +0.000 | +0.051 | -0.017 | +0.015 |
| c13 | 1988 | +0.164 | +0.047 | +0.008 | +0.023 | +0.065 | -0.005 | +0.000 | +0.031 | -0.002 | -0.004 |

Share of the absolute grip difference: mean |attr_g| / mean |full| (all rates):

| arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|
| 0.11 | 0.42 | 0.45 | 0.36 | 0.17 | 0.00 | 0.39 | 0.17 |

Arm/waist command: mean projected share of the arm-command difference per group (all rates):

| arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|
| +0.01 | +0.12 | +0.29 | +0.20 | +0.07 | +0.00 | +0.24 | +0.10 |

Rate contrast of the grip difference, (c13 - c07) of mean(MJ - IS), per source x object, with the attributed part per group:

| source | object | full | arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|---|---|---|
| M | cyl46x70 | -0.033 | +0.016 | +0.035 | -0.015 | -0.073 | -0.009 | +0.000 | +0.041 | +0.020 |
| M | cyl46x58 | -0.360 | +0.013 | -0.151 | -0.038 | -0.116 | -0.054 | +0.000 | -0.020 | +0.001 |
| M | cyl54x58 | +0.102 | +0.058 | +0.006 | -0.016 | +0.025 | -0.029 | +0.000 | +0.086 | -0.003 |
| M | box46x46x70 | -0.095 | +0.025 | -0.013 | -0.071 | -0.015 | -0.024 | +0.000 | -0.050 | -0.016 |
| I | cyl46x70 | +0.068 | +0.006 | +0.107 | +0.087 | -0.018 | -0.007 | +0.000 | -0.097 | +0.055 |
| I | cyl46x58 | +0.078 | -0.014 | -0.098 | +0.107 | +0.054 | +0.000 | +0.000 | +0.026 | +0.029 |
| I | cyl54x58 | +0.251 | +0.031 | -0.046 | +0.182 | +0.072 | -0.001 | +0.000 | +0.032 | +0.032 |
| I | box46x46x70 | +0.202 | +0.041 | -0.071 | +0.121 | +0.060 | -0.007 | +0.000 | +0.060 | +0.008 |

## Switch on

Mean grip difference MuJoCo minus Isaac at the first local tick, and the part attributed to each group (pooled over sources and objects; pairs in brackets):

| rate | pairs | full | arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate | interaction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c07 | 2026 | +0.206 | -0.212 | +0.003 | +0.484 | +0.009 | +0.017 | +0.000 | -0.077 | -0.022 | +0.003 |
| base | 2024 | +0.181 | -0.220 | -0.000 | +0.480 | -0.002 | +0.018 | +0.000 | -0.080 | -0.022 | +0.008 |
| c13 | 2024 | +0.191 | -0.218 | -0.002 | +0.478 | +0.001 | +0.023 | +0.000 | -0.077 | -0.022 | +0.007 |

Share of the absolute grip difference: mean |attr_g| / mean |full| (all rates):

| arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|
| 0.46 | 0.06 | 0.94 | 0.20 | 0.28 | 0.00 | 0.32 | 0.09 |

Arm/waist command: mean projected share of the arm-command difference per group (all rates):

| arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|
| +0.07 | +0.01 | +0.52 | +0.08 | +0.16 | +0.00 | +0.12 | +0.04 |

Rate contrast of the grip difference, (c13 - c07) of mean(MJ - IS), per source x object, with the attributed part per group:

| source | object | full | arm_pos | hand_pos | arm_vel | hand_vel | imu | prev_action | cam_object | cam_plate |
|---|---|---|---|---|---|---|---|---|---|---|
| M | cyl46x70 | -0.063 | +0.005 | -0.003 | -0.029 | -0.036 | +0.001 | +0.000 | +0.010 | -0.003 |
| M | cyl46x58 | -0.040 | -0.017 | -0.003 | -0.020 | -0.025 | +0.008 | +0.000 | +0.011 | -0.001 |
| M | cyl54x58 | -0.015 | +0.002 | -0.012 | -0.034 | +0.012 | +0.001 | +0.000 | +0.013 | +0.009 |
| M | box46x46x70 | -0.043 | -0.020 | -0.005 | -0.004 | -0.010 | +0.014 | +0.000 | -0.035 | -0.001 |
| I | cyl46x70 | +0.031 | -0.003 | -0.005 | +0.030 | -0.000 | +0.004 | +0.000 | +0.014 | +0.001 |
| I | cyl46x58 | +0.013 | -0.004 | -0.000 | -0.002 | -0.009 | +0.013 | +0.000 | +0.001 | -0.003 |
| I | cyl54x58 | -0.004 | -0.005 | -0.011 | +0.005 | -0.005 | +0.011 | +0.000 | -0.014 | -0.002 |
| I | box46x46x70 | -0.008 | -0.003 | -0.006 | +0.003 | +0.008 | -0.001 | +0.000 | -0.005 | -0.001 |

