# Which channel exposes the policy to the engine difference under identical commands (v17b, Step 35B replays)

48 matched MuJoCo / Isaac trace pairs, 128 layouts each. Previous-action inputs differ by at most 0.0e+00 (negative control). Exposure = change of the policy output when that channel is taken from the other engine. Grip is in command units (-1 open .. +1 closed), arm is the norm of the 9 arm actions.

## 0-0.5 s

Cross = MuJoCo vs Isaac. MJ / IS = run 1 vs run 2 of the same engine (noise floor).

| channel | grip cross | grip MJ | grip IS | arm cross | arm MJ | arm IS | obs cross | obs MJ | obs IS |
|---|---|---|---|---|---|---|---|---|---|
| arm velocity | 0.107 | 0.001 | 0.000 | 1.003 | 0.016 | 0.000 | 0.4040 | 0.0065 | 0.0000 |
| finger encoders | 0.060 | 0.002 | 0.000 | 0.572 | 0.020 | 0.000 | 0.2239 | 0.0044 | 0.0000 |
| camera plate | 0.041 | 0.000 | 0.000 | 0.222 | 0.001 | 0.000 | 0.0318 | 0.0000 | 0.0000 |
| camera object | 0.034 | 0.000 | 0.000 | 0.307 | 0.004 | 0.001 | 0.0244 | 0.0004 | 0.0001 |
| arm position | 0.033 | 0.000 | 0.000 | 0.369 | 0.002 | 0.000 | 0.0194 | 0.0001 | 0.0000 |
| IMU | 0.031 | 0.000 | 0.000 | 0.395 | 0.003 | 0.000 | 0.0314 | 0.0002 | 0.0000 |
| all | 0.160 | 0.003 | 0.000 | 1.464 | 0.032 | 0.002 | 0.1256 | 0.0021 | 0.0000 |

## 0.5-1.5 s

Cross = MuJoCo vs Isaac. MJ / IS = run 1 vs run 2 of the same engine (noise floor).

| channel | grip cross | grip MJ | grip IS | arm cross | arm MJ | arm IS | obs cross | obs MJ | obs IS |
|---|---|---|---|---|---|---|---|---|---|
| arm velocity | 0.081 | 0.006 | 0.000 | 1.169 | 0.098 | 0.000 | 0.3780 | 0.0274 | 0.0000 |
| finger encoders | 0.074 | 0.017 | 0.000 | 1.123 | 0.262 | 0.000 | 0.3266 | 0.0378 | 0.0000 |
| camera object | 0.071 | 0.018 | 0.000 | 0.966 | 0.228 | 0.002 | 0.0554 | 0.0146 | 0.0002 |
| IMU | 0.035 | 0.003 | 0.000 | 0.622 | 0.052 | 0.000 | 0.0413 | 0.0036 | 0.0000 |
| arm position | 0.030 | 0.001 | 0.000 | 0.414 | 0.020 | 0.000 | 0.0209 | 0.0011 | 0.0000 |
| camera plate | 0.029 | 0.003 | 0.000 | 0.533 | 0.052 | 0.001 | 0.0269 | 0.0014 | 0.0000 |
| all | 0.157 | 0.033 | 0.000 | 2.317 | 0.480 | 0.002 | 0.1490 | 0.0152 | 0.0000 |

## 1.5-3 s

Cross = MuJoCo vs Isaac. MJ / IS = run 1 vs run 2 of the same engine (noise floor).

| channel | grip cross | grip MJ | grip IS | arm cross | arm MJ | arm IS | obs cross | obs MJ | obs IS |
|---|---|---|---|---|---|---|---|---|---|
| camera object | 0.122 | 0.057 | 0.000 | 2.186 | 1.034 | 0.002 | 0.0789 | 0.0421 | 0.0002 |
| finger encoders | 0.072 | 0.026 | 0.000 | 0.834 | 0.268 | 0.000 | 0.2720 | 0.0394 | 0.0000 |
| arm velocity | 0.066 | 0.010 | 0.000 | 0.974 | 0.161 | 0.000 | 0.3555 | 0.0409 | 0.0000 |
| IMU | 0.035 | 0.007 | 0.000 | 0.619 | 0.138 | 0.000 | 0.0386 | 0.0095 | 0.0000 |
| camera plate | 0.029 | 0.009 | 0.000 | 0.635 | 0.190 | 0.001 | 0.0176 | 0.0049 | 0.0000 |
| arm position | 0.022 | 0.003 | 0.000 | 0.311 | 0.044 | 0.000 | 0.0167 | 0.0020 | 0.0000 |
| all | 0.178 | 0.077 | 0.000 | 2.874 | 1.277 | 0.003 | 0.1346 | 0.0222 | 0.0000 |
