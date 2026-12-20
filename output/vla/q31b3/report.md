# Step 31B.3 · Offline geometry and retention audit

All assigned trials are included. Each row pools repeats on the same 128 starts. Stable finish is relative to the original plate centre. Native kept follows each engine's own rules. These single-object trials do not measure paired instruction success.

| Policy | Engine | Shape | N | No lift | Lift without entry | Entry then lost | Stable | Native kept | Early tip |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| v17b | mj | cyl46x58 | 256 | 64 | 20 | 147 | 25 | 32 | 209 |
| v17b | mj | cyl46x70 | 256 | 80 | 12 | 114 | 50 | 45 | 210 |
| v17b | mj | cyl54x58 | 256 | 31 | 9 | 74 | 142 | 142 | 115 |
| v17b | mj | cyl54x70 | 256 | 30 | 8 | 67 | 151 | 142 | 133 |
| v17b | mj | box46x46x70 | 256 | 22 | 4 | 34 | 196 | 191 | 130 |
| v17b | mj | box54x54x58 | 256 | 18 | 5 | 31 | 202 | 184 | 55 |
| v17b | is | cyl46x58 | 256 | 76 | 20 | 95 | 65 | 80 | 196 |
| v17b | is | cyl46x70 | 256 | 84 | 15 | 90 | 67 | 81 | 206 |
| v17b | is | cyl54x58 | 256 | 37 | 8 | 76 | 135 | 153 | 117 |
| v17b | is | cyl54x70 | 256 | 44 | 8 | 64 | 140 | 157 | 130 |
| v17b | is | box46x46x70 | 256 | 22 | 5 | 25 | 204 | 181 | 113 |
| v17b | is | box54x54x58 | 256 | 19 | 8 | 36 | 193 | 224 | 43 |
| v19c | mj | cyl46x58 | 256 | 66 | 22 | 127 | 41 | 38 | 186 |
| v19c | mj | cyl46x70 | 256 | 67 | 18 | 116 | 55 | 52 | 181 |
| v19c | mj | cyl54x58 | 256 | 25 | 11 | 63 | 157 | 161 | 90 |
| v19c | mj | cyl54x70 | 256 | 33 | 5 | 70 | 148 | 149 | 117 |
| v19c | mj | box46x46x70 | 256 | 16 | 5 | 35 | 200 | 203 | 128 |
| v19c | mj | box54x54x58 | 256 | 11 | 6 | 24 | 215 | 218 | 39 |
| v19c | is | cyl46x58 | 128 | 40 | 9 | 47 | 32 | 41 | 97 |
| v19c | is | cyl46x70 | 128 | 29 | 6 | 54 | 39 | 40 | 103 |
| v19c | is | cyl54x58 | 128 | 19 | 3 | 35 | 71 | 82 | 57 |
| v19c | is | cyl54x70 | 128 | 14 | 2 | 38 | 74 | 85 | 51 |
| v19c | is | box46x46x70 | 128 | 4 | 2 | 13 | 109 | 96 | 55 |
| v19c | is | box54x54x58 | 128 | 5 | 2 | 27 | 94 | 116 | 24 |

## Diameter comparison

Percentage points for 54 minus 46 mm with 95% paired layout intervals. After lift is the stable-finish difference minus the lift difference. It quantifies the net change in later losses across all attempts. Only the algebraic decomposition is exact. It cannot identify a causal effect of improving a grasp.

| Engine and policy | Measure | Difference | Interval |
|---|---|---:|---|
| mj_v17b | stable | +42.58 | [+36.72, +48.44] |
| mj_v17b | stable3 | +35.94 | [+30.08, +41.99] |
| mj_v17b | stable5 | +43.55 | [+37.50, +49.61] |
| mj_v17b | lift | +16.21 | [+11.72, +20.70] |
| mj_v17b | tip | -33.40 | [-39.45, -27.34] |
| mj_v17b | native | +40.43 | [+34.38, +46.29] |
| mj_v17b | no_entry | -2.93 | [-5.66, -0.20] |
| mj_v17b | entry_lost | -23.44 | [-29.69, -16.99] |
| mj_v17b | after_lift | +26.37 | [+20.12, +32.62] |
| mj_v17b | after_minus_acquisition | +10.16 | [+0.98, +19.34] |
| mj_v17b | no_withdrawn_sample | -12.11 | [-16.60, -7.81] |
| mj_v17b | withdrawn_then_lost | -11.33 | [-16.99, -5.66] |
| mj_v17b | departed | -2.34 | [-5.27, +0.39] |
| mj_v17b | brief_then_lost | -6.84 | [-11.33, -2.54] |
| mj_v19c | stable | +40.82 | [+34.38, +47.27] |
| mj_v19c | stable3 | +39.45 | [+33.20, +45.90] |
| mj_v19c | stable5 | +40.82 | [+34.57, +47.07] |
| mj_v19c | lift | +14.65 | [+10.35, +18.95] |
| mj_v19c | tip | -31.25 | [-37.70, -24.80] |
| mj_v19c | native | +42.97 | [+36.52, +49.41] |
| mj_v19c | no_entry | -4.69 | [-7.81, -1.76] |
| mj_v19c | entry_lost | -21.48 | [-27.54, -15.04] |
| mj_v19c | after_lift | +26.17 | [+19.73, +32.62] |
| mj_v19c | after_minus_acquisition | +11.52 | [+2.54, +20.31] |
| mj_v19c | no_withdrawn_sample | -5.86 | [-9.57, -2.15] |
| mj_v19c | withdrawn_then_lost | -15.62 | [-21.09, -10.16] |
| mj_v19c | departed | -2.93 | [-5.86, -0.20] |
| mj_v19c | brief_then_lost | -8.20 | [-11.72, -4.69] |
| is_v17b | stable | +27.93 | [+20.70, +35.16] |
| is_v17b | stable3 | +24.61 | [+17.77, +31.64] |
| is_v17b | stable5 | +27.73 | [+20.51, +34.96] |
| is_v17b | lift | +15.43 | [+10.16, +20.70] |
| is_v17b | tip | -30.27 | [-37.70, -23.05] |
| is_v17b | native | +29.10 | [+22.07, +36.13] |
| is_v17b | no_entry | -3.71 | [-6.25, -1.17] |
| is_v17b | entry_lost | -8.79 | [-15.04, -2.54] |
| is_v17b | after_lift | +12.50 | [+6.05, +18.75] |
| is_v17b | after_minus_acquisition | -2.93 | [-12.11, +6.25] |
| is_v17b | no_withdrawn_sample | -3.12 | [-7.23, +0.98] |
| is_v17b | withdrawn_then_lost | -5.66 | [-10.94, -0.39] |
| is_v17b | departed | -0.98 | [-4.10, +2.15] |
| is_v17b | brief_then_lost | -2.15 | [-5.47, +1.17] |
| is_v19c | stable | +28.91 | [+20.70, +37.11] |
| is_v19c | stable3 | +25.39 | [+17.58, +33.20] |
| is_v19c | stable5 | +29.69 | [+21.88, +37.50] |
| is_v19c | lift | +14.06 | [+7.81, +20.31] |
| is_v19c | tip | -35.94 | [-43.75, -28.52] |
| is_v19c | native | +33.59 | [+26.17, +41.02] |
| is_v19c | no_entry | -3.91 | [-7.42, -0.39] |
| is_v19c | entry_lost | -10.94 | [-18.36, -3.52] |
| is_v19c | after_lift | +14.84 | [+7.03, +22.66] |
| is_v19c | after_minus_acquisition | +0.78 | [-10.55, +12.11] |
| is_v19c | no_withdrawn_sample | -1.56 | [-7.42, +4.30] |
| is_v19c | withdrawn_then_lost | -9.38 | [-16.41, -2.34] |
| is_v19c | departed | -1.95 | [-5.87, +2.34] |
| is_v19c | brief_then_lost | -6.25 | [-10.94, -1.95] |

## Hand geometry at first contact and 100 ms after lift

Medians for v17b, pooled over heights and repeats. Link origins give a spacing proxy. The baseline for angle is upright. Samples 100 ms after lift require a live observation then. Hand error is the Euclidean norm of seven joint errors in radians.

| Engine | Width | Instant | n | Thumb to fingers mm | XY offset mm | Joint error rad | Angle ° | Hand distance mm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mj | 46 | touch | 508 | 111.017 | 44.412 | 0.304 | 1.100 | 52.238 |
| mj | 46 | lift | 368 | 92.669 | 12.240 | 0.339 | 49.563 | 25.826 |
| mj | 46 | plus100 | 368 | 91.377 | 14.225 | 0.271 | 56.344 | 28.886 |
| mj | 54 | touch | 508 | 111.854 | 48.733 | 0.295 | 0.681 | 55.407 |
| mj | 54 | lift | 451 | 89.833 | 9.504 | 0.268 | 19.529 | 23.715 |
| mj | 54 | plus100 | 451 | 88.477 | 10.219 | 0.218 | 21.242 | 25.324 |
| is | 46 | touch | 511 | 110.287 | 26.979 | 0.139 | 4.241 | 40.694 |
| is | 46 | lift | 352 | 95.462 | 15.081 | 0.409 | 49.465 | 25.350 |
| is | 46 | plus100 | 352 | 95.140 | 16.692 | 0.341 | 56.495 | 26.188 |
| is | 54 | touch | 503 | 111.637 | 31.852 | 0.136 | 3.430 | 42.714 |
| is | 54 | lift | 431 | 93.455 | 10.017 | 0.337 | 20.298 | 23.596 |
| is | 54 | plus100 | 431 | 92.975 | 11.150 | 0.301 | 23.425 | 23.703 |

## Exploratory breakdown of losses after entry

Withdrawal sample means a hand distance over 8 cm, centre height 10–65 mm and XY error under 4 cm after lift. Entry may have occurred while still in the air. Of the two loss categories, only the second contains evidence of withdrawal near the goal. Departed counts survivors in the second group finishing outside 4 cm. Sideways means the object's axis is within 30° of horizontal.

| Engine | Width | Lifted | Sideways at lift | Entered | Sideways at entry | Never withdrawn low at goal, lost | Withdrawn low then lost | Of those, departed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mj | 46 | 368 | 155 | 336 | 152 | 94 | 167 | 37 |
| mj | 54 | 451 | 54 | 434 | 58 | 32 | 109 | 25 |
| is | 46 | 352 | 148 | 317 | 129 | 66 | 119 | 35 |
| is | 54 | 431 | 67 | 415 | 68 | 50 | 90 | 30 |

## Orientation and completion among lifted cylinders

Exploratory counts for v17b. Sideways and other lifts can differ in many ways, so changing the orientation alone need not rescue these attempts.

| Engine | Width | Sideways at first lift | n | Stable | Native kept |
|---|---|---|---:|---:|---:|
| mj | 46 | yes | 155 | 5 | 7 |
| mj | 46 | no | 213 | 70 | 70 |
| mj | 54 | yes | 54 | 4 | 7 |
| mj | 54 | no | 397 | 289 | 277 |
| is | 46 | yes | 148 | 26 | 35 |
| is | 46 | no | 204 | 106 | 126 |
| is | 54 | yes | 67 | 6 | 13 |
| is | 54 | no | 364 | 269 | 297 |

## Before contact · v17b on the 46 × 70 mm cylinder

Wrist and root positions are logged after each 20 ms step. Observations and previous actions precede it. Relative wrist subtracts root translation only. Camera gaps require two valid estimates. Each row uses the first detected contact in either run as a cutoff.

| Comparison | Tick or offset | n | Wrist mm | Relative wrist mm | Root mm | Largest encoder gap rad | Previous action gap | Paired camera n | Estimate mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Startup criterion | STOP | | | | | | | | |
| mjmj | tick1 | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | — |
| mjmj | tick2 | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | — |
| mjmj | tick5 | 120 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 107 | 0.0001 |
| mjmj | tick10 | 117 | 0.0001 | 0.0001 | 0.0000 | 0.0000 | 0.0002 | 106 | 0.0067 |
| mjmj | tick20 | 98 | 0.0122 | 0.0123 | 0.0014 | 0.0002 | 0.0037 | 94 | 0.0303 |
| mjmj | minus500ms | 83 | 0.0034 | 0.0035 | 0.0010 | 0.0000 | 0.0014 | 72 | 0.0291 |
| mjmj | minus100ms | 119 | 0.1254 | 0.1408 | 0.0144 | 0.0015 | 0.0271 | 114 | 0.0885 |
| isis | tick1 | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | — |
| isis | tick2 | 122 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | — |
| isis | tick5 | 120 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 110 | 0.0000 |
| isis | tick10 | 118 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 111 | 0.0000 |
| isis | tick20 | 93 | 0.0002 | 0.0002 | 0.0000 | 0.0000 | 0.0025 | 92 | 0.0000 |
| isis | minus500ms | 76 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 67 | 0.0018 |
| isis | minus100ms | 120 | 0.2461 | 0.2377 | 0.0240 | 0.0021 | 0.0304 | 116 | 0.0960 |
| mjis | tick1 | 122 | 10.7125 | 8.2348 | 3.2719 | 0.0000 | 0.0000 | 0 | — |
| mjis | tick2 | 120 | 19.0767 | 19.6570 | 2.1548 | 0.0295 | 0.0000 | 0 | — |
| mjis | tick5 | 119 | 31.7246 | 29.3062 | 3.0650 | 0.0782 | 1.9590 | 105 | 5.3149 |
| mjis | tick10 | 114 | 31.4905 | 30.2770 | 4.5010 | 0.0992 | 1.5825 | 103 | 6.1051 |
| mjis | tick20 | 88 | 25.7870 | 23.4750 | 4.4082 | 0.1501 | 1.6226 | 85 | 6.7698 |
| mjis | minus500ms | 71 | 25.1314 | 24.8844 | 3.3177 | 0.1189 | 1.7137 | 64 | 5.8241 |
| mjis | minus100ms | 119 | 29.7710 | 27.2489 | 7.6214 | 0.1417 | 2.2983 | 110 | 12.8145 |
| q31b3_default_g0 | tick1 | 122 | 10.7125 | 8.2348 | 3.2719 | 0.0000 | 0.0000 | 0 | — |
| q31b3_default_g0 | tick2 | 120 | 19.0767 | 19.6570 | 2.1548 | 0.0295 | 0.0000 | 0 | — |
| q31b3_default_g0 | tick5 | 119 | 31.7246 | 29.3062 | 3.0650 | 0.0782 | 1.9590 | 105 | 5.3149 |
| q31b3_default_g0 | tick10 | 114 | 31.4959 | 30.2915 | 4.4997 | 0.0992 | 1.5730 | 103 | 6.1051 |
| q31b3_default_g0 | tick20 | 88 | 25.7982 | 23.4815 | 4.4235 | 0.1502 | 1.6243 | 85 | 6.5074 |
| q31b3_encoder_g0 | tick1 | 123 | 10.3286 | 7.4727 | 3.1486 | 0.0000 | 0.0000 | 0 | — |
| q31b3_encoder_g0 | tick2 | 120 | 17.5086 | 18.8823 | 2.1944 | 0.0263 | 0.0000 | 0 | — |
| q31b3_encoder_g0 | tick5 | 119 | 27.0585 | 28.4313 | 3.7203 | 0.0735 | 1.7798 | 105 | 4.7033 |
| q31b3_encoder_g0 | tick10 | 114 | 32.1364 | 31.9142 | 4.8368 | 0.1064 | 1.6374 | 103 | 6.8191 |
| q31b3_encoder_g0 | tick20 | 90 | 25.0062 | 22.9547 | 4.2416 | 0.1424 | 1.7307 | 86 | 7.1038 |
| q31b3_default_g1 | tick1 | 122 | 10.7125 | 8.2348 | 3.2719 | 0.0000 | 0.0000 | 0 | — |
| q31b3_default_g1 | tick2 | 120 | 19.0767 | 19.6570 | 2.1548 | 0.0295 | 0.0000 | 0 | — |
| q31b3_default_g1 | tick5 | 119 | 31.7244 | 29.3063 | 3.0650 | 0.0782 | 1.9795 | 105 | 5.3149 |
| q31b3_default_g1 | tick10 | 114 | 31.4903 | 30.2940 | 4.4998 | 0.0992 | 1.5723 | 103 | 6.1042 |
| q31b3_default_g1 | tick20 | 87 | 26.0759 | 23.9207 | 4.4151 | 0.1533 | 1.7129 | 83 | 6.7937 |
| q31b3_encoder_g1 | tick1 | 123 | 10.3286 | 7.4727 | 3.1486 | 0.0000 | 0.0000 | 0 | — |
| q31b3_encoder_g1 | tick2 | 120 | 17.5086 | 18.8823 | 2.1944 | 0.0263 | 0.0000 | 0 | — |
| q31b3_encoder_g1 | tick5 | 119 | 27.0585 | 28.4313 | 3.7203 | 0.0735 | 1.7798 | 105 | 4.7033 |
| q31b3_encoder_g1 | tick10 | 114 | 32.1364 | 31.9142 | 4.8353 | 0.1064 | 1.6355 | 103 | 6.7831 |
| q31b3_encoder_g1 | tick20 | 87 | 24.1071 | 22.7268 | 4.0841 | 0.1401 | 1.7472 | 82 | 6.6248 |

First-tick median over all 128 starts after averaging repeats was 10.712 mm with the default and 10.331 mm with encoder initialization. The table above excludes cases that already registered contact. One-second trials cannot establish a full-task success rate.

## Definitions and limitations

After removing MuJoCo auto-reset poses, both engines use the first 599 ticks. A common lift requires a rise above 30 mm from the first recorded centre and grasp distance under 60 mm. Entry is within 40 mm horizontally at or after lift. Stable finish additionally requires survival, withdrawal beyond 80 mm, centre height 10–65 mm above the table and all centres in the last 200 ms within 5 mm of the endpoint. Without live plate poses this can misclassify rolling and plate motion. No exact common score can be inferred. First contact uses the original flags in MuJoCo and >1 N in Isaac. Bootstrap intervals use 20,000 draws over 128 layouts with random seed 31203. They describe this one set of starts only. V19c has one Isaac repeat. See NOTES.md for interpretation.
