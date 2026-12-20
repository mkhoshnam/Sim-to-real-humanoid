# Step 33 · Predictability ceiling and engine gap (offline; frozen policies; same starts)

## 1. Replicate ceiling (same start, same engine, same policy)

Each run is scored by the outcome rate of the other R−1 runs of its layout (leave-one-run-out). This is what an ideal predictor that decides before the runs diverge can reach. CI: 95% bootstrap over layouts. 'R=3/5' = mean over random subsets of the runs (convergence check). Divergence: first step at which any replicate's wrist differs by > 1 mm, relative to the first finger contact (median over layouts; negative = before contact).

| engine | policy | object | outcome | R | base | deterministic layouts | ceiling AUC [95% CI] | R=3 | R=5 | diverge vs contact (s) | layouts diverging > 0.1 s before contact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mj | v17b | cyl46x70 | kept | 10 | 0.18 | 45/128 | 0.76 [0.69, 0.82] | 0.68 | 0.73 | -0.04 | 54/127 |
| mj | v17b | cyl46x70 | lifted | 10 | 0.68 | 34/128 | 0.79 [0.73, 0.82] | 0.70 | 0.75 | -0.04 | 54/127 |
| mj | v17b | cyl46x70 | topple | 10 | 0.64 | 57/128 | 0.90 [0.86, 0.92] | 0.83 | 0.87 | -0.04 | 54/127 |
| mj | v17b | cyl46x58 | kept | 10 | 0.12 | 51/128 | 0.66 [0.57, 0.73] | 0.61 | 0.63 | -0.06 | 56/127 |
| mj | v17b | cyl46x58 | lifted | 10 | 0.74 | 23/128 | 0.69 [0.63, 0.74] | 0.63 | 0.66 | -0.06 | 56/127 |
| mj | v17b | cyl46x58 | topple | 10 | 0.72 | 57/128 | 0.88 [0.84, 0.91] | 0.80 | 0.85 | -0.06 | 56/127 |
| mj | v17b | cyl54x58 | kept | 10 | 0.57 | 37/128 | 0.85 [0.82, 0.88] | 0.79 | 0.83 | -0.08 | 53/127 |
| mj | v17b | cyl54x58 | lifted | 10 | 0.88 | 80/128 | 0.86 [0.79, 0.89] | 0.73 | 0.80 | -0.08 | 53/127 |
| mj | v17b | cyl54x58 | topple | 10 | 0.25 | 74/128 | 0.93 [0.89, 0.94] | 0.86 | 0.90 | -0.08 | 53/127 |
| mj | v17b | box46x46x70 | kept | 10 | 0.79 | 55/128 | 0.83 [0.78, 0.87] | 0.74 | 0.79 | +0.08 | 43/128 |
| mj | v17b | box46x46x70 | lifted | 10 | 0.92 | 100/128 | 0.92 [0.86, 0.95] | 0.82 | 0.87 | +0.08 | 43/128 |
| mj | v17b | box46x46x70 | topple | 10 | 0.35 | 98/128 | 0.98 [0.96, 0.99] | 0.95 | 0.97 | +0.08 | 43/128 |
| is | v17b | cyl46x70 | kept | 10 | 0.31 | 30/128 | 0.81 [0.76, 0.85] | 0.75 | 0.78 | -0.06 | 56/127 |
| is | v17b | cyl46x70 | lifted | 10 | 0.70 | 42/128 | 0.80 [0.75, 0.84] | 0.71 | 0.76 | -0.06 | 56/127 |
| is | v17b | cyl46x70 | topple | 10 | 0.62 | 78/128 | 0.95 [0.93, 0.97] | 0.89 | 0.93 | -0.06 | 56/127 |
| is | v17b | cyl46x58 | kept | 10 | 0.32 | 16/128 | 0.71 [0.65, 0.76] | 0.66 | 0.68 | -0.10 | 63/128 |
| is | v17b | cyl46x58 | lifted | 10 | 0.69 | 24/128 | 0.71 [0.66, 0.75] | 0.63 | 0.66 | -0.10 | 63/128 |
| is | v17b | cyl46x58 | topple | 10 | 0.72 | 65/128 | 0.90 [0.87, 0.93] | 0.82 | 0.87 | -0.10 | 63/128 |
| is | v17b | cyl54x58 | kept | 10 | 0.60 | 39/128 | 0.84 [0.79, 0.87] | 0.76 | 0.81 | -0.08 | 59/124 |
| is | v17b | cyl54x58 | lifted | 10 | 0.85 | 77/128 | 0.88 [0.83, 0.92] | 0.76 | 0.84 | -0.08 | 59/124 |
| is | v17b | cyl54x58 | topple | 10 | 0.37 | 72/128 | 0.94 [0.92, 0.96] | 0.88 | 0.92 | -0.08 | 59/124 |
| is | v17b | box46x46x70 | kept | 10 | 0.69 | 37/128 | 0.82 [0.78, 0.86] | 0.75 | 0.78 | -0.08 | 60/127 |
| is | v17b | box46x46x70 | lifted | 10 | 0.92 | 102/128 | 0.93 [0.88, 0.96] | 0.82 | 0.87 | -0.08 | 60/127 |
| is | v17b | box46x46x70 | topple | 10 | 0.25 | 95/128 | 0.96 [0.94, 0.98] | 0.93 | 0.95 | -0.08 | 60/127 |
| mj | v19c | cyl46x70 | kept | 10 | 0.22 | 42/128 | 0.79 [0.73, 0.83] | 0.71 | 0.75 | -0.04 | 51/127 |
| mj | v19c | cyl46x70 | lifted | 10 | 0.74 | 45/128 | 0.81 [0.76, 0.85] | 0.72 | 0.77 | -0.04 | 51/127 |
| mj | v19c | cyl46x70 | topple | 10 | 0.54 | 64/128 | 0.92 [0.88, 0.94] | 0.85 | 0.89 | -0.04 | 51/127 |
| mj | v19c | cyl46x58 | kept | 10 | 0.15 | 44/128 | 0.69 [0.61, 0.75] | 0.62 | 0.66 | -0.08 | 59/127 |
| mj | v19c | cyl46x58 | lifted | 10 | 0.77 | 38/128 | 0.72 [0.65, 0.78] | 0.64 | 0.68 | -0.08 | 59/127 |
| mj | v19c | cyl46x58 | topple | 10 | 0.67 | 54/128 | 0.89 [0.85, 0.92] | 0.82 | 0.86 | -0.08 | 59/127 |
| is | v19c | cyl46x70 | kept | 10 | 0.29 | 31/128 | 0.80 [0.75, 0.83] | 0.71 | 0.76 | -0.10 | 61/128 |
| is | v19c | cyl46x70 | lifted | 10 | 0.70 | 39/128 | 0.82 [0.78, 0.86] | 0.74 | 0.79 | -0.10 | 61/128 |
| is | v19c | cyl46x70 | topple | 10 | 0.64 | 75/128 | 0.94 [0.92, 0.96] | 0.88 | 0.92 | -0.10 | 61/128 |
| is | v19c | cyl46x58 | kept | 10 | 0.32 | 19/128 | 0.73 [0.69, 0.77] | 0.65 | 0.69 | -0.10 | 61/127 |
| is | v19c | cyl46x58 | lifted | 10 | 0.68 | 23/128 | 0.76 [0.72, 0.79] | 0.66 | 0.71 | -0.10 | 61/127 |
| is | v19c | cyl46x58 | topple | 10 | 0.74 | 70/128 | 0.91 [0.88, 0.93] | 0.83 | 0.88 | -0.10 | 61/127 |

## 5. How precisely must the start be known? (MuJoCo, v17b, object start shifted by δ mm)

For each layout, K runs with the object shifted by δ mm in a random direction (rest of the layout identical). 'Exact-start predictor' scores each shifted run by the outcome rate of the 10 unshifted replicates of its layout: an ideal predictor that knows the nominal start perfectly but not the δ error. 'Within-δ LOO' scores each run by the other shifted runs of its layout (an ideal predictor that knows the start only to ±δ). δ = 0 is the replicate ceiling of part 1. For scale: the robot's camera estimate error just before contact had std (0.8, 1.3, 0.9) cm per axis in Step 32A (MuJoCo), i.e. about 10–20 mm.

'Arrival shift' = median distance between the pinch point relative to the object at first contact in the shifted run and its mean over the unshifted replicates (the policy re-aims, so it is smaller than δ). Compare with the MuJoCo–Isaac arrival difference in part 3.

| object | outcome | δ mm | arrival shift mm | K | base | exact-start predictor AUC [95% CI] | within-δ LOO AUC | corr(p_δ, p_0) |
|---|---|---|---|---|---|---|---|---|
| cyl46x70 | kept | 0 | 0.5 | 10 | 0.18 | 0.76 (replicate ceiling) | 0.76 | 1.00 |
| cyl46x70 | kept | 1 | 2.6 | 8 | 0.22 | 0.73 [0.68, 0.77] | 0.72 | 0.68 |
| cyl46x70 | kept | 2 | 3.5 | 8 | 0.20 | 0.70 [0.64, 0.74] | 0.67 | 0.61 |
| cyl46x70 | kept | 5 | 5.0 | 8 | 0.24 | 0.72 [0.67, 0.76] | 0.72 | 0.63 |
| cyl46x70 | kept | 10 | 8.0 | 8 | 0.22 | 0.70 [0.64, 0.75] | 0.72 | 0.58 |
| cyl46x70 | kept | 20 | 12.2 | 8 | 0.24 | 0.67 [0.61, 0.72] | 0.69 | 0.56 |
| cyl46x70 | kept | 40 | 19.0 | 8 | 0.22 | 0.63 [0.57, 0.68] | 0.66 | 0.44 |
| cyl46x70 | lifted | 0 | 0.5 | 10 | 0.68 | 0.79 (replicate ceiling) | 0.79 | 1.00 |
| cyl46x70 | lifted | 1 | 2.6 | 8 | 0.71 | 0.79 [0.74, 0.83] | 0.79 | 0.77 |
| cyl46x70 | lifted | 2 | 3.5 | 8 | 0.73 | 0.73 [0.68, 0.78] | 0.73 | 0.66 |
| cyl46x70 | lifted | 5 | 5.0 | 8 | 0.72 | 0.75 [0.72, 0.79] | 0.75 | 0.69 |
| cyl46x70 | lifted | 10 | 8.0 | 8 | 0.71 | 0.69 [0.65, 0.74] | 0.68 | 0.62 |
| cyl46x70 | lifted | 20 | 12.2 | 8 | 0.70 | 0.70 [0.65, 0.74] | 0.73 | 0.60 |
| cyl46x70 | lifted | 40 | 19.0 | 8 | 0.71 | 0.66 [0.60, 0.70] | 0.67 | 0.48 |
| cyl46x70 | topple | 0 | 0.5 | 10 | 0.64 | 0.90 (replicate ceiling) | 0.90 | 1.00 |
| cyl46x70 | topple | 1 | 2.6 | 8 | 0.61 | 0.86 [0.83, 0.90] | 0.88 | 0.83 |
| cyl46x70 | topple | 2 | 3.5 | 8 | 0.62 | 0.83 [0.78, 0.87] | 0.84 | 0.80 |
| cyl46x70 | topple | 5 | 5.0 | 8 | 0.60 | 0.82 [0.77, 0.86] | 0.83 | 0.79 |
| cyl46x70 | topple | 10 | 8.0 | 8 | 0.62 | 0.80 [0.75, 0.85] | 0.82 | 0.76 |
| cyl46x70 | topple | 20 | 12.2 | 8 | 0.60 | 0.77 [0.73, 0.82] | 0.80 | 0.71 |
| cyl46x70 | topple | 40 | 19.0 | 8 | 0.62 | 0.71 [0.66, 0.76] | 0.75 | 0.60 |
| cyl46x58 | kept | 0 | 0.7 | 10 | 0.12 | 0.66 (replicate ceiling) | 0.66 | 1.00 |
| cyl46x58 | kept | 1 | 3.1 | 8 | 0.11 | 0.63 [0.56, 0.70] | 0.68 | 0.35 |
| cyl46x58 | kept | 2 | 3.9 | 8 | 0.12 | 0.61 [0.53, 0.66] | 0.66 | 0.34 |
| cyl46x58 | kept | 5 | 5.3 | 8 | 0.11 | 0.61 [0.54, 0.69] | 0.59 | 0.43 |
| cyl46x58 | kept | 10 | 7.9 | 8 | 0.12 | 0.59 [0.52, 0.65] | 0.66 | 0.26 |
| cyl46x58 | kept | 20 | 11.3 | 8 | 0.13 | 0.62 [0.54, 0.67] | 0.66 | 0.33 |
| cyl46x58 | kept | 40 | 17.8 | 8 | 0.13 | 0.62 [0.56, 0.68] | 0.64 | 0.36 |
| cyl46x58 | lifted | 0 | 0.7 | 10 | 0.74 | 0.69 (replicate ceiling) | 0.69 | 1.00 |
| cyl46x58 | lifted | 1 | 3.1 | 8 | 0.72 | 0.69 [0.63, 0.74] | 0.70 | 0.58 |
| cyl46x58 | lifted | 2 | 3.9 | 8 | 0.71 | 0.69 [0.64, 0.74] | 0.69 | 0.64 |
| cyl46x58 | lifted | 5 | 5.3 | 8 | 0.73 | 0.67 [0.62, 0.72] | 0.67 | 0.58 |
| cyl46x58 | lifted | 10 | 7.9 | 8 | 0.72 | 0.60 [0.54, 0.66] | 0.64 | 0.40 |
| cyl46x58 | lifted | 20 | 11.3 | 8 | 0.71 | 0.60 [0.55, 0.65] | 0.62 | 0.34 |
| cyl46x58 | lifted | 40 | 17.8 | 8 | 0.72 | 0.60 [0.55, 0.65] | 0.64 | 0.38 |
| cyl46x58 | topple | 0 | 0.7 | 10 | 0.72 | 0.88 (replicate ceiling) | 0.88 | 1.00 |
| cyl46x58 | topple | 1 | 3.1 | 8 | 0.74 | 0.83 [0.78, 0.88] | 0.85 | 0.79 |
| cyl46x58 | topple | 2 | 3.9 | 8 | 0.74 | 0.83 [0.78, 0.87] | 0.84 | 0.78 |
| cyl46x58 | topple | 5 | 5.3 | 8 | 0.74 | 0.80 [0.75, 0.84] | 0.81 | 0.72 |
| cyl46x58 | topple | 10 | 7.9 | 8 | 0.72 | 0.75 [0.68, 0.80] | 0.78 | 0.66 |
| cyl46x58 | topple | 20 | 11.3 | 8 | 0.73 | 0.76 [0.70, 0.80] | 0.78 | 0.69 |
| cyl46x58 | topple | 40 | 17.8 | 8 | 0.75 | 0.74 [0.69, 0.79] | 0.76 | 0.64 |
| cyl54x58 | kept | 0 | 0.8 | 10 | 0.57 | 0.85 (replicate ceiling) | 0.85 | 1.00 |
| cyl54x58 | kept | 1 | 2.9 | 8 | 0.54 | 0.82 [0.79, 0.86] | 0.83 | 0.82 |
| cyl54x58 | kept | 2 | 3.6 | 8 | 0.55 | 0.80 [0.76, 0.84] | 0.81 | 0.78 |
| cyl54x58 | kept | 5 | 5.2 | 8 | 0.53 | 0.75 [0.70, 0.79] | 0.81 | 0.66 |
| cyl54x58 | kept | 10 | 8.1 | 8 | 0.53 | 0.74 [0.69, 0.78] | 0.78 | 0.66 |
| cyl54x58 | kept | 20 | 11.3 | 8 | 0.52 | 0.72 [0.67, 0.77] | 0.73 | 0.67 |
| cyl54x58 | kept | 40 | 17.9 | 8 | 0.49 | 0.66 [0.62, 0.70] | 0.64 | 0.58 |
| cyl54x58 | lifted | 0 | 0.8 | 10 | 0.88 | 0.86 (replicate ceiling) | 0.86 | 1.00 |
| cyl54x58 | lifted | 1 | 2.9 | 8 | 0.86 | 0.80 [0.74, 0.85] | 0.82 | 0.73 |
| cyl54x58 | lifted | 2 | 3.6 | 8 | 0.88 | 0.80 [0.74, 0.87] | 0.83 | 0.68 |
| cyl54x58 | lifted | 5 | 5.2 | 8 | 0.86 | 0.77 [0.70, 0.84] | 0.82 | 0.61 |
| cyl54x58 | lifted | 10 | 8.1 | 8 | 0.86 | 0.74 [0.66, 0.80] | 0.77 | 0.67 |
| cyl54x58 | lifted | 20 | 11.3 | 8 | 0.87 | 0.72 [0.64, 0.79] | 0.76 | 0.61 |
| cyl54x58 | lifted | 40 | 17.9 | 8 | 0.86 | 0.61 [0.55, 0.68] | 0.66 | 0.37 |
| cyl54x58 | topple | 0 | 0.8 | 10 | 0.25 | 0.93 (replicate ceiling) | 0.93 | 1.00 |
| cyl54x58 | topple | 1 | 2.9 | 8 | 0.25 | 0.86 [0.82, 0.91] | 0.89 | 0.84 |
| cyl54x58 | topple | 2 | 3.6 | 8 | 0.25 | 0.84 [0.79, 0.88] | 0.87 | 0.79 |
| cyl54x58 | topple | 5 | 5.2 | 8 | 0.26 | 0.80 [0.74, 0.85] | 0.86 | 0.75 |
| cyl54x58 | topple | 10 | 8.1 | 8 | 0.29 | 0.76 [0.70, 0.82] | 0.82 | 0.72 |
| cyl54x58 | topple | 20 | 11.3 | 8 | 0.30 | 0.74 [0.68, 0.80] | 0.81 | 0.69 |
| cyl54x58 | topple | 40 | 17.9 | 8 | 0.33 | 0.64 [0.59, 0.69] | 0.70 | 0.46 |
| box46x46x70 | kept | 0 | 0.2 | 10 | 0.79 | 0.83 (replicate ceiling) | 0.83 | 1.00 |
| box46x46x70 | kept | 1 | 2.8 | 8 | 0.77 | 0.77 [0.71, 0.83] | 0.76 | 0.75 |
| box46x46x70 | kept | 2 | 3.3 | 8 | 0.78 | 0.80 [0.74, 0.84] | 0.79 | 0.76 |
| box46x46x70 | kept | 5 | 5.0 | 8 | 0.76 | 0.75 [0.68, 0.80] | 0.77 | 0.72 |
| box46x46x70 | kept | 10 | 8.0 | 8 | 0.75 | 0.69 [0.63, 0.75] | 0.70 | 0.61 |
| box46x46x70 | kept | 20 | 11.9 | 8 | 0.78 | 0.69 [0.64, 0.74] | 0.71 | 0.58 |
| box46x46x70 | kept | 40 | 18.5 | 8 | 0.77 | 0.61 [0.56, 0.67] | 0.63 | 0.46 |
| box46x46x70 | lifted | 0 | 0.2 | 10 | 0.92 | 0.92 (replicate ceiling) | 0.92 | 1.00 |
| box46x46x70 | lifted | 1 | 2.8 | 8 | 0.92 | 0.87 [0.80, 0.93] | 0.87 | 0.77 |
| box46x46x70 | lifted | 2 | 3.3 | 8 | 0.90 | 0.88 [0.82, 0.93] | 0.89 | 0.80 |
| box46x46x70 | lifted | 5 | 5.0 | 8 | 0.91 | 0.78 [0.66, 0.86] | 0.80 | 0.71 |
| box46x46x70 | lifted | 10 | 8.0 | 8 | 0.91 | 0.74 [0.64, 0.82] | 0.79 | 0.70 |
| box46x46x70 | lifted | 20 | 11.9 | 8 | 0.91 | 0.74 [0.66, 0.81] | 0.78 | 0.58 |
| box46x46x70 | lifted | 40 | 18.5 | 8 | 0.90 | 0.65 [0.58, 0.72] | 0.68 | 0.47 |
| box46x46x70 | topple | 0 | 0.2 | 10 | 0.35 | 0.98 (replicate ceiling) | 0.98 | 1.00 |
| box46x46x70 | topple | 1 | 2.8 | 8 | 0.33 | 0.93 [0.90, 0.96] | 0.94 | 0.91 |
| box46x46x70 | topple | 2 | 3.3 | 8 | 0.32 | 0.92 [0.88, 0.95] | 0.95 | 0.89 |
| box46x46x70 | topple | 5 | 5.0 | 8 | 0.31 | 0.90 [0.86, 0.94] | 0.92 | 0.88 |
| box46x46x70 | topple | 10 | 8.0 | 8 | 0.31 | 0.86 [0.82, 0.89] | 0.88 | 0.83 |
| box46x46x70 | topple | 20 | 11.9 | 8 | 0.33 | 0.81 [0.76, 0.85] | 0.84 | 0.77 |
| box46x46x70 | topple | 40 | 18.5 | 8 | 0.33 | 0.71 [0.66, 0.76] | 0.78 | 0.62 |

## 2. Where the information is: decision time after the robot-known closing instant (fresh layouts)

Train on seed-1 layouts, test on seed-2 layouts, same engine, v17b, all four upright objects. Decision at t_close + τ; only decisions before the 3 cm rise count. ROBOT = Step 32A features (own camera shape + proprioception). PRIVILEGED = offline simulator state (object tilt and motion, hand–object geometry, contact flags, finger angles): a reference for what is knowable, never usable by the robot. CEILING = replicate ceiling of part 1 pooled over objects (valid only before runs diverge, i.e. about first contact). AUC pairs are logistic / small MLP.

| engine | label | τ s | n | positives | ROBOT AUC (lin / MLP) | PRIVILEGED AUC (lin / MLP) | ROBOT+PRIV AUC (lin) | pooled replicate ceiling |
|---|---|---|---|---|---|---|---|---|
| mj | topple | 0.0 | 758 | 297 | 0.63 / 0.59 | 0.63 / 0.69 | 0.60 | 0.94 |
| mj | topple | 0.1 | 758 | 297 | 0.62 / 0.58 | 0.74 / 0.77 | 0.73 | 0.94 |
| mj | topple | 0.2 | 758 | 297 | 0.63 / 0.64 | 0.83 / 0.85 | 0.80 | 0.94 |
| mj | topple | 0.3 | 744 | 297 | 0.72 / 0.71 | 0.90 / 0.86 | 0.88 | 0.94 |
| mj | topple | 0.4 | 579 | 280 | 0.83 / 0.82 | 0.94 / 0.94 | 0.94 | 0.94 |
| mj | topple | 0.6 | 305 | 229 | 0.83 / 0.82 | 0.95 / 0.91 | 0.95 | 0.94 |
| mj | not kept | 0.0 | 758 | 384 | 0.59 / 0.60 | 0.60 / 0.63 | 0.63 | 0.89 |
| mj | not kept | 0.1 | 758 | 384 | 0.61 / 0.61 | 0.61 / 0.64 | 0.63 | 0.89 |
| mj | not kept | 0.2 | 758 | 384 | 0.58 / 0.55 | 0.62 / 0.64 | 0.61 | 0.89 |
| mj | not kept | 0.3 | 744 | 382 | 0.65 / 0.65 | 0.66 / 0.68 | 0.67 | 0.89 |
| mj | not kept | 0.4 | 579 | 340 | 0.67 / 0.64 | 0.71 / 0.70 | 0.70 | 0.89 |
| mj | not kept | 0.6 | 305 | 232 | 0.80 / 0.70 | 0.71 / 0.71 | 0.78 | 0.89 |
| is | topple | 0.0 | 758 | 310 | 0.74 / 0.77 | 0.71 / 0.69 | 0.80 | 0.95 |
| is | topple | 0.1 | 757 | 309 | 0.71 / 0.73 | 0.79 / 0.80 | 0.80 | 0.95 |
| is | topple | 0.2 | 757 | 309 | 0.74 / 0.77 | 0.88 / 0.89 | 0.88 | 0.95 |
| is | topple | 0.3 | 718 | 306 | 0.83 / 0.85 | 0.93 / 0.93 | 0.93 | 0.95 |
| is | topple | 0.4 | 525 | 293 | 0.89 / 0.90 | 0.96 / 0.95 | 0.94 | 0.95 |
| is | topple | 0.6 | 323 | 271 | 0.83 / 0.76 | 0.95 / 0.91 | 0.94 | 0.95 |
| is | not kept | 0.0 | 758 | 334 | 0.63 / 0.65 | 0.60 / 0.63 | 0.66 | 0.84 |
| is | not kept | 0.1 | 757 | 334 | 0.66 / 0.66 | 0.66 / 0.65 | 0.68 | 0.84 |
| is | not kept | 0.2 | 757 | 334 | 0.63 / 0.65 | 0.72 / 0.73 | 0.71 | 0.84 |
| is | not kept | 0.3 | 718 | 331 | 0.67 / 0.68 | 0.75 / 0.75 | 0.74 | 0.84 |
| is | not kept | 0.4 | 525 | 290 | 0.72 / 0.65 | 0.74 / 0.74 | 0.75 | 0.84 |
| is | not kept | 0.6 | 323 | 241 | 0.54 / 0.55 | 0.57 / 0.58 | 0.57 | 0.84 |

## 3. MuJoCo vs Isaac on matched starts: how much of the gap is randomness?

Per layout e: outcome rate p_mj(e), p_is(e) over the replicates. Run-pair disagreement = chance that two runs of the same layout end differently (within-engine pairs use distinct runs). If the engines were identical up to noise, MuJoCo–Isaac disagreement would equal the mean of the two within-engine rates; the excess is exactly mean_e (p_mj − p_is)², split below into a global rate shift and a layout-specific part (noise-corrected). 'Cross AUC' scores every Isaac run by p_mj of its layout (no Isaac data used); compare with the Isaac leave-one-out ceiling. Disattenuated r = correlation of p_mj and p_is corrected for replicate noise (split-half reliability).

| policy | object | outcome | R mj / is | base mj / is | disagree mj-mj | is-is | mj-is | excess | of which global shift | layout-specific (noise-corr.) | Isaac ceiling | cross AUC (p_mj → is) | r | disattenuated r | arrival difference mj–is (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v17b | cyl46x70 | kept | 10 / 10 | 0.18 / 0.31 | 0.210 | 0.270 | 0.353 | +0.113 | 0.017 | +0.096 | 0.81 | 0.58 | 0.19 | 0.23 | 24.4 |
| v17b | cyl46x70 | lifted | 10 / 10 | 0.68 / 0.70 | 0.310 | 0.298 | 0.408 | +0.104 | 0.000 | +0.104 | 0.80 | 0.55 | 0.14 | 0.18 | 24.4 |
| v17b | cyl46x70 | topple | 10 / 10 | 0.64 / 0.62 | 0.212 | 0.149 | 0.396 | +0.215 | 0.000 | +0.215 | 0.95 | 0.63 | 0.23 | 0.24 | 24.4 |
| v17b | cyl46x58 | kept | 10 / 10 | 0.12 / 0.32 | 0.182 | 0.335 | 0.355 | +0.096 | 0.040 | +0.057 | 0.71 | 0.52 | 0.06 | 0.10 | 22.4 |
| v17b | cyl46x58 | lifted | 10 / 10 | 0.74 / 0.69 | 0.316 | 0.349 | 0.408 | +0.076 | 0.002 | +0.073 | 0.71 | 0.51 | 0.00 | 0.00 | 22.4 |
| v17b | cyl46x58 | topple | 10 / 10 | 0.72 / 0.72 | 0.205 | 0.197 | 0.324 | +0.123 | 0.000 | +0.123 | 0.90 | 0.65 | 0.35 | 0.38 | 22.4 |
| v17b | cyl54x58 | kept | 10 / 10 | 0.57 / 0.60 | 0.273 | 0.289 | 0.467 | +0.186 | 0.001 | +0.185 | 0.84 | 0.53 | 0.08 | 0.09 | 23.2 |
| v17b | cyl54x58 | lifted | 10 / 10 | 0.88 / 0.85 | 0.140 | 0.153 | 0.223 | +0.076 | 0.001 | +0.075 | 0.88 | 0.50 | 0.10 | 0.12 | 23.2 |
| v17b | cyl54x58 | topple | 10 / 10 | 0.25 / 0.37 | 0.150 | 0.157 | 0.437 | +0.283 | 0.012 | +0.271 | 0.94 | 0.47 | -0.01 | -0.01 | 23.2 |
| v17b | box46x46x70 | kept | 10 / 10 | 0.79 / 0.69 | 0.214 | 0.266 | 0.351 | +0.111 | 0.009 | +0.103 | 0.82 | 0.59 | 0.24 | 0.28 | 23.8 |
| v17b | box46x46x70 | lifted | 10 / 10 | 0.92 / 0.92 | 0.081 | 0.072 | 0.131 | +0.055 | 0.000 | +0.055 | 0.93 | 0.67 | 0.22 | 0.25 | 23.8 |
| v17b | box46x46x70 | topple | 10 / 10 | 0.35 / 0.25 | 0.081 | 0.078 | 0.376 | +0.297 | 0.010 | +0.287 | 0.96 | 0.59 | 0.14 | 0.14 | 23.8 |
| v19c | cyl46x70 | kept | 10 / 10 | 0.22 / 0.29 | 0.244 | 0.280 | 0.325 | +0.063 | 0.005 | +0.058 | 0.80 | 0.65 | 0.42 | 0.52 | 17.9 |
| v19c | cyl46x70 | lifted | 10 / 10 | 0.74 / 0.70 | 0.264 | 0.279 | 0.378 | +0.107 | 0.002 | +0.105 | 0.82 | 0.57 | 0.18 | 0.21 | 17.9 |
| v19c | cyl46x70 | topple | 10 / 10 | 0.54 / 0.64 | 0.210 | 0.156 | 0.403 | +0.219 | 0.010 | +0.209 | 0.94 | 0.63 | 0.28 | 0.29 | 17.9 |
| v19c | cyl46x58 | kept | 10 / 10 | 0.15 / 0.32 | 0.214 | 0.341 | 0.360 | +0.082 | 0.028 | +0.054 | 0.73 | 0.54 | 0.14 | 0.21 | 17.1 |
| v19c | cyl46x58 | lifted | 10 / 10 | 0.77 / 0.68 | 0.281 | 0.331 | 0.407 | +0.101 | 0.008 | +0.093 | 0.76 | 0.49 | -0.05 | -0.07 | 17.1 |
| v19c | cyl46x58 | topple | 10 / 10 | 0.67 / 0.74 | 0.211 | 0.177 | 0.356 | +0.162 | 0.006 | +0.156 | 0.91 | 0.61 | 0.26 | 0.29 | 17.1 |

## 4. Robot-side monitor across engines, with label-free re-standardisation

Probe on ROBOT features (S+P) trained on source-engine layouts of one seed; threshold at 10% false alarms on the source's kept grasps. Tested on target-engine layouts of the other seed (both directions of the seed split). 'restd' = at test time each feature is standardised with the mean/std of UNLABELED target-engine robot data (target runs of the training seed; no target outcome used). 'within' = trained and thresholded in the target engine (reference). False-alarm rate is on kept grasps of the target test set (goal 10%).

| source → target | label | τ s | within AUC | within FA | transfer AUC | transfer FA | caught | restd AUC | restd FA | caught |
|---|---|---|---|---|---|---|---|---|---|---|
| mj → is (s1→s2) | topple | 0.2 | 0.74 | 0.17 | 0.59 | 0.19 | 101 | 0.59 | 0.08 | 46 |
| mj → is (s1→s2) | topple | 0.4 | 0.89 | 0.09 | 0.74 | 0.30 | 177 | 0.79 | 0.10 | 117 |
| mj → is (s1→s2) | not kept | 0.2 | 0.63 | 0.18 | 0.55 | 0.11 | 79 | 0.54 | 0.14 | 79 |
| mj → is (s1→s2) | not kept | 0.4 | 0.72 | 0.17 | 0.65 | 0.35 | 167 | 0.66 | 0.24 | 137 |
| is → mj (s1→s2) | topple | 0.2 | 0.63 | 0.16 | 0.63 | 0.18 | 100 | 0.64 | 0.18 | 112 |
| is → mj (s1→s2) | topple | 0.4 | 0.83 | 0.15 | 0.60 | 0.32 | 119 | 0.75 | 0.10 | 78 |
| is → mj (s1→s2) | not kept | 0.2 | 0.58 | 0.20 | 0.58 | 0.21 | 122 | 0.59 | 0.16 | 109 |
| is → mj (s1→s2) | not kept | 0.4 | 0.67 | 0.22 | 0.57 | 0.30 | 139 | 0.61 | 0.18 | 107 |
| mj → is (s2→s1) | topple | 0.2 | 0.69 | 0.10 | 0.64 | 0.10 | 66 | 0.65 | 0.08 | 61 |
| mj → is (s2→s1) | topple | 0.4 | 0.87 | 0.12 | 0.82 | 0.24 | 163 | 0.83 | 0.08 | 76 |
| mj → is (s2→s1) | not kept | 0.2 | 0.64 | 0.13 | 0.59 | 0.26 | 127 | 0.59 | 0.15 | 81 |
| mj → is (s2→s1) | not kept | 0.4 | 0.73 | 0.14 | 0.58 | 0.25 | 115 | 0.60 | 0.19 | 102 |
| is → mj (s2→s1) | topple | 0.2 | 0.62 | 0.10 | 0.56 | 0.11 | 52 | 0.57 | 0.14 | 67 |
| is → mj (s2→s1) | topple | 0.4 | 0.78 | 0.10 | 0.73 | 0.09 | 64 | 0.74 | 0.10 | 58 |
| is → mj (s2→s1) | not kept | 0.2 | 0.60 | 0.21 | 0.55 | 0.12 | 63 | 0.57 | 0.17 | 113 |
| is → mj (s2→s1) | not kept | 0.4 | 0.69 | 0.16 | 0.65 | 0.25 | 147 | 0.66 | 0.18 | 116 |

Files: output/vla/q31b2/runs/is_v17b_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/is_v17b_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/is_v17b_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/is_v17b_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/is_v19c_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/is_v19c_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/is_v19c_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/is_v19c_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/mj_v17b_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/mj_v17b_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/mj_v17b_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/mj_v17b_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/mj_v19c_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/mj_v19c_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/mj_v19c_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/mj_v19c_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/rep/is_v17b_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/rep/is_v17b_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/rep/is_v17b_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/rep/is_v17b_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v17b_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v17b_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v17b_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v17b_cyl54x58_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v19c_box46x46x70_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v19c_cyl46x58_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v19c_cyl46x70_s1_trace.npz, output/vla/q31b2/runs/rep/mj_v19c_cyl54x58_s1_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r1_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r2_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r3_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r4_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r5_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r6_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r7_trace.npz, output/vla/q32a/reps/mj_v17b_box46x46x70_s1_r8_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r1_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r2_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r3_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r4_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r5_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r6_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r7_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x58_s1_r8_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r1_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r2_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r3_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r4_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r5_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r6_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r7_trace.npz, output/vla/q32a/reps/mj_v17b_cyl46x70_s1_r8_trace.npz, output/vla/q32a/reps/mj_v17b_cyl54x58_s1_r1_trace.npz, output/vla/q32a/reps/mj_v17b_cyl54x58_s1_r2_trac