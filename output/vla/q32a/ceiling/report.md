# Step 32A · Outcome randomness after contact: the ceiling for early prediction (MuJoCo, v17b, same starts)

R same-start runs per layout. 'deterministic' = all R runs agree. Ceiling AUC: score each run by the outcome rate of the OTHER R−1 runs of the same layout (leave-one-run-out; an unbiased estimate of what an ideal predictor that decides before the runs diverge can reach). Plug-in = score by the rate over all R runs (optimistic).

| object | outcome | R | layouts | base rate | deterministic layouts | ceiling AUC (leave-one-out) | plug-in AUC | first divergence (median s after first contact) |
|---|---|---|---|---|---|---|---|---|
| cyl46x70 | kept | 10 | 128 | 0.18 | 45/128 | 0.76 | 0.88 | -0.04 |
| cyl46x70 | lifted | 10 | 128 | 0.68 | 34/128 | 0.79 | 0.86 | -0.04 |
| cyl46x70 | toppled | 10 | 128 | 0.81 | 92/128 | 0.95 | 0.98 | -0.04 |
| cyl46x58 | kept | 10 | 128 | 0.12 | 51/128 | 0.66 | 0.84 | -0.08 |
| cyl46x58 | lifted | 10 | 128 | 0.74 | 23/128 | 0.69 | 0.81 | -0.08 |
| cyl46x58 | toppled | 10 | 128 | 0.80 | 71/128 | 0.90 | 0.95 | -0.08 |
| cyl54x58 | kept | 10 | 128 | 0.57 | 37/128 | 0.85 | 0.91 | -0.08 |
| cyl54x58 | lifted | 10 | 128 | 0.88 | 80/128 | 0.86 | 0.93 | -0.08 |
| cyl54x58 | toppled | 10 | 128 | 0.42 | 69/128 | 0.94 | 0.96 | -0.08 |
| box46x46x70 | kept | 10 | 128 | 0.79 | 55/128 | 0.83 | 0.90 | 0.08 |
| box46x46x70 | lifted | 10 | 128 | 0.92 | 100/128 | 0.92 | 0.97 | 0.08 |
| box46x46x70 | toppled | 10 | 128 | 0.53 | 90/128 | 0.97 | 0.99 | 0.08 |