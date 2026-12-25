# Step 43 screen: stable finish, seeds 24-26, 1,536 episodes per cell

| policy | engine | stable % | minus v17b, pp | falls % | stable and 10 mm clear % | cyl46x70 | cyl46x58 | cyl54x58 | box46x46x70 |
|---|---|---|---|---|---|---|---|---|---|
| v17b | MuJoCo | 37.2 |  | 1.0 | 14.2 | 19.8 | 8.9 | 48.2 | 72.1 |
| v17b | Isaac | 44.8 |  | 1.8 | 13.5 | 28.6 | 22.7 | 54.7 | 73.2 |
| v19c | MuJoCo | 41.2 | +4.0 [+1.5, +6.5] | 0.6 | 15.6 | 27.9 | 11.5 | 51.0 | 74.5 |
| v19c | Isaac | 46.9 | +2.1 [-0.9, +5.1] | 1.9 | 15.5 | 28.6 | 24.2 | 56.8 | 77.9 |
| v20a | MuJoCo | 40.6 | +3.3 [+0.5, +6.2] | 0.6 | 17.5 | 22.1 | 10.2 | 52.9 | 77.1 |
| v20a | Isaac | 44.1 | -0.7 [-3.8, +2.5] | 1.0 | 13.9 | 24.0 | 24.2 | 56.0 | 72.4 |
| v20b | MuJoCo | 42.8 | +5.6 [+2.8, +8.4] | 1.2 | 14.9 | 25.3 | 13.0 | 59.6 | 73.4 |
| v20b | Isaac | 41.1 | -3.6 [-6.8, -0.6] | 4.6 | 14.5 | 19.3 | 16.7 | 59.4 | 69.3 |

v20a MuJoCo: stable +3.3 pp (lower +0.5; bar +10), block +4.9 (>= -3), falls -0.5 (<= +2)
v20a Isaac: stable -0.7 pp (lower -3.8; bar +10), block -0.8 (>= -3), falls -0.8 (<= +2)

v20b MuJoCo: stable +5.6 pp (lower +2.8; bar +10), block +1.3 (>= -3), falls +0.1 (<= +2)
v20b Isaac: stable -3.6 pp (lower -6.8; bar +10), block -3.9 (>= -3), falls +2.9 (<= +2)

V20b - V20a (what seeing the shape adds), MuJoCo: +2.3 [-0.7, +5.2] pp
V20b - V20a (what seeing the shape adds), Isaac: -3.0 [-6.1, +0.1] pp

Registered verdict: passed {'v20a': False, 'v20b': False}; adopt neither (stop)
