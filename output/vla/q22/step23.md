| Method | Both kept | Both strict | Both first lifts correct | First estimate correct | Kept | Wrong first lift | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| size_learned | 51/128 | 46 | 63 | 208/256 | 158/256 (61.7%) | 45 | 5 |
| size_largest | 0/128 | 0 | 1 | 129/256 | 100/256 (39.1%) | 118 | 5 |
| size_round | 29/128 | 27 | 37 | 147/256 | 112/256 (43.8%) | 101 | 5 |
| size_static | 3/128 | 3 | 59 | 208/256 | 38/256 (14.8%) | 47 | 1 |
| size_v7 | 8/128 | 8 | 20 | — | 95/256 (37.1%) | 83 | 3 |
| color_learned | 58/64 | 58 | 60 | 125/128 | 122/128 (95.3%) | 0 | 2 |
| color_hue | 58/64 | 56 | 62 | 125/128 | 122/128 (95.3%) | 0 | 2 |
| place_learned | 51/64 | 51 | 60 | 128/128 | 114/128 (89.1%) | 0 | 3 |
| place_hue | 47/64 | 47 | 57 | 128/128 | 111/128 (86.7%) | 0 | 6 |

- Learned both-kept counts out of 32 per seed 10200 → 14, 10201 → 6, 10202 → 17, 10203 → 14.
- size_learned vs size_round on keeping both instructions +17.2 pp (layout bootstrap 95% interval +8.6 to +25.8), 28 wins / 6 losses, exact p = 0.0001951.
- size_learned vs size_largest on keeping both instructions +39.8 pp (layout bootstrap 95% interval +31.2 to +48.4), 51 wins / 0 losses, exact p = 8.882e-16.
- size_learned vs size_static on keeping both instructions +37.5 pp (layout bootstrap 95% interval +28.9 to +46.1), 48 wins / 0 losses, exact p = 7.105e-15.
- size_learned vs size_v7 on keeping both instructions +33.6 pp (layout bootstrap 95% interval +24.2 to +42.2), 46 wins / 3 losses, exact p = 6.981e-11.
- color_learned vs color_hue on keeping both instructions +0.0 pp (layout bootstrap 95% interval -9.4 to +7.8), 4 wins / 4 losses, exact p = 1.
- place_learned vs place_hue on keeping both instructions +6.2 pp (layout bootstrap 95% interval -6.2 to +18.8), 11 wins / 7 losses, exact p = 0.4807.

Fixed single-candidate filter diagnostic on the noisy size-matched set. These are hypothetical omissions from recorded trials.

```text
size_learned
1 candidates 94 kept 36 wrong lift 42 initial correct 47 scoring only, nearest side Counter({'positive y': 94})
2 candidates 162 kept 122 wrong lift 3 initial correct 161 scoring only, nearest side Counter({'positive y': 82, 'negative y': 80})
post-hoc single candidate agreement filter, threshold / attempts / kept / wrong first lift
0.0 256 158 45
0.5 209 158 3
0.75 209 158 3
0.9 208 158 3
1.0 162 122 3
```

- Primary comparison against circularity passed. No change to deployment status.
