# Step 35A: selection loss with disjoint selection and evaluation layouts (post hoc)

2000 replicates: resample 128 layouts, split 64/64 at random, pick on one half, score on the other. Loss = target engine's own pick minus the other engine's pick, both scored in the target engine; pp, 95% interval.

| outcome | scope | loss in Isaac when following MuJoCo | loss in MuJoCo when following Isaac | MuJoCo picks (top 3) | Isaac picks (top 3) |
|---|---|---|---|---|---|
| stable | cyl46x70 | +1.4 [-6.3, +9.9] | +5.3 [-5.2, +15.1] | o07 82%, c13 8%, o13 4% | b13 38%, o13 27%, c13 19% |
| stable | cyl46x58 | +7.4 [-4.7, +21.4] | +2.5 [-4.7, +10.4] | o07 43%, c07 20%, base 18% | c13 66%, base 16%, b13 14% |
| stable | cyl54x58 | +7.8 [-5.2, +21.9] | +2.8 [-7.3, +13.5] | o07 57%, c13 16%, o13 14% | b13 55%, c13 29%, o13 14% |
| stable | box46x46x70 | +3.1 [-6.8, +15.6] | +1.3 [-8.3, +12.0] | base 27%, o07 25%, c13 20% | c13 54%, b13 20%, base 17% |
| stable | pooled | +5.9 [-0.7, +11.7] | +4.1 [-1.2, +10.3] | o07 88%, c13 7%, o13 2% | c13 55%, b13 37%, o13 6% |
| kept | cyl46x70 | +3.5 [-5.2, +13.5] | +8.4 [-3.1, +19.3] | o07 90%, o13 4%, base 2% | b13 37%, c13 35%, o13 23% |
| kept | cyl46x58 | +3.3 [-7.3, +19.8] | +1.0 [-7.3, +9.4] | base 50%, o07 15%, o13 10% | c13 53%, base 24%, o13 11% |
| kept | cyl54x58 | +9.0 [-3.1, +21.9] | +6.2 [-5.2, +17.7] | o07 51%, o13 27%, b07 10% | b13 56%, c13 37%, base 4% |
| kept | box46x46x70 | +9.4 [-4.2, +22.9] | +2.5 [-7.3, +12.5] | b07 43%, o07 22%, base 10% | c13 65%, base 25%, b13 7% |
| kept | pooled | +6.8 [+0.0, +16.4] | +4.5 [-1.6, +10.7] | o07 79%, b07 8%, o13 6% | c13 74%, b13 22%, base 2% |
| topple | cyl46x70 | +0.8 [-7.8, +10.9] | +0.1 [-9.9, +10.9] | o07 36%, b13 30%, c13 15% | b13 43%, c13 29%, o07 17% |
| topple | cyl46x58 | +6.2 [-4.2, +16.7] | +6.0 [-5.2, +17.7] | base 43%, o07 38%, b13 11% | c13 55%, b13 34%, o13 7% |
| topple | cyl54x58 | +6.8 [-3.6, +18.2] | +4.6 [-5.2, +14.1] | o13 60%, o07 25%, base 5% | b13 68%, base 21%, c13 9% |
| topple | box46x46x70 | +6.4 [-3.1, +18.2] | +1.8 [-7.8, +12.5] | b07 40%, o07 26%, base 13% | c13 43%, base 42%, b13 12% |
| topple | pooled | +4.5 [-1.6, +11.1] | +2.8 [-3.1, +9.4] | o07 59%, o13 14%, base 14% | b13 61%, c13 34%, base 4% |
