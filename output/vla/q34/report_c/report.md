# Step 34C: settled standing start vs the usual start (per-trial cross-engine disagreement)

Excess = cross-engine run-pair disagreement minus mean within-engine disagreement, pp, 95% layout bootstrap. Unsettled uses all available runs (MuJoCo b5 10, Isaac 10); settled uses 3 + 3. The estimator is unbiased in the number of runs; fewer runs only widen the interval.

## cyl46x70

| outcome | unsettled rate MJ / IS | settled rate MJ / IS | unsettled excess | settled excess | settled minus unsettled |
|---|---|---|---|---|---|
| topple | 57.6 / 62.4 | 59.6 / 69.3 | +23.8 [+17.9, +30.1] | +16.8 [+10.9, +23.1] | -7.0 [-15.2, +1.2] |
| kept | 19.9 / 31.2 | 14.6 / 28.1 | +10.3 [+7.0, +13.9] | +11.3 [+5.8, +17.4] | +1.0 [-3.9, +6.1] |
| stable | 21.2 / 26.1 | 17.7 / 26.8 | +9.7 [+6.5, +13.3] | +12.8 [+7.3, +19.1] | +3.1 [-2.2, +8.7] |

## cyl54x58

| outcome | unsettled rate MJ / IS | settled rate MJ / IS | unsettled excess | settled excess | settled minus unsettled |
|---|---|---|---|---|---|
| topple | 24.7 / 36.6 | 30.5 / 38.8 | +27.6 [+21.9, +33.6] | +24.9 [+17.9, +32.3] | -2.7 [-11.5, +6.2] |
| kept | 52.2 / 60.3 | 42.7 / 64.1 | +20.2 [+15.7, +25.2] | +27.4 [+20.0, +34.5] | +7.3 [-0.9, +15.9] |
| stable | 53.6 / 53.4 | 47.4 / 53.9 | +22.9 [+17.9, +28.4] | +23.8 [+17.3, +30.7] | +0.9 [-7.2, +8.0] |

