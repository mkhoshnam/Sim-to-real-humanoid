# Step 35A: contact-phase features by closing rate (exploratory, not registered)

Medians over episodes with a hand-object contact (4 objects x 3 runs x 128 layouts per cell); closure in rad (norm over the 7 hand joints, relative to the open hand at t = 0); c2l_s = first contact to 3 cm lift.

## MuJoCo

| feature | c07 | base | c13 | o07 | o13 |
|---|---|---|---|---|---|
| cmd_close_0.1 | 0.936 | 1.401 | 1.730 | 1.401 | 1.400 |
| phys_close_0.1 | 0.733 | 1.066 | 1.358 | 1.058 | 1.062 |
| track_err_0.1 | 0.247 | 0.326 | 0.403 | 0.329 | 0.329 |
| cmd_close_0.3 | 1.720 | 2.082 | 2.077 | 2.082 | 2.082 |
| phys_close_0.3 | 1.493 | 1.873 | 1.866 | 1.884 | 1.865 |
| track_err_0.3 | 0.233 | 0.273 | 0.270 | 0.232 | 0.279 |
| slide_cm | 14.738 | 14.268 | 13.211 | 13.756 | 14.061 |
| tilt_c2l_deg | 48.391 | 38.152 | 42.856 | 36.706 | 38.228 |
| c2l_s | 0.540 | 0.420 | 0.400 | 0.400 | 0.400 |
| pinch_h_frac | 0.756 | 0.783 | 0.804 | 0.784 | 0.785 |
| lat_off_cm | 4.355 | 4.726 | 5.266 | 4.818 | 4.861 |
| lifted (%) | 80.8 | 80.8 | 74.7 | 79.4 | 80.2 |
| tip_pre_lift (%) | 72.3 | 61.8 | 64.5 | 62.6 | 62.9 |
| first_thumb (%) | 15.5 | 18.3 | 20.4 | 17.6 | 18.3 |
| contacted episodes | 1533 | 1536 | 1536 | 1536 | 1535 |

## Isaac

| feature | c07 | base | c13 | o07 | o13 |
|---|---|---|---|---|---|
| cmd_close_0.1 | 0.944 | 1.305 | 1.591 | 1.305 | 1.304 |
| phys_close_0.1 | 0.804 | 1.152 | 1.435 | 1.163 | 1.161 |
| track_err_0.1 | 0.107 | 0.151 | 0.218 | 0.152 | 0.153 |
| cmd_close_0.3 | 1.648 | 2.098 | 2.088 | 2.069 | 2.098 |
| phys_close_0.3 | 1.521 | 1.836 | 1.806 | 1.844 | 1.822 |
| track_err_0.3 | 0.139 | 0.206 | 0.199 | 0.171 | 0.200 |
| slide_cm | 12.631 | 12.397 | 11.715 | 12.285 | 12.364 |
| tilt_c2l_deg | 49.473 | 32.483 | 27.766 | 33.197 | 31.888 |
| c2l_s | 0.540 | 0.380 | 0.320 | 0.380 | 0.400 |
| pinch_h_frac | 0.838 | 0.860 | 0.886 | 0.868 | 0.865 |
| lat_off_cm | 2.400 | 2.665 | 2.995 | 2.659 | 2.809 |
| lifted (%) | 71.1 | 79.0 | 81.0 | 77.9 | 79.8 |
| tip_pre_lift (%) | 70.6 | 55.6 | 50.5 | 57.0 | 55.3 |
| first_thumb (%) | 17.7 | 23.4 | 30.8 | 22.4 | 23.4 |
| contacted episodes | 1535 | 1531 | 1528 | 1531 | 1527 |

