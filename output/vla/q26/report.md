# Step 26: reproducibility audit (frozen always-act system)

Frozen config: learned selector, look none, noise, matched_size, pair/shape, hand_rate_limit, v17b5400. Seeds 10400-10403 x layouts edge/fixed x 3 repeats on each of 2 GPUs (identical job order). Provenance: output/vla/q26/provenance.json. Times are policy steps x 0.02 s.

## 1. Outcomes (placed and kept, of 64 per run)

| layout | seed | g0r0 | g0r1 | g0r2 | g1r0 | g1r1 | g1r2 | same scenes |
|---|---|---|---|---|---|---|---|---|
| edge | 10400 | 41 | 42 | 45 | 42 | 46 | 46 | True |
| edge | 10401 | 26 | 25 | 31 | 35 | 27 | 24 | True |
| edge | 10402 | 48 | 48 | 48 | 46 | 46 | 45 | True |
| edge | 10403 | 51 | 51 | 52 | 50 | 48 | 52 | True |
| fixed | 10400 | 50 | 49 | 44 | 47 | 50 | 48 | True |
| fixed | 10401 | 28 | 31 | 26 | 32 | 32 | 31 | True |
| fixed | 10402 | 58 | 51 | 56 | 56 | 54 | 54 | True |
| fixed | 10403 | 55 | 53 | 53 | 53 | 49 | 49 | True |
| all | | 357 | 350 | 355 | 361 | 352 | 349 | |

GPU0 total 1062/1536, GPU1 total 1062/1536. Paired (same seed/layout/repeat, env by env): GPU0-only kept 144, GPU1-only kept 144, exact binomial p = 1.

- within-GPU run pairs (48): placed-and-kept differs on 19.8% of episodes (range 9.4%-29.7%); outcome category differs on 27.4%.
- across-GPU run pairs (72): placed-and-kept differs on 19.4% of episodes (range 7.8%-31.2%); outcome category differs on 27.1%.
- Episodes (same scene, 6 runs): always kept 225, never kept 66, mixed 221 of 512.

Detectable effect (paired exact binomial, alpha 0.05, power 0.8) given replicate discordance d = 19.5%:
- n = 256 paired episodes: about 10 percentage points
- n = 512 paired episodes: about 7 percentage points
- n = 1024 paired episodes: about 5 percentage points

## 2. Sensor reproducibility

- within-GPU frame 0 (clean head RGB, before noise): max pixel difference 84 (0-255), pixels differing 42.64%; colour-mask pixel counts equal 2318/3072; cube estimates bit-equal 2180/2799, max difference 414.15 mm.
- within-GPU (48 pairs): frame-0 head RGB identical 0/3072, depth 3072/3072; selector images identical 0/6144; selector decisions differ 12/3072; frames rendered from a bit-identical state: 24937, of which RGB differs 24937, depth differs 10663.
- across-GPU frame 0 (clean head RGB, before noise): max pixel difference 84 (0-255), pixels differing 43.47%; colour-mask pixel counts equal 3483/4608; cube estimates bit-equal 3281/4199, max difference 414.67 mm.
- across-GPU (72 pairs): frame-0 head RGB identical 0/4608, depth 4608/4608; selector images identical 0/9216; selector decisions differ 17/4608; frames rendered from a bit-identical state: 37689, of which RGB differs 37689, depth differs 15568.

## 3. Policy reproducibility (inside the loop)

- within-GPU: env-steps with bit-identical observations 21222, of which the action differs 0; steps with identical CUDA RNG state 28800/28800.
- across-GPU: env-steps with bit-identical observations 32090, of which the action differs 0; steps with identical CUDA RNG state 43200/43200.
- Offline replay (recorded observations -> policy on GPU0, GPU1, CPU): see policy_replay.md.

## 4. Closed loop: first divergence (median over episodes that diverge; count of episodes diverging)

| channel | within-GPU | across-GPU |
|---|---|---|
| q_exact | 0.28 s (3072/3072) | 0.28 s (4608/4608) |
| objw_exact | 0.73 s (3072/3072) | 0.74 s (4608/4608) |
| root_exact | 0.26 s (3072/3072) | 0.26 s (4608/4608) |
| h_rgb | 0.00 s (3072/3072) | 0.00 s (4608/4608) |
| h_depth | 0.12 s (3072/3072) | 0.16 s (4608/4608) |
| obs_exact | 0.08 s (3072/3072) | 0.08 s (4608/4608) |
| act_exact | 0.08 s (3072/3072) | 0.08 s (4608/4608) |
| cmd_exact | 0.26 s (3072/3072) | 0.26 s (4608/4608) |
| q_sig | 0.42 s (3072/3072) | 0.42 s (4608/4608) |
| cmd_sig | 0.42 s (3072/3072) | 0.42 s (4608/4608) |
| act_sig | 0.30 s (3072/3072) | 0.30 s (4608/4608) |
| cube_in_sig | 1.02 s (3072/3072) | 1.02 s (4606/4608) |
| cam_est_sig | 0.96 s (3072/3072) | 0.96 s (4606/4608) |
| objw_sig | 0.94 s (3057/3072) | 0.94 s (4587/4608) |
| gc_sig | 1.22 s (3069/3072) | 1.20 s (4602/4608) |
| carried_flip | 1.22 s (1954/3072) | 1.20 s (2993/4608) |
| locked_flip | never (0/3072) | never (0/4608) |
- within-GPU: physics state diverged while all commands so far were bit-identical in 10/3072 episodes; first observation block to differ: objects 3072, joint_pos 1, joint_vel 1, imu 1.
- across-GPU: physics state diverged while all commands so far were bit-identical in 9/4608 episodes; first observation block to differ: objects 4608.


Significant thresholds: encoders/commands 1 mrad, action 0.01, camera/tracker cube estimate 5 mm, true object 5 mm, gripper command 0.05.

First significant channel (ties counted for each): act_sig 5821, cmd_sig 2664, q_sig 269, cam_est_sig 86, objw_sig 17, gc_sig 4
- Episodes whose outcome differs between the two runs: 1500/1500 diverge significantly, median first at 0.28 s.
- Episodes with the same outcome: 6180/6180 diverge significantly, median first at 0.28 s.

