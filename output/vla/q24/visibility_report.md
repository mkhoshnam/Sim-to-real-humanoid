## size (Step 23, noise, matched size): 256 episodes from 4 runs
reproduction: candidate count equals the published run in 256/256; same chosen index and frame in 256/256
1 candidates: 94 episodes, kept 36, wrong first lift 42
2 candidates: 162 episodes, kept 122, wrong first lift 3
projection self-check on detected objects: blob centroid vs projected centre median 2.1 px, 95% 21.5 px (n=416); rendered minus projected centre depth median -3.3 cm (n=321; front surface is nearer)
objects not obtained as a separate candidate: 96
  outside the image: 67
  hidden by robot/other: 28
  visible blob rejected by filter: 1
  side of missed objects: {"y<0 (robot's right)": 96}
  right-hand object at x 0.31-0.34 m: candidate 27/62, mean in-view fraction 0.28
  right-hand object at x 0.34-0.38 m: candidate 48/84, mean in-view fraction 0.38
  right-hand object at x 0.38-0.41 m: candidate 43/56, mean in-view fraction 0.63
  right-hand object at x 0.41-0.44 m: candidate 42/54, mean in-view fraction 0.49
  left-hand object: candidate 256/256, mean in-view 1.00
  single-candidate episodes: target missed 47 (kept 0, wrong lift 42); distractor missed 47 (kept 36, wrong lift 0)

## pilot (Step 22, clean): 128 episodes from 2 runs
reproduction: candidate count equals the published run in 128/128; same chosen index and frame in 128/128
1 candidates: 36 episodes, kept 15, wrong first lift 16
2 candidates: 92 episodes, kept 84, wrong first lift 3
projection self-check on detected objects: blob centroid vs projected centre median 1.6 px, 95% 18.8 px (n=220); rendered minus projected centre depth median -3.3 cm (n=174; front surface is nearer)
objects not obtained as a separate candidate: 36
  outside the image: 20
  hidden by robot/other: 16
  side of missed objects: {"y<0 (robot's right)": 36}
  right-hand object at x 0.31-0.34 m: candidate 16/32, mean in-view fraction 0.41
  right-hand object at x 0.34-0.38 m: candidate 22/34, mean in-view fraction 0.57
  right-hand object at x 0.38-0.41 m: candidate 24/32, mean in-view fraction 0.58
  right-hand object at x 0.41-0.44 m: candidate 30/30, mean in-view fraction 0.82
  left-hand object: candidate 128/128, mean in-view 1.00
  single-candidate episodes: target missed 18 (kept 0, wrong lift 16); distractor missed 18 (kept 15, wrong lift 0)
