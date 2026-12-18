# Candidate: V19c model_6199 (exported 2026-12-17)
Step 30 Phase 3 candidate (NOTES `step30-p3-results`). NOT promoted: v17b `model_5400` (`output/deploy/v17b5400`, frozen)
stays the reference expert until the Isaac comparison and the promotion criteria are met.
Copies only; the source run is logs/rsl_rl/g1_pick_place/2026-12-16_18-44-33_v19c_topple35 (model_6199.pt),
a continuation of v17b 5400 for 800 PPO updates with a training-only topple penalty (−2) at 35% cylinders.
- policy.onnx: obs [1, 63] -> actions [1, 10]; normaliser inside. Same actor inputs as v17b (DESIGN.md table).
- deploy_spec.json: runtime contract. Every runtime field is identical to v17b5400's; the only differences are the
  checkpoint path and documentation-only fields (`perception.train_camera_model` camera extras and `training_world`,
  which the newer export script records for realism runs; no runtime reads them).
- No safety_cfg.json: not calibrated for this policy (the Isaac scene_look benchmark does not use it).
- MuJoCo (v17 world, seeds 1-3, 384 each): standing cylinders 38.5% vs v17b 32.0%, blocks 68.5% vs 62.9%,
  falls 1.6% vs 2.6%. Pusher L4 81.3% vs 79.4%, L0 77.6% vs 80.7% (at end 72.9% vs 73.4%).
