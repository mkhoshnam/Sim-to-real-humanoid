# Deployment candidate: v17b model_5400 (2026-12-12)
Lead candidate for the real cube task (v15 = frozen reference, NOTES 2h). Copies only; the source run is
logs/rsl_rl/g1_pick_place/2026-12-11_21-42-35_v17b_real (model_5400.pt, export/).
- policy.onnx: obs [1, 63] -> actions [1, 10]; normaliser inside. Actor inputs = real sensors only (DESIGN.md table).
- deploy_spec.json: full runtime contract (observation layout, joint orders, PD gains, action scales, speed limits,
  hand synergy, camera, perception, timing).
- safety_cfg.json: runtime safety monitor (src/g1pp/safety.py) calibrated for this policy in MuJoCo (256 envs, s11);
  validated: false trips in successes 2.5%, all falls latched (6 steps lead), table 98%, table-workspace 83%, push 90%,
  camera hold, slap 44% (output/dev/safety_v17b5400/). Simulation only: verify on the robot (protocol section B).
- Sim results (NOTES 2g): MuJoCo pushed 81.5% / static 77.6% (3x128); Isaac push 4 same-session clean 89.1% (end 88.3%),
  noise 71.9% (still placed at the end 66.4%).
- Not yet validated on hardware: camera timing, finger closing/opening, arm tracking, safety thresholds.
