---
name: frozen-results-never-touch
description: "Frozen G1 pick-place runs (v15 model_4799, v13 model_4400, v12, v13_init; since 2026-12-12 also candidates v17b model_5400 + deploy package and GRU model_6199 + distilled GRU) must never be modified/deleted, and their results must stay reproducible with current code"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-11T22:33:31.809Z
---

Frozen (user, 2026-12-11, re-confirmed "keep them intact and never touch them"): v15 `2026-12-11_14-03-05_v15_bodysafe` (`model_4799`, `export/`), `output/dev/safety/safety_cfg_v15.json`, v13 `model_4400` + export, v12 `model_3800` + export, `v13_init`. Added 2026-12-12 (user: "freeze the ones that we know they are the best and not only one, we need some candidate"): v17b `model_5400` (+ its true start `v17_real/model_5000.pt`, `export/`, `output/deploy/v17b5400/`, `output/dev/safety_v17b5400/`), GRU `gru_ft_lr1e-5/model_6199.pt` + `export_6199/`, distilled GRU `gru_distill_v17b/model_5400.pt`. Read-only backup of all of them (+ code, README `docs/CANDIDATES.md`): denver `~/Mohammad/pick_place_backups/2026-12-12_candidates/` and local `/home/mohammad/backups/pick_place/`. Never modify, delete, move, chmod or overwrite them; new work only reads them (resume from them into a new run dir).

**Why:** they are the user's known-good results; a v17 code change once silently lowered v15's reproduced MuJoCo success by 3–5 points (orientation-aware rest height), caught only by a reproduction run.

**How to apply:** any change to shared task code must keep the default (v13–v15) code path identical — put new behaviour behind an opt-in flag. After such changes, re-run the reproduction (`scripts/dev/check_pusher.py` v15 level 4/0 × seeds 1–3, 128 envs; Isaac v15 push 4 clean self-collision ×2) and compare with NOTES 2g; file list + checksums in NOTES 2h. See [[keep-notes-prune-junk]] (never prune frozen runs) and [[g1-pick-place-setup]].
