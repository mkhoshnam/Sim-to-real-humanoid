---
name: videos-in-output-folder
description: All pick-place videos go in <project>/output/video; at each real improvement record one in MuJoCo AND one in Isaac
metadata:
  type: feedback
---

Put every rendered video (training stages, evaluations) in `~/Mohammad/pick_place/output/video/`, named
`<run>_it<N>_envK.mp4`. Don't bury them in the log folders. Set on 2026-12-04.

**Why:** the user found videos inside `logs/rsl_rl/.../eval/` too hard to find.
**How to apply:** `scripts/eval.py` writes there by default; when reporting, give links into that folder. See [[keep-notes-prune-junk]].

**Milestones in both simulators (2026-12-05):** at every *real* improvement (a measured gain, not every checkpoint)
record a video in MuJoCo (`scripts/eval.py --video`) and in Isaac (`scripts/isaac/run_policy.py --video`), both into
`output/video/`.
