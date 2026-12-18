---
name: vla-auto-advance-steps
description: "VLA track - continue to the next step only if the step improved results (realistically, no sim privilege); otherwise stop, write it all up in NOTES, and draft messages for the user and the reviewer"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-14T06:47:30.830Z
---

User (2026-12-14, replaces the 2026-12-12 "move on by yourself if happy" rule): "at every step if we improve the results and in the correct way of no simulator privilege at all, and only like real robot, you can continue; if we didn't get better, you should stop and don't do anything and add everything in the shared note in detail and also prepare a message here for me and for the reviewer". Hourly checks and a report after each step continue.

**Why:** the user wants progress only on real, honest gains; a failed step needs a human + reviewer decision before more GPU time is spent.
**How to apply:** never chain a next step behind an ungated one. After each step compare with the current best on the same protocol (big test, McNemar). Improved AND all actor inputs real-robot-only ([[no-privileged-obs-rule]]) → report and start the next step. Not improved (equal or worse) → stop: no new runs/training, write the step in detail in NOTES.md (section 2i), and draft two messages in the reply (one for the user, one for the reviewer). tmux re-continues SIGSTOPped panes, so gate chains by design (separate scripts), not by stopping them. Frozen candidates stay untouched ([[frozen-results-never-touch]]); disk quota still applies ([[denver-disk-quota]]).
