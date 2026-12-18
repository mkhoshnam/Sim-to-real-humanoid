---
name: keep-working-change-copies
description: "User wants autonomous continuous progress with 30-min checks; anything that works is kept untouched and new changes go into copies; don't stop until asked"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-11T23:38:35.828Z
---

User (2026-12-12): "check every half an hour, and continue the plan, but at each step if something was really working keep it and don't change it and just change in a copy of that, never stop until I ask you".

**Why:** earlier work silently changed a working result (v17 code shifted v15 metrics) and the user wants steady progress without losing good states.

**How to apply:** run a 30-min check cron and keep advancing the agreed plan without waiting for approval at each step. When a policy/config/code path is shown to work, freeze it (add to NOTES 2h, never modify) and do further changes on copies (new run dirs, opt-in flags, new task ids). Only stop when the user says so. Extends [[frozen-results-never-touch]].
