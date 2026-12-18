---
name: keep-notes-prune-junk
description: "User wants a running NOTES.md for later sessions and wants useless runs/files deleted, not kept"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-04T11:07:19.973Z
---

From 2026-12-04, keep `NOTES.md` in the project root (`~/Mohammad/pick_place`) up to date with status, runs, lessons and
tools, for later sessions. Delete bad training runs and obsolete scripts or files instead of keeping them. The user
said: "if V1 is bad, just remove it, consider to don't keep something which is not useful for us".

**Why:** later sessions need the context, and clutter wastes their time and disk.
**How to apply:** after each meaningful step, update NOTES.md (Status, Runs table, Lessons). When a run is superseded
or broken, record the one-line lesson and then `rm` its logs. See [[g1-pick-place-setup]].
