---
name: local-machine-is-desktop-pc
description: "The machine Claude Code runs on is the user's desktop PC, not a laptop; project folder is an sshfs view of denver"
metadata:
  node_type: memory
  type: user
  originSessionId: 3e7cf504-8ac1-4bc9-a259-c38a1128d3d8
  modified: 2026-12-25T08:49:38.667Z
---

The local machine (host mohammad-MS-7C75) is a desktop PC. The user calls it "pc" and asked whether anything had been put on their "laptop" after Claude wrongly called the PC a laptop.

**Why:** the user wants work to stay on denver and this PC, and the wrong word worried them.

**How to apply:** say "PC". When the local disk fills, shell output is lost; redirect output into a file on the denver mount and Read it, and tell the user before anything is deleted. See [[g1-pick-place-setup]].
