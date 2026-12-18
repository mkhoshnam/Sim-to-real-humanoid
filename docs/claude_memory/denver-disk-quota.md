---
name: denver-disk-quota
description: denver home has a per-user btrfs quota that df does not show; check writable space before big downloads/checkpoints
metadata:
  type: project
---
denver `/raid/home/than` has a per-user btrfs qgroup quota; `df` shows 1.3 TB free but writes fail with "Disk quota exceeded" (os error 122). On 2026-12-12 the GR00T install filled it (only ~2.4 GB writable after clearing the uv cache; cache files share extents with venvs, so deleting caches frees little).

**Why:** a full quota breaks checkpoint saves and any other writes (logs, NOTES via sshfs).
**How to apply:** before downloads, datasets or long training, test with a dd write of the needed size into ~/Mohammad and delete it; keep checkpoints few (save-total-limit); ask the user before deleting anything outside the project. See [[g1-pick-place-setup]].
