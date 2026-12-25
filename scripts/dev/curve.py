"""Learning curve from a training console log.

  python3 scripts/dev/curve.py logs/console/switch_v1.log [--every 100] [--keys turn,turned_at_end]
"""

from __future__ import annotations

import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--every", type=int, default=100)
ap.add_argument("--keys", default="Mean reward,Mean action std,robot_fell,reach,turn,push_depth,pressed,at_goal,success,"
                "turned_at_end,pressed_at_end,success_at_end,Iteration time")
a = ap.parse_args()
keys = a.keys.split(",")
rows: dict[int, dict] = {}
it = None
for line in open(a.log, errors="replace"):
  line = re.sub(r"\x1b\[[0-9;]*m", "", line).split("localhost.0:")[-1]
  m = re.search(r"Learning iteration (\d+)/", line)
  if m:
    it = int(m.group(1))
    rows[it] = {}
  elif it is not None and ":" in line:
    k, v = line.split(":", 1)
    rows[it][k.strip().split("/")[-1]] = v.strip()
full = [i for i in sorted(rows) if "robot_fell" in rows[i]]
show = [i for i in full if i % a.every == 0]
if full and full[-1] not in show:
  show.append(full[-1])
for i in show:
  print(i, "|", " ".join(f"{k.replace('Mean ', '').replace(' ', '_')}={rows[i][k]}" for k in keys if k in rows[i]))
