"""Step 28A dev-smoke summary (seed 10490, not part of any test): outcomes, controller events, displacement."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3] / "output/vla/q28/dev"
for tag in sys.argv[1:]:
  f = R / f"{tag}.json"
  if not f.exists():
    print(tag, "missing"); continue
  j = json.loads(f.read_text()); S = j["summary"]; ep = j["episodes"]; lg = S["look"]
  kept = np.array([e["success"] for e in ep]); both = kept.reshape(-1, 2).all(1)
  pre = np.array([max(e["pre_handoff_disp"][:2]) for e in ep]); obs_ = np.array([max(e["observe_disp"][:2]) for e in ep])
  ev = Counter(e.get("reason") for l in lg for e in l["events"] if e["what"] in ("release", "abstain"))
  g = lambda k: [l[k] for l in lg if l.get(k) is not None]  # noqa: E731
  rf, rm = sum(g("reproj_frames")), sum(g("reproj_miss"))
  fd = np.array(S["timing_audit"]["first_drive"])
  print(f"== {tag}: kept {kept.sum()}/64, both {both.sum()}/32, strict {sum(e['success'] and not e['other_moved'] for e in ep)},"
        f" other moved {sum(e['other_moved'] for e in ep)}, fell {sum(e['fell'] for e in ep)}")
  print(f"   pre-handoff max disp >1cm {np.sum(pre > .01)}, >3cm {np.sum(pre > .03)}; while observing >1cm {np.sum(obs_ > .01)},"
        f" >3cm {np.sum(obs_ > .03)}")
  print(f"   final {dict(Counter(l['final'] for l in lg))}; reasons {dict(ev)}")
  print(f"   pose steps {np.median(g('pose_steps')) if g('pose_steps') else '-'} (n={len(g('pose_steps'))}); turn steps "
        f"{np.median(g('turn_steps')) if g('turn_steps') else '-'}; return steps {np.median(g('return_steps')) if g('return_steps') else '-'}"
        f"; first drive median {np.median(fd[fd >= 0]) if (fd >= 0).any() else '-'}; reproj frames {rf}, misses {rm}")
  print(f"   audit {S['timing_audit_summary']}")
