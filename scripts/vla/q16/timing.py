"""Read-only timing analysis. All timestamps must be in seconds on the same host clock."""
import json, csv, math, sys
from pathlib import Path
from statistics import mean

def latency(path):
    if not path.exists():
        return 'Hardware timing pending. No deployment-host trace was supplied. No robot commands were sent.'
    with path.open() as f:
        rows=list(csv.DictReader(f))
    fields=('capture','arrival','request','reply','would_send')
    assert len(rows)>=100, 'collect at least 100 warm requests'
    stamps=[[float(r[k]) for k in fields] for r in rows]
    assert all(all(math.isfinite(x) for x in t) and sorted(t)==t for t in stamps)
    assert all(t[2]<u[2] for t,u in zip(stamps,stamps[1:]))
    lines=[f'Hardware dry run with {len(rows)} requests. Delivery to actuators remains unmeasured.']
    for i,j in [(0,1),(1,2),(2,3),(3,4),(0,4)]:
        v=sorted(1000*(t[j]-t[i]) for t in stamps)
        lines.append(f"- {fields[i]} to {fields[j]} p50 / p95 / p99 in ms "+
                     ' / '.join(f'{v[math.ceil(q*len(v))-1]:.1f}' for q in (.5,.95,.99)))
    for k in (4,5,6):
        lines.append(f"- {k} ticks exceeded in {100*mean(t[3]-t[2]>k*.04+1e-8 for t in stamps):.1f}% of inference requests.")
    return '\n'.join(lines)

if __name__=='__main__':print(latency(Path(sys.argv[1])))
