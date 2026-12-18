"""Diagnostic only. Decisions are recorded before the outcome is scored."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
def cylinder(text):return "cylinder" in text.lower().split()
R=Path(__file__).resolve().parents[3]/'output/vla/q22'
def inspect(tag,seeds):
    data=[]
    for seed in seeds:
        d=json.loads((R/f'{tag}_{seed}.json').read_text())
        s=d['summary']
        for e,c,k in zip(d['episodes'],s['decisions'],s['first_estimate']):
            n=len(c['scores']) if c else 0
            first_ok=k==e['target']
            wrong=e['first_lifted'] not in (-1,e['target'])
            # Hypothetical decision from sensor scores and requested noun only.
            chosen=c['scores'][c['index']] if c else .5
            agreement=chosen if cylinder(e['instruction']) else 1-chosen
            data.append((n,agreement,e['success'],wrong,first_ok,k,e))
    print(tag)
    for count in (0,1,2):
        subset=[x for x in data if x[0]==count]
        if not subset:continue
        side=Counter()
        for _,_,_,_,_,k,e in subset:
            if k is not None:side['positive y' if e['pos'][f'o{k}'][1]>0 else 'negative y']+=1
        print(count,'candidates',len(subset),'kept',sum(x[2] for x in subset),'wrong lift',sum(x[3] for x in subset),
              'initial correct',sum(x[4] for x in subset),'scoring only, nearest side',side)
    print('post-hoc single candidate agreement filter, threshold / attempts / kept / wrong first lift')
    for threshold in (0.,.5,.75,.9,1.):
        keep=[x for x in data if x[0]==2 or (x[0]==1 and x[1]>=threshold)]
        print(threshold,len(keep),sum(x[2] for x in keep),sum(x[3] for x in keep))
if __name__=='__main__':
    inspect('learned',range(9700,9702))
    if all((R/f'size_learned_{s}.json').exists() for s in range(10200,10204)):inspect('size_learned',range(10200,10204))
