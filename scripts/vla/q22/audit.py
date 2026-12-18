"""Recount prior comparisons with dependence-aware sensitivity checks. CPU, read only."""
import json, math
from pathlib import Path
import numpy as np
from collections import Counter
R=Path(__file__).resolve().parents[3]/'output/vla/q16'
def load(key):
    return [e for f in sorted(R.glob(key+'_*.json')) for e in json.loads(f.read_text())['episodes']]
def exact(w,l):
    return min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
def identity(a,b):
    assert all(a[k]==b[k] for k in ('objects','plates','env','pos','target','target_plate','instruction'))
def delta(a,b,metric=lambda x:x['success']):
    assert len(a)==len(b)>0
    for x,y in zip(a,b):identity(x,y)
    return np.array([int(metric(x))-int(metric(y)) for x,y in zip(a,b)])
def show(key,d):
    w,l=int(sum(d==1)),int(sum(d==-1))
    half=1.96*d.std(ddof=1)/math.sqrt(len(d))
    print(key,len(d),w,l,'exact p',round(exact(w,l),5),'delta and approx episode CI pp',
          np.round(np.array([d.mean(),d.mean()-half,d.mean()+half])*100,2).tolist())
def cluster(groups):
    # Sign-flip all instructions of one layout jointly, exact by convolution.
    z=np.array(groups,dtype=int)
    dist=Counter({0:1})
    for k in abs(z[z!=0]):
        tmp=Counter()
        for i,v in dist.items():
            tmp[i+k]+=v
            tmp[i-k]+=v
        dist=tmp
    return sum(v for i,v in dist.items() if abs(i)>=abs(z.sum()))/sum(dist.values())
if __name__=='__main__':
    group=[];strict=[];batches={}
    for t in ('test','thin','object','shape','plate'):
        v7,v8=load('v7'+t),load('v8'+t)
        d=delta(v8,v7)
        s=delta(v8,v7,lambda e:e['success'] and not e['other_moved'])
        show(t,d)
        if t=='test':
            show('main strict',s)
            for tag,rows in [('v7',v7),('v8',v8)]:
                print(tag,'kept with collateral',sum(e['other_moved'] and e['success'] for e in rows))
        group.append(d);strict.append(s)
        domain=t if t in ('test','thin') else 'paired'
        batches[domain]=batches.get(domain,0)+d.reshape(-1,64).sum(1)
    show('pooled',np.concatenate(group))
    show('pooled strict',np.concatenate(strict))
    print('pooled sign-flip p grouping paired rows by scene',
          cluster(np.concatenate([g.reshape(-1,1 if i<2 else 2).sum(1) for i,g in enumerate(group)])))
    print('net wins by seed',batches,'sign-flip p at seed level',cluster(np.concatenate(list(batches.values()))))
    for t in ('object','shape','plate'):
        a,b=load(t),load(t+'Repeat')
        for side in (0,1):
            pairs=list(zip(a[side::2],b[side::2]))
            assert all(x['pos']==y['pos'] and x['objects']==y['objects'] and (x['instruction']==y['instruction'])==(side==0) for x,y in pairs)
            def choice(e):
                return e['first_lifted'] if t!='plate' else e['on_plate_ever'][0] if len(e['on_plate_ever'])==1 else -1
            ch=[(choice(x),choice(y)) for x,y in pairs if min(choice(x),choice(y))>=0]
            print(t,'changed instruction',bool(side),'both observable',len(ch),'changed choice',sum(i!=j for i,j in ch),
                  'both correct /64',sum(choice(x)==x['target_plate' if t=='plate' else 'target'] and
                  choice(y)==y['target_plate' if t=='plate' else 'target'] for x,y in pairs))
    show('clean-noise',delta(load('clean'),[e for f in sorted((R.parent/'step15').glob('v7d2_s*.json')) for e in json.loads(f.read_text())['episodes']]))
    show('lower',delta(load('lower'),load('thin')))
