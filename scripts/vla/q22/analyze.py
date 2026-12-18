"""Reproduce the shape experiments. Score matched instruction pairs as units."""
from queue22 import R, P, HERE, require, validate, schedule
from audit import exact, identity
from pathlib import Path
import numpy as np
import sys,json,hashlib,os,tempfile

def get(p):
    d=json.loads(p.read_text())
    e=d['episodes'];s=d['summary']
    assert len(e)==64 and [r['env'] for r in e]==list(range(64)) and all(r['layout_ok'] for r in e)
    assert round(64*s['success_at_end'])==sum(r['success'] for r in e)
    assert s['pair']
    for a,b in zip(e[::2],e[1::2]):
        assert a['pos']==b['pos'] and a['objects']==b['objects'] and a['plates']==b['plates']
        assert a['instruction']!=b['instruction']
    return s,e

def metrics(e):
    def both(key):
        return np.array([int(key(x) and key(y)) for x,y in zip(e[::2],e[1::2])])
    return both(lambda x:x['success']),both(lambda x:x['success'] and not x['other_moved']),both(lambda x:x['first_lifted']==x['target'])

def row(name,e,initial):
    pair,strict,lift=metrics(e)
    success=sum(x['success'] for x in e)
    wrong=sum(x['first_lifted'] not in (-1,x['target']) for x in e)
    falls=sum(x['fell'] for x in e)
    return (f"| {name} | {sum(pair)}/{len(pair)} | {sum(strict)} | {sum(lift)} | {initial} | "
            f"{success}/{len(e)} ({100*success/len(e):.1f}%) | {wrong} | {falls} |")

def compare(name,ref,a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):identity(x,y)
    v=metrics(a)[0]-metrics(b)[0]
    w,l=int(sum(v>0)),int(sum(v<0))
    p=exact(w,l)
    boot=np.random.default_rng(22).choice(v,size=(20000,len(v))).mean(1)
    lo,hi=np.percentile(boot*100,[2.5,97.5])
    return (f"- {name} vs {ref} on keeping both instructions {v.mean()*100:+.1f} pp "
            f"(layout bootstrap 95% interval {lo:+.1f} to {hi:+.1f}), {w} wins / {l} losses, exact p = {p:.4g}."),p

def report(stage,publish):
    files=[];groups={};first={};counts={}
    if stage=='22':
        for name in ('learned','v7'):
            rows=[]
            for seed in (9700,9701):
                f=R/f'learned_{seed}.json' if name=='learned' else R.parent/f'q16/v7shape_{seed}.json'
                files.append(f);s,e=get(f)
                assert s['seed']==seed and not s['noise'] and s['challenge']=='shape'
                if name=='learned':
                    assert s['selection']=='learned' and not s['matched_size']
                    first.setdefault(name,[]).extend(s['first_estimate'])
                    counts[seed]=sum(metrics(e)[0])
                rows+=e
            groups[name]=rows
        tests=[('learned','v7')]
    else:
        jobs=json.loads((R/'holdout.json').read_text())
        assert jobs==schedule()
        files+=[R/'holdout.json']
        for job in jobs:
            tag=job['tag'];name=tag.rsplit('_',1)[0]
            assert json.loads((R/(tag+'.ok')).read_text())==job
            validate(job)
            f=R/(tag+'.json');files.append(f)
            s,e=get(f)
            if name.startswith('size_'):
                for x in e:
                    o,u=x['objects']
                    if o['kind']=='cylinder':o,u=u,o
                    assert o['colour']==u['colour'] and o['kind']=='block' and u['kind']=='cylinder'
                    assert o['dims']==[2*u['dims'][0]]*2+[u['dims'][1]]
                if name=='size_learned':counts[job['seed']]=sum(metrics(e)[0])
            if job['selection']!='v7':first.setdefault(name,[]).extend(s['first_estimate'])
            groups.setdefault(name,[]).extend(e)
        tests=[('size_learned','size_'+r) for r in ('round','largest','static','v7')]+[(g+'_learned',g+'_hue') for g in ('color','place')]
    lines=['| Method | Both kept | Both strict | Both first lifts correct | First estimate correct | Kept | Wrong first lift | Falls |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,e in groups.items():
        initial='—'
        if name in first:
            initial=f"{sum(k==x['target'] for k,x in zip(first[name],e))}/{len(e)}"
        lines.append(row(name,e,initial))
    lines+=['',f"- Learned both-kept counts out of 32 per seed {', '.join(str(k)+' → '+str(v) for k,v in counts.items())}."]
    for name,ref in tests:
        line,p=compare(name,ref,groups[name],groups[ref])
        lines.append(line)
    if stage=='23':
        from visibility import inspect
        import contextlib,io
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            inspect('size_learned',range(10200,10204))
        lines+=['','Fixed single-candidate filter diagnostic on the noisy size-matched set. These are hypothetical omissions from recorded trials.','', '```text',buf.getvalue().strip(),'```','']
        a,b=groups['size_learned'],groups['size_round']
        ok=compare('','',a,b)[1]<.05 and sum(metrics(a)[0])>sum(metrics(b)[0])
        lines.append('- Primary comparison against circularity '+('passed.' if ok else 'did not pass.')+' No change to deployment status.')
    result='\n'.join(lines)
    print(result)
    if publish:
        files.extend([R/'shape.pt',R/'validation.json',R/'train.log',*sorted(HERE.glob('*.py'))])
        (R/f'step{stage}.sha256').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n' for f in files))
        (R/f'step{stage}.md').write_text(result+'\n')
        p=P/'NOTES.md'
        s=p.read_text()
        start=f'<!-- Q22_{stage} -->';end=f'<!-- END_Q22_{stage} -->'
        assert s.count(start)==s.count(end)==1
        updated=s.split(start)[0]+start+'\n\n'+result+'\n\n'+end+s.split(end)[1]
        with tempfile.NamedTemporaryFile(mode='w',dir=P,delete=False) as out:out.write(updated)
        tmp=Path(out.name);tmp.chmod(p.stat().st_mode & 0o777)
        if p.read_text()!=s:
            tmp.unlink()
            raise RuntimeError('concurrent note update, report saved on disk')
        tmp.replace(p)

if __name__=='__main__':report(sys.argv[1],'--publish' in sys.argv)
