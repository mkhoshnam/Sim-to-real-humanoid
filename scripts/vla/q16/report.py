"""Recompute from immutable batch JSON. Without --publish this is a read-only audit."""
import sys, math, json, os, hashlib, tempfile
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean
from runner import P,R,HERE,T,validate,require,V
from stages import write_once,plan

def why(e):
    if e['success']:return 'kept'
    if e['placed_ever']:return 'lost'
    if e['fell']:return 'fall'
    if e['first_lifted'] not in (-1,e['target']):return 'wrong'
    if e['lifted']:return 'unplaced'
    return 'unlifted' if e['reached'] else 'unreached'

def strict(e):return e['success'] and not e['other_moved']

def same(x,y):
    return all(x[k]==y[k] for k in ('objects','plates','pos','target','target_plate','env','instruction'))

def compare(a,b,metric=lambda e:e['success']):
    require(len(a)==len(b) and all(same(x,y) for x,y in zip(a,b)),'unmatched comparison')
    w=sum(metric(x) and not metric(y) for x,y in zip(a,b))
    l=sum(metric(y) and not metric(x) for x,y in zip(a,b))
    n=w+l
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
    return w,l,p

def pair(eps):
    both=decisions=0
    for a,b in zip(eps[::2],eps[1::2]):
        require(all(a[k]==b[k] for k in ('objects','plates','pos')),'pair mismatch')
        both+=a['success'] and b['success']
        decisions+=all(x['first_lifted']==x['target'] if a['pair']['swap']=='object' else
                       x['target_plate'] in x['on_plate_ever'] for x in (a,b))
    return f'{both}/{len(eps)//2} kept both, {decisions} chose both'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def report(stage,publish):
    lines=[]
    add=lines.append
    files=[T]
    if stage=='20':
        trained=json.loads((R/'trained.json').read_text())
        ds=json.loads((R/'dataset.json').read_text())
        add('v8 exported after 3,000 updates with configuration '+trained['selected']+
            f". Verified shard size totals {trained['bytes']:,} bytes. Checksums are in `v8.sha256`.")
        add(f"Training set contains {ds['episodes']:,} episodes and {ds['frames']:,} frames. New clips by source {ds['added']}. Valid new starts {ds['windows']}. Expected sampling shares {ds['expected_share']}.")
        files.extend(R/f for f in ('trained.json','dataset.json','v8.sha256','gr00t.patch','train.log','stats.log'))
    else:
        grouped=defaultdict(list)
        meta=defaultdict(list)
        recorded=Counter()
        for part in (['relay','18'] if stage=='18' else [stage]):
            path=R/f'jobs{part}.json'
            files.append(path)
            jobs=json.loads(path.read_text())
            if part!='16':
                require(jobs==plan(part,json.loads((R/'choice.json').read_text())['selected']),'unexpected plan')
            else:require(len(jobs)==36,'incomplete plan')
            for job in jobs:
                tag=job['tag']
                name=tag.rsplit('_',1)[0]
                require(json.loads((R/(tag+'.ok')).read_text())==job,tag)
                d=validate(job)
                s=d['summary']
                eps=d['episodes']
                counts=Counter(map(why,eps))
                reasons=s['outcome']['never_placed_by']
                for key,source in zip(('fall','wrong','unplaced','unlifted','unreached'),
                                      ('fell','lifted_wrong_object_first','lifted_not_placed','reached_not_lifted','not_reached')):
                    require(counts[key]==round(64*reasons[source]),tag+' '+key)
                require(sum(map(strict,eps))==round(64*s['clean_success']),tag+' strict')
                if s['pair']:
                    for a,b in zip(eps[::2],eps[1::2]):
                        require((a['instruction']==b['instruction'])==s['repeat'],tag)
                if job.get('scene')=='extra.py':
                    flags=job['extra']
                    for flag in ('mirror','lower','repeat'):
                        require(s[flag]==('--'+flag in flags),tag)
                    if '--challenge' in flags:
                        require(s['challenge']==flags[flags.index('--challenge')+1],tag)
                    if s['challenge']=='thin':
                        require(all(next(o['dims'] for o in e['objects'] if o['slot']==e['target'])==[.022,.08] for e in eps),tag)
                grouped[name].extend(eps)
                meta[name].append(s)
                files.append(R/(tag+'.json'))
                if stage=='19':
                    clips=list((V/'raw/q16'/tag).glob('*.json'))
                    recorded[name]+=len(clips)
                    for clip in clips:files.extend(clip.with_suffix(x) for x in ('.json','.npz','.mp4'))
        if stage=='17':
            for seed in range(9000,9006):
                path=R.parent/f'step15/v7d2_s{seed}.json'
                files.append(path)
                d=json.loads(path.read_text())
                grouped['noisy15'].extend(d['episodes'])
                meta['noisy15'].append(d['summary'])
                for name in ('clean','v5two'):
                    require(meta[name][seed-9000]['vla']['delay_ticks']==d['summary']['vla']['delay_ticks'],'delay draw mismatch')
        add('| Run | Kept | Strict | Missed | No lift | No place | Lost | Wrong | Fall | Any fall |')
        add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for name,eps in grouped.items():
            c=Counter(map(why,eps)); n=len(eps)
            add(f"| {name} | {c['kept']}/{n} ({100*c['kept']/n:.1f}%) | {sum(map(strict,eps))} | "+
                ' | '.join(str(c[k]) for k in ['unreached','unlifted','unplaced','lost','wrong','fall'])+f" | {sum(e['fell'] for e in eps)} |")
        add('')
        for name,eps in grouped.items():
            m=meta[name]
            if m[0]['pair']:add(f'- {name} {pair(eps)}.')
            if name=='objectRelay':
                selected=[(val,s['relay']['palette']) for s in m for val in s['relay']['selected']]
                hits=sum(val==pal[e['instruction'].split()[2]] for (val,pal),e in zip(selected,eps))
                add(f"- Relay selector matched the requested hue in {hits}/{len(eps)}. Abstained in {sum(v<0 for v,_ in selected)}.")
            if stage=='16':
                raw=[x for s in m for x in s['commitment']['raw_ticks']]
                ticks=m[0]['commitment']['ticks']
                require(all(s['commitment']['raw_ticks']==a['commitment']['raw_ticks'] for s,a in zip(m,meta['A'])),'delay drift')
                add(f"- {name} kept by seed {[round(64*s['success_at_end']) for s in m]}. Mean wait {40*mean(max(ticks,x) for x in raw):.1f} ms. Overruns {sum(x>ticks for x in raw)}/{len(raw)}. Limiter changed {100*mean(s['commitment']['affected'] for s in m):.1f}% of preview rows. Max replay residual {max(s['commitment']['preview_error'] for s in m):.3g} rad.")
        if stage=='19': add(f'- Successful clips before de-duplication {dict(recorded)}.')
        def test(x,y):
            a,b=grouped[x],grouped[y]
            w,l,p=compare(a,b)
            u,v,q=compare(a,b,strict)
            add(f'- {x} vs {y} {(w-l)*100/len(a):+.2f} pp, {w} wins / {l} losses, exact p = {p:.4g}. Strict {u}/{v}, p = {q:.4g}.')
            return w,l,p,u,v
        if stage=='16':
            possible=[]
            for x in 'DBCEF':
                w,l,p,u,v=test(x,'A')
                if w>l and p<=(.05 if x=='D' else .01) and u>=v and sum(e['fell'] for e in grouped[x])<=sum(e['fell'] for e in grouped['A']):
                    possible.append((w-l,x))
            for x,y in [('D','B'),('D','C'),('F','E')]:test(x,y)
            selected=max(possible)[1] if possible else 'A'
            if publish:write_once(R/'choice.json',dict(selected=selected))
            add(f'- Carry forward {selected} for later experiments. This is a development choice.')
        if stage=='17':
            test('clean','noisy15');test('noisy15','v5two')
        if stage=='18':
            test('objectRelay','objectText');test('objectRelay','object');test('plateText','plate')
            for n in ('object','shape','plate'):
                require(all(a['pos']==b['pos'] and a['objects']==b['objects'] and a['plates']==b['plates'] and
                            a['instruction']==m['instruction'] and a['pos']!=m['pos']
                            for a,b,m in zip(grouped[n],grouped[n+'Repeat'],grouped[n+'Swap'])),'challenge drift')
        if stage=='19':test('lower','thin')
        if stage=='21':
            if 'v7raw' in grouped:test('v7test','v7raw')
            w,l,p,u,v=test('v8test','v7test')
            passed=w>l and p<=.05 and u>=v and sum(e['fell'] for e in grouped['v8test'])<=sum(e['fell'] for e in grouped['v7test'])
            add('- Main v8 criterion '+('passed' if passed else 'did not pass')+'. No automatic promotion.')
            for t in ['thin','object','shape','plate']:test('v8'+t,'v7'+t)
            from timing import latency
            try: add(latency(R/'hardware.csv'))
            except Exception as err: add('Hardware trace rejected. '+str(err))
    result='\n'.join(lines)
    print(result)
    if publish:
        files+=sorted(HERE.glob('*.py'))+[HERE/'train.sh']
        (R/f'step{stage}.sha256').write_text(''.join(f'{digest(f)}  {f}\n' for f in files))
        (R/f'step{stage}.md').write_text(result+'\n')
        update(stage,result)

def update(stage,result):
    path=P/'NOTES.md'
    before=path.read_text()
    start=f'<!-- Q16_RESULTS_{stage} -->'
    end=f'<!-- END_Q16_RESULTS_{stage} -->'
    require(before.count(start)==before.count(end)==1,'missing results markers')
    block=before.split(start)[0]+start+'\n\n'+result+'\n\n'+end+before.split(end)[1]
    with tempfile.NamedTemporaryFile('w',dir=P,delete=False) as f:
        f.write(block)
    tmp=type(path)(f.name)
    tmp.chmod(path.stat().st_mode & 0o777)
    if path.read_text()!=before:
        tmp.unlink()
        raise RuntimeError('concurrent note update, report saved separately')
    tmp.replace(path)

if __name__=='__main__':report(sys.argv[1],'--publish' in sys.argv)
