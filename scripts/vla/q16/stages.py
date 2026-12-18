"""Generate deterministic plans. No scores from the held-out comparison are used for tuning."""
import json, os, sys, subprocess as sp, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from runner import P, V, R, HERE, free, run_one, require, log

CONFIG = dict(A=(4,False),B=(5,False),C=(4,True),D=(5,True),E=(6,False),F=(6,True))
DS=V/'datasets/g1_pickplace_v8'

def plan(stage, selected):
    jobs=[]
    def add(name,start,n,extra=(),model='v7',noise=True,base=False,record=False):
        for i in range(n):
            seed=start+i
            length,limited=CONFIG['A' if base else selected]
            tag=f'{name}_{seed}'
            flags=list(extra)
            if record: flags+=['--record',str(V/'raw/q16'/tag),'--record_tail_s','2.0']
            jobs.append(dict(tag=tag,seed=seed,rng=150000+i if base else 170000+seed,
                             commit=length,limited=limited,model=model,noise=noise,
                             scene='extra.py' if flags else 'scene.py',extra=flags))
    if stage=='17':
        add('clean',9000,6,noise=False,base=True)
        add('v5two',9000,6,model='v5',base=True)
    elif stage=='18':
        for name in ('object','shape','plate'):
            flags=['--pair','--challenge',name]
            for suffix,more in [('',[]),('Swap',['--mirror']),('Repeat',['--repeat'])]:
                add(name+suffix,9200,2,flags+more,noise=False)
            if name!='shape':
                add(name+'Text',9200,2,flags,model='expert',noise=False)
    elif stage=='relay':
        add('objectRelay',9200,2,['--pair','--challenge','object','--relay'],noise=False)
    elif stage=='19':
        for name,more in [('thin',[]),('lower',['--lower'])]:
            add(name,9400,10,['--challenge','thin']+more,model='expert',record=True)
        add('recover',9500,6,['--dagger_switch','0.30','2.00'],record=True)
    elif stage=='21':
        if selected!='A':
            add('v7raw',9300,6)
            for j in jobs:j.update(commit=4,limited=False)
        for model in ('v7','v8'):
            add(model+'test',9300,6,model=model)
            add(model+'thin',9600,4,['--challenge','thin'],model=model)
            for name in ('object','shape','plate'):
                add(model+name,9700,2,['--pair','--challenge',name],model=model,noise=False)
    else: raise ValueError(stage)
    return jobs

def write_once(path,data):
    if path.exists(): require(json.loads(path.read_text())==data,'manifest conflict '+str(path))
    else: path.write_text(json.dumps(data,indent=2))

def capacity(n):
    with tempfile.TemporaryFile(dir=V/'runs') as f:
        os.posix_fallocate(f.fileno(),0,n)
    log('allocation verified',n)

def train(selected):
    export=V/'runs/v8'
    if (R/'trained.json').exists():
        require((export/'model.safetensors.index.json').exists(),'missing v8')
        return
    require(not export.exists(),'refusing to overwrite v8')
    if not (R/'dataset.json').exists():
        require(not DS.exists(),'inspect unfinished dataset')
        sp.run(['bash','-ec','source "$HOME/Mohammad/vla/env.sh"; export CUDA_VISIBLE_DEVICES="" ; .venv/bin/python -Bu "$1"','q16',str(HERE/'dataset.py')],check=True)
    capacity(7100000000)
    free(0); free(1)
    require(not (R/'PAUSE').exists(),'operator pause')
    sp.run(['bash',str(HERE/'train.sh'),str(CONFIG[selected][0])],check=True)
    idx=json.loads((export/'model.safetensors.index.json').read_text())
    shards=sorted(set(idx['weight_map'].values()))
    size=sum((export/f).stat().st_size for f in shards)
    require(size>=idx['metadata']['total_size']>6000000000,'export size')
    write_once(R/'trained.json',dict(selected=selected,bytes=size,shards=shards,steps=3000))

def main(stage):
    selected=json.loads((R/'choice.json').read_text())['selected']
    if stage=='20':return train(selected)
    if stage=='18':
        # This small separate pass makes one GR00T query then hands control to the frozen expert.
        jobs=plan('relay',selected)
        write_once(R/'jobsrelay.json',jobs)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_one,[0,1],jobs))
    if stage=='19':
        capacity(7370000000)
        (V/'raw/q16').mkdir(parents=True,exist_ok=True)
    jobs=plan(stage,selected)
    if stage=='19':
        for j in jobs:
            tag=j['tag']
            require(not (V/'raw/q16'/tag).exists() or (R/(tag+'.ok')).exists(),'partial recording '+tag)
    write_once(R/f'jobs{stage}.json',jobs)

if __name__=='__main__': main(sys.argv[1])
