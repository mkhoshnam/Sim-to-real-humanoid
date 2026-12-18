"""One Denver queue. Stages run in sequence, two independent workers within a stage."""
import os, sys, json, subprocess as sp, time, fcntl, shutil, hashlib, traceback
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
P = HERE.parents[2]
R = P/'output/vla/q22'
V = P.parent/'vla'
G = V/'Isaac-GR00T'
T = P/'output/vla/step14/d2_timing.json'
def log(*msg):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), *msg, flush=True)

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def free(gpu):
    while True:
        used=sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if not used: return
        log('waiting for GPU',gpu)
        time.sleep(60)

def validate(job):
    tag=job['tag']
    result=json.loads((R/(tag+'.json')).read_text())
    eps=result['episodes']; s=result['summary']
    require(s['seed']==job['seed'] and len(eps)==s['num_envs']==64 and
            [e['env'] for e in eps]==list(range(64)) and all(e['layout_ok'] for e in eps),tag)
    require(sum(e['success'] for e in eps)==round(64*s['success_at_end']),tag)
    require(s['noise']==job.get('noise',True) and s['pair']==('--pair' in job.get('extra',[])),tag)
    if '--relay' in job.get('extra',[]):
        require(s['relay']['queries']==1 and len(s['relay']['selected'])==64,tag)
        require(f"denoising steps 2, action seed {job['rng']}" in (R/('bridge_'+tag+'.log')).read_text(),tag)
    elif job.get('model','v7')!='expert':
        v=s['vla']; c=s['commitment']
        require(v['exec_h']==8 and v['rtc']==[0,3] and s['hand_rate_limit'] and
                s['vla_img_noise']==s['noise'] and c['ticks']==job.get('commit',4)
                and c['limited']==job.get('limited',False),tag)
        require(len(c['raw_ticks'])==v['queries']-1 and v['queries']>10 and
                v['delay_ticks']==[max(c['ticks'],x) for x in c['raw_ticks']],tag)
        if '--dagger_switch' not in job.get('extra',[]):
            require(c['preview_error'] is not None and c['preview_error']<1e-5,tag+' prefix mismatch')
        bridge=(R/('bridge_'+tag+'.log')).read_text()
        require(f"denoising steps 2, action seed {job['rng']}\n" in bridge and
                f"/runs/{job.get('model','v7')}\n" in bridge,tag)
    require(s['selection']==job['selection'] and s['matched_size']==('--matched_size' in job['extra']),tag)
    require(s['challenge']==job['challenge'] and s['hand_rate_limit'],tag)
    return result

def run_one(gpu,job):
    tag=job['tag']; model=job.get('model','v7'); port=5680+gpu
    result=R/(tag+'.json'); ok=R/(tag+'.ok')
    if ok.exists():
        require(json.loads(ok.read_text())==job,'changed job '+tag)
        validate(job)
        return
    require(not result.exists(), f'inspect unfinished {tag}')
    free(gpu)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), NO_ALBUMENTATIONS_UPDATE='1',
             PYTHONDONTWRITEBYTECODE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_TOKEN_PATH='/dev/null')
    env.pop('HF_TOKEN',None)
    log('BEGIN',gpu,tag)
    args=['scripts/isaac/run.sh',str(HERE/job.get('scene','scene.py')),'--export','output/deploy/v17b5400',
          '--num_envs','64','--seed',str(job['seed']),'--hand_rate_limit','--name','q22/'+tag]
    if job.get('noise',True): args+=['--noise']
    args+=job.get('extra',[])
    bridge=None
    try:
        if model!='expert':
            args+=['--vla',str(port),'--vla_delay_samples',str(T),'--exec_h','8','--vla_rtc','0','3',
                   '--commit',str(job.get('commit',4))]
            if job.get('limited'): args+=['--limited']
            if job.get('noise',True): args+=['--vla_img_noise']
            bl=R/('bridge_'+tag+'.log')
            benv=dict(env,LD_LIBRARY_PATH=str(V/'ffmpeg_env/lib')+':'+env.get('LD_LIBRARY_PATH',''))
            with bl.open('w') as f:
                bridge=sp.Popen([str(G/'.venv/bin/python'),'-u',str(HERE.parent/'q16/bridge.py'),'--port',str(port),
                                 '--model-path',str(V/'runs'/model),'--denoise-steps','2','--action-seed',str(job['rng'])],
                                env=benv,cwd=G,stdout=f,stderr=sp.STDOUT)
            for _ in range(240):
                require(bridge.poll() is None,bl)
                if f'READY port {port} ' in bl.read_text(): break
                time.sleep(1)
            else: raise TimeoutError(bl)
        with (R/('isaac_'+tag+'.log')).open('w') as f:
            sp.run(args,env=env,cwd=P,check=True,stdout=f,stderr=sp.STDOUT,timeout=2400)
        data=validate(job)
        ok.write_text(json.dumps(job,sort_keys=True))
        log('DONE',tag,round(data['summary']['success_at_end']*64),'/64')
    finally:
        if bridge is not None and bridge.poll() is None:
            bridge.terminate()
            try: bridge.wait(30)
            except sp.TimeoutExpired:
                bridge.kill(); bridge.wait()

def schedule():
    # Keep the primary suite fixed before the first hold-out run.
    jobs=[]
    for group,kind,start,noise,arms in [
      ('size','shape',10200,True,('learned','largest','round','static','v7')),
      ('color','object',10300,True,('learned','hue')),
      ('place','plate',10310,True,('learned','hue'))]:
        for sel in arms:
            for i in range(4 if group=='size' else 2):
                seed=start+i
                flags=['--pair','--challenge',kind,'--selection',sel]
                if group=='size':flags.append('--matched_size')
                jobs.append(dict(tag=f'{group}_{sel}_{seed}',seed=seed,rng=220000+seed,
                          model='v7' if sel=='v7' else 'expert',selection=sel,
                          challenge=kind,noise=noise,extra=flags))
    return jobs

if __name__=='__main__':
    os.chdir(P)
    lock=(R/'holdout.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=schedule()
    plan=R/'holdout.json'
    if plan.exists():require(json.loads(plan.read_text())==jobs,'manifest changed')
    else: plan.write_text(json.dumps(jobs,indent=2))
    def worker(g):
        for j in jobs[g::2]:
            require(not (R/'PAUSE').exists(),'operator pause')
            run_one(g,j)
    try:
        log('STEP 23 BEGIN',len(jobs))
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,[0,1]))
        sp.run([sys.executable,'-B',str(HERE/'analyze.py'),'23','--publish'],check=True)
        log('STEP 23 COMPLETE')
    except Exception:
        traceback.print_exc()
        log('STEP 23 STOP')
        raise
