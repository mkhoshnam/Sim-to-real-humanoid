"""Append new expert data without rewriting any existing episode or metadata."""
import json, os, shutil, sys
from collections import Counter
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from runner import P, V, R, HERE, require
from stages import DS, write_once
sys.path.insert(0,str(HERE.parent))
from build_dataset import layout, FK, FPS, CHUNK

def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def convert(mp,m,fk,i,offset,task,out):
    with np.load(mp.with_suffix('.npz')) as z:
        q,cmd=z['q'],z['cmd']
    n=len(q)
    require(q.shape==cmd.shape and n==m['n_frames'] and m['fps']==FPS and
            np.isfinite(q).all() and np.isfinite(cmd).all(),mp)
    start=m['loss_start']
    require(0<=start<=20 and n-start>=40 and m['success'],mp)
    if m['dagger_switch_s'] is not None:
        require(start+m['first_frame']==round(FPS*m['dagger_switch_s']) and
                m['t_success']>m['dagger_switch_s'],mp)
    video=mp.with_suffix('.mp4')
    cap=cv2.VideoCapture(str(video))
    require(cap.isOpened() and round(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n and
            [int(cap.get(x)) for x in (3,4)]==[456,256] and cap.read()[0],video)
    cap.release()
    st=layout(q,m['joint_names'],fk,action=False)
    ac=layout(cmd,m['joint_names'],fk,action=True)
    require(st.shape==(n,49) and ac.shape==(n,53),'unexpected layout')
    cols={'observation.state':pa.array(list(st),type=pa.list_(pa.float32())),
          'action':pa.array(list(ac),type=pa.list_(pa.float32())),
          'timestamp':pa.array(np.arange(n,dtype=np.float32)/FPS),
          'frame_index':pa.array(np.arange(n,dtype=np.int64)),
          'episode_index':pa.array(np.full(n,i,np.int64)),
          'index':pa.array(np.arange(offset,offset+n,dtype=np.int64)),
          'task_index':pa.array(np.full(n,task,np.int64)),
          'annotation.human.task_description':pa.array(np.full(n,task,np.int64)),
          'next.reward':pa.array(np.zeros(n,np.float32)),
          'next.done':pa.array(np.arange(n)==n-1)}
    ch=f'chunk-{i//CHUNK:03d}'
    d=out/'data'/ch
    v=out/'videos'/ch/'observation.images.ego_view'
    for folder in (d,v):folder.mkdir(parents=True,exist_ok=True)
    parquet=d/f'episode_{i:06d}.parquet'
    require(not parquet.exists(),'episode collision')
    pq.write_table(pa.table(cols),parquet)
    os.link(video,v/f'episode_{i:06d}.mp4')
    return n-start-39

def build():
    base=V/'datasets/g1_pickplace_v5'
    old=base/'meta'
    episodes=rows(old/'episodes.jsonl')
    tasks={t['task']:t['task_index'] for t in rows(old/'tasks.jsonl')}
    info=json.loads((old/'info.json').read_text())
    weights=json.loads((old/'phase_weights.json').read_text())
    old_mass=sum(sum(w) for w in weights.values())
    require(all(len(weights[str(i)])==max(e['length']-39,0) for i,e in enumerate(episodes)),'weights')
    require(info['chunks_size']==CHUNK and len(episodes)==info['total_episodes'],'base')
    DS.mkdir()
    for part in ('data','videos'):shutil.copytree(base/part,DS/part,copy_function=os.link)
    meta=DS/'meta'
    meta.mkdir()
    shutil.copyfile(old/'modality.json',meta/'modality.json')
    offset=info['total_frames']
    counts=Counter()
    valid=Counter()
    seen=set()
    additions=[]
    joint_names=None
    for j in json.loads((R/'jobs19.json').read_text()):
        tag=j['tag']
        group=tag.split('_')[0]
        require((R/(tag+'.ok')).is_file(),tag)
        for mp in sorted((V/'raw/q16'/tag).glob('*.json')):
            m=json.loads(mp.read_text())
            if mp.stem in seen:continue  # paired lower vs normal, prefer normal where both succeed
            seen.add(mp.stem)
            if joint_names is None:
                joint_names=m['joint_names']
                fk=FK(joint_names)
            require(joint_names==m['joint_names'],mp)
            text=m['instruction']
            task=tasks.setdefault(text,len(tasks))
            i=len(episodes)
            n=m['n_frames']
            k=convert(mp,m,fk,i,offset,task,DS)
            episodes.append(dict(episode_index=i,tasks=[text],length=n,source=tag+'/'+mp.stem,
                                 clean=m['clean'],noise=m['noise'],trimmed_from=None,
                                 dagger=group=='recover',loss_start=m['loss_start']))
            offset+=n
            family='recover' if group=='recover' else 'thin'
            counts[group]+=1
            valid[family]+=k
            additions.append((i,family,m['loss_start'],k))
    require(valid['thin']>0 and valid['recover']>0,'missing demonstration family')
    # Aim for 8% thin and 8% recovery in expected sample count, cap at 4x per window.
    factor={g:min(4.,old_mass*.08/.84/n) for g,n in valid.items()}
    for i,g,start,k in additions:
        weights[str(i)]=[0.]*start+[factor[g]]*k
    n=len(episodes)
    info.update(total_episodes=n,total_frames=offset,total_tasks=len(tasks),splits={'train':f'0:{n}'},
                total_chunks=(n+CHUNK-1)//CHUNK,total_videos=n)
    (meta/'tasks.jsonl').write_text(''.join(json.dumps(dict(task_index=i,task=t))+'\n' for t,i in tasks.items()))
    (meta/'episodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in episodes))
    (meta/'info.json').write_text(json.dumps(info,indent=2))
    (meta/'phase_weights.json').write_text(json.dumps(weights))
    total=old_mass+sum(factor[g]*valid[g] for g in valid)
    summary=dict(episodes=n,frames=offset,added=dict(counts),windows=dict(valid),
                 expected_share={g:factor[g]*valid[g]/total for g in valid})
    print(summary)
    write_once(R/'dataset.json',summary)

if __name__=='__main__':build()
