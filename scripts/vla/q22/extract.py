"""Use only the first RGB frame and the instruction. No access to simulator metadata."""
import json,re,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from vision import cv2, np, patches, parse
P=Path(__file__).resolve().parents[3]
R=P/'output/vla/q22'
DS=P.parent/'vla/datasets/g1_pickplace_v5'

def decode(args):
    i,text=args
    hues,cls=parse(text)
    if cls is None:return
    path=DS/f'videos/chunk-{i//1000:03d}/observation.images.ego_view/episode_{i:06d}.mp4'
    cap=cv2.VideoCapture(str(path))
    ok,bgr=cap.read()
    cap.release()
    assert ok,path
    crops=patches(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),hues[0])
    if not crops:return
    return i,crops[0][0],cls,hues[0]

if __name__=='__main__':
    dest=R/'crops.npz'
    assert not dest.exists()
    jobs=[]
    for row in (DS/'meta/episodes.jsonl').read_text().splitlines():
        e=json.loads(row)
        jobs.append((e['episode_index'],e['tasks'][0]))
    with ThreadPoolExecutor(5) as pool:
        data=[v for v in pool.map(decode,jobs) if v is not None]
    ids,x,y,hues=map(np.array,zip(*data))
    np.savez_compressed(dest,ids=ids,x=x,y=y,hues=hues)
    print('attempted, named shapes, usable, classes',len(jobs),sum(parse(s)[1]!=None for _,s in jobs),len(ids),np.bincount(y))
