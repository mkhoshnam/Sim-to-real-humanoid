"""CPU checks for queue plans, scene generator, selector, and reporting without Isaac."""
import ast, json, os, random, math
from types import SimpleNamespace
import torch
import challenges
from runner import P, HERE, R, validate
from stages import plan
from report import why, strict, compare, pair, Counter
from train_entry import lengths
from commit import preview

def generator(kind,seed,mirror=False,repeat=False):
    src=ast.parse((HERE/'extra.py').read_text())
    nodes=[]
    for node in src.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('obj_variant','plate_variant','_hsv','make_episode','make_pair'):
            nodes.append(node)
        if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None) in ('HUES','NEUTRAL','OBJ_V','PLATE_V','TEMPLATES'):
            nodes.append(node)
        if isinstance(node,ast.If) and getattr(node.test,'id',None)=='PAIR' and node.lineno<145:nodes.append(node)
    cfg=dict(challenges=challenges,args=SimpleNamespace(challenge=kind,seed=seed,mirror=mirror,repeat=repeat),
             rnd=random.Random(seed),PAIR=kind in ('shape','object','plate'),math=math,
             SC=json.loads((P/'output/deploy/v17b5400/deploy_spec.json').read_text())['scene'])
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'generator','exec'),cfg)
    eps=([e for i in range(0,64,2) for e in cfg['make_pair'](i)] if cfg['PAIR'] else
         [cfg['make_episode'](i) for i in range(64)])
    for e in eps:
        challenges.colours_from_text(e['instruction'],cfg['HUES'])
        assert e['layout_ok']
        if kind=='thin':assert e['objects'][0]['dims']==(.022,.08) and e['target']==0
        if kind=='shape':
            a,b=e['objects']
            assert a['kind']!=b['kind'] and a['colour']==b['colour']
    return eps

if __name__=='__main__':
    for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    for stage in ('17','relay','18','19','21'):
        jobs=plan(stage,'D')
        assert len(set(j['tag'] for j in jobs))==len(jobs) and len(jobs)%2==0
        print(stage,len(jobs))
        for j in jobs:
            if j['scene']=='extra.py':
                flags=j['extra']
                kind=flags[flags.index('--challenge')+1] if '--challenge' in flags else None
                eps=generator(kind,j['seed'],'--mirror' in flags,'--repeat' in flags)
                if '--pair' in flags:
                    for a,b in zip(eps[::2],eps[1::2]):
                        assert a['pos']==b['pos'] and (a['instruction']==b['instruction'])==('--repeat' in flags)
    for k in (4,5,6):
        os.environ['Q16_TICKS']=str(k)
        assert set(lengths(4096,'cpu').tolist())=={0,4,5,6}
        c={key:torch.ones(2,40,n) for key,n in [('right_arm',7),('waist',3),('right_hand',7)]}
        seq,err=preview(c,8,k,torch.zeros(2,9),torch.zeros(2,7),torch.tensor(.01),torch.tensor(.01),list(range(7)))
        assert torch.allclose(seq[0,:,0],torch.arange(1,2*k,2)*.01)
    pose=torch.zeros(2,40,9)
    pose[:,:,3]=pose[:,:,7]=1.
    centres=torch.tensor([[[.109,.061,0],[.8,0,0]]]*2)
    selected=challenges.choose({'right_wrist_eef_9d':pose},centres,torch.tensor([[True,True],[False,False]]),
                               torch.tensor([0.,58.]),torch.tensor([228.,228.]))
    assert selected.tolist()==[0.,-1.]
    for ok in sorted(R.glob('A_*.ok')):
        result=validate(json.loads(ok.read_text()))
        eps=result['episodes']
        assert sum(map(strict,eps))==round(64*result['summary']['clean_success'])
        assert compare(eps,eps)==(0,0,1.)
        print(ok.name,Counter(map(why,eps)),result['summary']['commitment']['preview_error'])
    print('CPU checks passed')
