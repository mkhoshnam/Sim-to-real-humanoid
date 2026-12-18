"""Small CPU interface tests for instruction flips, missing observations and shape data."""
from identity import Identity,torch,cv2,np
from queue22 import R,HERE,schedule
from vision import parse,patches
import ast,json
if __name__=='__main__':
    torch.set_num_threads(1)
    im=np.zeros((256,456,3),np.uint8)
    cv2.rectangle(im,(60,120),(96,156),(220,0,0),-1)
    cv2.circle(im,(380,140),19,(220,0,0),-1)
    rgb=torch.tensor(np.stack([im,im]))
    ok=torch.tensor([True,True])
    mask=torch.zeros(2,72,128,dtype=torch.bool)
    mask[:,35:42,19:26]=True
    mask[:,35:42,103:110]=True
    prompts=['put the red '+t+' on the blue plate' for t in ('cube','cylinder')]
    for mode in ('largest','learned','round','static'):
        track=Identity(prompts,R/'shape.pt',mode,'cpu',128,72)
        with torch.inference_mode():
            track.initialize(rgb,~ok)
            assert not track.locked.any()
            track.initialize(rgb,ok)
            sel=track.restrict(mask,ok)
            assert (sel.sum((1,2))==49).all()
            assert bool((sel[0]==sel[1]).all())==(mode=='largest')
            center=track.center.clone()
            assert not track.restrict(mask,~ok).any()
            assert track.center.equal(center)
            moved=track.restrict(mask.roll(3,2),ok)
            assert torch.allclose(track.center[:,0]-center[:,0],torch.full((2,),0. if mode=='static' else 3.))
    assert parse(prompts[1])==([0,228],1)
    assert json.loads((R/'holdout.json').read_text())==schedule()
    for f in HERE.glob('*.py'):compile(f.read_text(),str(f),'exec')
    print('passed candidate separation, command swaps, missing frames, local update, static control, queue manifest')
