"""Descriptive sensitivity of this fitted classifier to pixel changes, no retraining."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parents[2]/'scripts/vla/q22'))
from vision import torch,network,np,HUES
torch.set_num_threads(2)
d=np.load(R/'crops.npz')
va=d['ids']%5==0
x=torch.tensor(d['x'][va])
y=torch.tensor(d['y'][va])
h=d['hues'][va]
model=network().eval()
model.load_state_dict(torch.load(R/'shape.pt',weights_only=True,map_location='cpu'))
def evaluate(name,z,groups=False):
    pred=model(z).flatten()>0
    correct=pred==y
    print(name,int(correct.sum()),len(y),round(float(correct.float().mean()),4))
    if groups:
        for c,hue in HUES.items():
            print(c,int(correct[h==hue].sum()),int((h==hue).sum()))
with torch.inference_mode():
    evaluate('Original',x,True)
    z=x.clone();z[:,1]=0
    evaluate('Removed brightness channel',z)
    z=x.clone();z[:,0]=0
    evaluate('Removed silhouette channel',z)
    z=torch.nn.functional.avg_pool2d(x,kernel_size=5,stride=1,padding=2)
    evaluate('Five-pixel box blur',z)
    evaluate('Simulated reduced crop detail',torch.nn.functional.interpolate(
        torch.nn.functional.interpolate(x,size=12,mode='area'),size=32,mode='bilinear',align_corners=False))
