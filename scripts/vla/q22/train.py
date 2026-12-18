"""Small shape scorer supervised by the words of original demonstrations."""
from vision import network,np,torch,nn
from pathlib import Path
import json
R=Path(__file__).resolve().parents[3]/'output/vla/q22'
d=np.load(R/'crops.npz')
device='cuda'
torch.manual_seed(2200)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
x=torch.tensor(d['x'],device=device)
y=torch.tensor(d['y'],device=device).float()
# Reserve episodes by index before fitting. Only ambiguous novel scenes measure transfer.
tr=torch.tensor(np.flatnonzero(d['ids']%5!=0),device=device)
va=torch.tensor(np.flatnonzero(d['ids']%5==0),device=device)
out=R/'shape.pt'
assert not out.exists()
net=network().to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.002)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
loss_fn=nn.BCEWithLogitsLoss(pos_weight=(1-y[tr]).sum()/y[tr].sum())
print(len(tr),len(va),'train, held-out',sum(p.numel() for p in net.parameters()),'parameters')
for epoch in range(24):
    net.train()
    for idx in tr[torch.randperm(len(tr),device=device)].split(128):
        z=x[idx].clone()
        flip=torch.rand((len(idx),1,1,1),device=device)<.5
        z=torch.where(flip,z.flip(-1),z)
        z[:,1]*=torch.rand(len(idx),1,1,device=device)*1.25+.4
        z[:,1]+=torch.randn_like(z[:,1])*.10*z[:,0]
        if torch.rand(1).item()<.35:z=nn.functional.avg_pool2d(z,3,1,1)
        loss=loss_fn(net(z).flatten(),y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    scheduler.step()
    net.eval()
    with torch.inference_mode():
        pred=net(x[va]).flatten()>=0
        target=y[va].bool()
        cm=torch.bincount((target.long()*2+pred.long()),minlength=4).tolist()
        print(epoch+1,cm,round(float((pred==target).float().mean()),4))
torch.save(net.cpu().state_dict(),out)
(R/'validation.json').write_text(json.dumps(dict(train=len(tr),heldout=len(va),confusion=cm,seed=2200,epochs=24)))
