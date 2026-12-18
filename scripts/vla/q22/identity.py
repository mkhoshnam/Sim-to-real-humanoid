"""Sensor side only. No scene handle, target IDs, environment coordinates or success flags."""
from vision import network,parse,patches,torch,np,cv2
from time import perf_counter

class Identity:
    def __init__(self, texts, weights, mode, device, width, height):
        self.tokens=[parse(t) for t in texts]
        self.mode=mode
        self.model=network()
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.model=self.model.to(device).eval()
        self.locked=torch.zeros(len(texts),dtype=torch.bool,device=device)
        self.center=torch.zeros(len(texts),2,device=device)
        y,x=torch.meshgrid(torch.arange(height,device=device),torch.arange(width,device=device),indexing='ij')
        self.pixels=torch.stack((x,y),-1).float()
        self.shape=np.array([width,height])
        self.logs=[None]*len(texts)
        self.times=[]
        self.frame=0

    def initialize(self, rgb, ok):
        indices=torch.where(ok & ~self.locked)[0]
        if not len(indices):return
        start=perf_counter()
        images=rgb.index_select(0,indices).byte().cpu().numpy()
        candidates=[]
        crops=[]
        for i,img in zip(indices.tolist(),images):
            hues,cls=self.tokens[i]
            rows=patches(img,hues[0])[:2]
            if not rows:continue
            candidates.append((i,cls,rows,len(crops)))
            crops.extend(r[0] for r in rows)
        if not crops:return
        x=torch.tensor(np.stack(crops),device=self.center.device)
        prob=self.model(x).flatten().sigmoid().cpu().numpy()
        update=[]
        pos=[]
        for i,cls,rows,k in candidates:
            p=prob[k:k+len(rows)]
            if self.mode=='round':
                # Circularity of each foreground contour in its normalized crop
                def score(crop):
                    contours=cv2.findContours((crop[0]>.5).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
                    if not contours:return 0.
                    c=max(contours,key=cv2.contourArea)
                    return 4*np.pi*cv2.contourArea(c)/max(1.,cv2.arcLength(c,True)**2)
                p=np.array([score(r[0]) for r in rows])
            which=0 if self.mode=='largest' or cls is None else int(np.argmax(p if cls else -p))
            point=(rows[which][1]+.5)*self.shape/np.array([rgb.shape[2],rgb.shape[1]])-.5
            update.append(i)
            pos.append(point)
            self.logs[i]=dict(frame=self.frame,scores=p.tolist(),index=which,uv=point.tolist())
        self.center[update]=torch.tensor(np.array(pos),device=self.center.device,dtype=torch.float32)
        self.locked[update]=True
        self.times.append([len(indices),1000*(perf_counter()-start)])

    def restrict(self,mask,ok):
        # Local image-space association. Preserve prior centre through missed observations.
        dist=(self.pixels[None]-self.center[:,None,None]).square().sum(-1)
        selected=mask & (dist<12**2) & self.locked[:,None,None] & ok[:,None,None]
        count=selected.sum((1,2))
        centre=(selected[:,:,:,None]*self.pixels[None]).sum((1,2))/count[:,None].clamp_min(1)
        if self.mode!='static':
            self.center=torch.where((count>=4)[:,None],centre,self.center)
        self.frame+=1
        return selected
