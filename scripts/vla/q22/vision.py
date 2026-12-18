"""Appearance from RGB pixels only. Fixed vocabulary shared by training and inference."""
import cv2
import numpy as np
import torch
from torch import nn
cv2.setNumThreads(1)
HUES=dict(red=0,yellow=58,green=120,cyan=182,blue=228,purple=282)
def parse(text):
    words=text.lower().split()
    hues=[HUES[w] for w in words if w in HUES]
    cls=1 if 'cylinder' in words else 0 if set(words)&{'block','cube'} else None
    return hues,cls

def patches(rgb,hue):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    mask=((abs((h.astype('int16')*2-hue+180)%360-180)<=22)&(s>=70)&(v>=32)).astype('uint8')
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    _,labels,stats,centres=cv2.connectedComponentsWithStats(mask,connectivity=8)
    out=[]
    for i in np.argsort(-stats[1:,4])+1:
        x,y,w,b,n=stats[i]
        if n<40:break
        if w<5 or b<5:continue
        region=np.s_[y:y+b,x:x+w]
        m=(labels[region]==i).astype('float32')
        value=v[region].astype('float32')
        value=np.clip((value/max(10,value[m>0].mean())-1)*3,-1,1)*m
        # Independently normalize both axes. Discard hue, absolute area, position and aspect ratio.
        patch=np.stack([cv2.resize(c,(32,32),interpolation=cv2.INTER_LINEAR) for c in (m,value)])
        out.append((patch,centres[i].astype('float32'),n))
    return out

def network():
    return nn.Sequential(nn.Conv2d(2,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),
      nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
      nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
      nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),
      nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,1))
