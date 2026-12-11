"""Experimental single-image VQA and point-conditioned grounding heads."""
import re
from functools import lru_cache
import numpy as np
from .data import project_path
from .landcover import optical_features,score
from .change_model import question_features


def point(q):
    m=re.search(r"<point>\s*\(\s*([0-9.]+),\s*([0-9.]+)\s*\)",q,re.I)
    if not m:return None
    x,y=map(float,m.groups());return (x,y) if 0<=x<=1 and 0<=y<=1 else None


def row_features(vec,q):
    xy=point(q) or (0.,0.)
    return np.concatenate([vec,question_features(q),xy]).astype(np.float32)


@lru_cache(maxsize=1)
def load():
    p=project_path('checkpoints/single_model.npz')
    if not p.exists():return None
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def predict(path,q,task):
    m=load()
    if m is None:return None
    x=row_features(optical_features([path])[0],q)[None]
    pred=score(x,tuple(m[task+'_'+k] for k in ('mu','sd','w','bias')))[0]
    if task=='grounding':
        xy=point(q)
        if xy is None:return None
        a,b,c,d=np.clip(pred,0,1);return [float(min(a,c,xy[0])),float(min(b,d,xy[1])),float(max(a,c,xy[0])),float(max(b,d,xy[1]))]
    return str(m[task+'_classes'][pred.argmax()])
