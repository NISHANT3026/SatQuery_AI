"""Experimental change QA using frozen MobileNet scores and hashed question features."""
import hashlib,re
from functools import lru_cache
import numpy as np
from .data import project_path
from .landcover import optical_features
from .visual import rgb


def visual_pair(a,b):
    f=optical_features([a,b]);x,y=rgb(a),rgb(b);d=np.abs(x-y)
    return np.concatenate([f[0],f[1],np.abs(f[1]-f[0]),np.array([d.mean(),d.std(),(d>.15).mean(),(d>.3).mean()])]).astype(np.float32)


def question_features(q):
    tokens=re.findall(r"[a-z0-9]+",q.lower());x=np.zeros(256,np.float32)
    for t in tokens+[' '.join(tokens[i:i+2]) for i in range(len(tokens)-1)]:
        x[int.from_bytes(hashlib.blake2b(t.encode(),digest_size=4).digest(),'little')%256]+=1
    return x/max(1,np.linalg.norm(x))


@lru_cache(maxsize=1)
def load():
    p=project_path('checkpoints/change_model.npz')
    if not p.exists():return None
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}


def answer(a,b,q):
    m=load()
    if m is None:return None
    from .landcover import score
    x=np.concatenate([visual_pair(a,b),question_features(q)])[None]
    scores=score(x,tuple(m[k] for k in ('mu','sd','w','bias')))[0]
    return str(m['classes'][np.argmax(scores)])
