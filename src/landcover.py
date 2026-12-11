"""Frozen MobileNetV2 scores + train-fitted multilabel ridge heads, CPU only."""
import numpy as np
from functools import lru_cache
from PIL import Image
from .data import project_path
from .visual import rgb


@lru_cache(maxsize=1)
def encoder():
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 2; opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(project_path("checkpoints/mobilenetv2-12.onnx")), sess_options=opts, providers=["CPUExecutionProvider"])


def optical_features(paths):
    batch = np.stack([rgb(p,224).transpose(2,0,1) for p in paths])
    batch = (batch - np.array([.485,.456,.406],np.float32)[None,:,None,None]) / np.array([.229,.224,.225],np.float32)[None,:,None,None]
    return encoder().run(None, {"input": batch.astype(np.float32)})[0]


def sar_features(path):
    import rasterio
    with rasterio.open(project_path(path)) as ds:
        if ds.count != 2:
            raise ValueError("SAR needs two VV/VH bands")
        arr = ds.read(out_shape=(2,32,32)).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0, posinf=0, neginf=0)
    out = []
    for a in [*arr, arr[0]-arr[1]]:
        out.extend(np.percentile(a,[0,5,10,25,50,75,90,95,100]))
        out.extend([a.mean(),a.std(),np.abs(np.diff(a,axis=0)).mean(),np.abs(np.diff(a,axis=1)).mean()])
        out.extend(a.reshape(4,8,4,8).mean(axis=(1,3)).ravel())
    return np.array(out,np.float32)


def matrix(optical, sar, mode):
    return optical if mode == "s2" else sar if mode == "s1" else np.concatenate([optical,sar],axis=1)


def fit(x,y,reg=20.):
    mu=x.mean(axis=0); sd=np.maximum(x.std(axis=0),1e-3); z=(x-mu)/sd
    bias=y.mean(axis=0); w=np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@(y-bias))
    return mu,sd,w,bias


def score(x,head):
    mu,sd,w,bias=head
    return ((x-mu)/sd)@w+bias


@lru_cache(maxsize=1)
def load():
    p=project_path("checkpoints/landcover.npz")
    if not p.exists(): return None
    with np.load(p,allow_pickle=False) as f: return {k:f[k] for k in f.files}


def classify(optical=None,sar=None):
    model=load()
    if model is None: return None
    mode="fusion" if optical and sar else "s2" if optical else "s1"
    o=optical_features([optical]) if optical else None
    s=sar_features(sar)[None] if sar else None
    x=matrix(o,s,mode)
    v=score(x,tuple(model[mode+"_"+key] for key in ("mu","sd","w","bias")))[0]
    labels=[str(c) for c,k in zip(model["classes"],v>=model[mode+"_threshold"]) if k]
    return mode,labels
