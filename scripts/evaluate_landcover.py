import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import load_patches,write_json
from src.landcover import load,matrix,score
from train_landcover import extract,labels,f1


def metrics(y,v,t):
    p=v>=t;tp=(y*p).sum(axis=0);den=y.sum(axis=0)+p.sum(axis=0);fs=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
    aps=[]
    for i in range(y.shape[1]):
        yy=y[np.argsort(-v[:,i],kind="stable"),i];n=yy.sum()
        if n: aps.append(float(((np.cumsum(yy)/np.arange(1,len(yy)+1))*yy).sum()/n))
    return dict(micro_f1=f1(y,p),macro_f1=float(fs.mean()),mAP=float(np.mean(aps)) if aps else 0.0,n=len(y))


def main():
    m=load();assert m is not None
    rows=[r for r in load_patches().values() if r["our_split"]=="test"];o,s=extract(rows,"test");y=labels(rows,m["classes"]);out={}
    for mode in ("s2","s1","fusion"):
        v=score(matrix(o,s,mode),tuple(m[mode+"_"+k] for k in ("mu","sd","w","bias")));t=m[mode+"_threshold"]
        out[mode]=metrics(y,v,t);out[mode]["per_country"]={}
        for c in sorted({r["country"] for r in rows}):
            mask=np.array([r["country"]==c for r in rows]);out[mode]["per_country"][c]=metrics(y[mask],v[mask],t)
        print(mode,out[mode],flush=True)
    out["classes"]=m["classes"].tolist();write_json("results/landcover.json",out)

if __name__=="__main__":main()
