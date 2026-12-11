"""Read only existing data. Cache frozen representations outside dataset/; train on train, select threshold on val."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import load_patches
from src.landcover import optical_features,sar_features,matrix,fit,score


def extract(rows,split):
    cache=ROOT/"checkpoints"/f"features_{split}.npz"
    ids=np.array([r["patch_id"] for r in rows]); chunks=[]; radar=[]
    if cache.exists():
        with np.load(cache,allow_pickle=False) as f:
            if np.array_equal(ids,f["ids"]): return f["optical"],f["sar"]
    for i in range(0,len(rows),16):
        batch=rows[i:i+16]; paths=[r["patch_id"] for r in batch]
        chunks.append(optical_features([f"dataset/benv2_subset/s2/{p}.tif" for p in paths]));radar.extend(sar_features(f"dataset/benv2_subset/s1/{p}.tif") for p in paths)
        if i%160==0: print(f"{split}: {i+len(batch)}/{len(rows)}",flush=True)
    o=np.concatenate(chunks);s=np.stack(radar);np.savez_compressed(cache,ids=ids,optical=o,sar=s);return o,s


def labels(rows,classes):
    return np.array([[c in r["labels"].split("; ") for c in classes] for r in rows],np.float32)


def f1(y,p):
    tp=(y*p).sum();return float(2*tp/max(1,y.sum()+p.sum()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--pilot",action="store_true");args=ap.parse_args()
    rows=list(load_patches().values());tr=[r for r in rows if r["our_split"]=="train"];va=[r for r in rows if r["our_split"]=="val"]
    if args.pilot: tr=tr[:64];va=va[:32]
    classes=sorted({c for r in tr for c in r["labels"].split("; ") if c});out={"classes":np.array(classes)}
    ot,st=extract(tr,"pilot_train" if args.pilot else "train");ov,sv=extract(va,"pilot_val" if args.pilot else "val");yt,yv=labels(tr,classes),labels(va,classes)
    for mode in ("s2","s1","fusion"):
        head=fit(matrix(ot,st,mode),yt);v=score(matrix(ov,sv,mode),head)
        threshold=max(np.arange(.10,.71,.05),key=lambda t:f1(yv,v>=t));print(mode,"validation micro F1",f1(yv,v>=threshold),"threshold",threshold,flush=True)
        out.update({mode+"_"+k:a for k,a in zip(("mu","sd","w","bias"),head)});out[mode+"_threshold"]=np.array(threshold)
    np.savez_compressed(ROOT/"checkpoints"/("landcover_pilot.npz" if args.pilot else "landcover.npz"),**out)

if __name__=="__main__":main()
