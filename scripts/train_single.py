import sys,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import read_jsonl
from src.landcover import fit,score
from src.single_model import row_features,point


def examples(split,task):
    with np.load(ROOT/'checkpoints'/f'features_{split}.npz',allow_pickle=False) as f:features=dict(zip(f['ids'],f['optical']))
    name='bounding box' if task=='grounding' else task
    rows=[r for r in read_jsonl(f'dataset/benv2_subset/{split}.jsonl') if r['task']==name and r['patch_id'] in features and (task!='grounding' or point(r['question']) is not None)]
    x=np.stack([row_features(features[r['patch_id']],r['question']) for r in rows]);return rows,x


def box_target(rows):return np.array([[float(n) for n in re.findall(r"[\d.]+",r['answer'])] for r in rows],np.float32)


def boxes(raw,rows):
    v=np.clip(raw,0,1);xy=np.array([point(r['question']) for r in rows]);return np.column_stack([np.minimum(np.minimum(v[:,0],v[:,2]),xy[:,0]),np.minimum(np.minimum(v[:,1],v[:,3]),xy[:,1]),np.maximum(np.maximum(v[:,0],v[:,2]),xy[:,0]),np.maximum(np.maximum(v[:,1],v[:,3]),xy[:,1])])


def ious(p,y):
    intersection=np.prod(np.maximum(0,np.minimum(p[:,2:],y[:,2:])-np.maximum(p[:,:2],y[:,:2])),axis=1);union=np.prod(p[:,2:]-p[:,:2],axis=1)+np.prod(y[:,2:]-y[:,:2],axis=1)-intersection;return intersection/np.maximum(union,1e-8)


def main():
    out={}
    for task in ('binary','mcq','grounding'):
        tr,x=examples('train',task);va,v=examples('val',task)
        if task=='grounding':y=box_target(tr);gold=box_target(va)
        else:
            classes=sorted({r['answer'] for r in tr});out[task+'_classes']=np.array(classes);y=np.array([[r['answer']==c for c in classes] for r in tr],np.float32);gold=np.array([r['answer'] for r in va])
        best=None
        for reg in (20.,100.,500.):
            h=fit(x,y,reg);pred=score(v,h);metric=float(ious(boxes(pred,va),gold).mean()) if task=='grounding' else float(np.mean(np.array(classes)[pred.argmax(1)]==gold));print(task,reg,metric,flush=True)
            if best is None or metric>best[0]:best=(metric,h)
        out.update({task+'_'+k:a for k,a in zip(('mu','sd','w','bias'),best[1])})
    np.savez_compressed(ROOT/'checkpoints/single_model.npz',**out)
if __name__=='__main__':main()
