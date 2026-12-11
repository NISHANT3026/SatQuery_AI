import sys,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import read_jsonl
from src.change_model import visual_pair,question_features
from src.landcover import fit,score


def features(rows,split):
    p=ROOT/'checkpoints'/f'change_{split}_features.npz';ids=np.array([r['id'] for r in rows]);pairs={}
    if p.exists():
        with np.load(p,allow_pickle=False) as f:
            if np.array_equal(ids,f['ids']):return f['x']
    for r in rows:
        pid=r['pair_id']
        if pid not in pairs:
            pairs[pid]=visual_pair(r['image_t1'],r['image_t2'])
            if len(pairs)%100==0:print(split,len(pairs),flush=True)
    x=np.stack([np.concatenate([pairs[r['pair_id']],question_features(r['question'])]) for r in rows]);np.savez_compressed(p,ids=ids,x=x);return x


def main():
    rows=read_jsonl('dataset/cdvqa/cdvqa_train.jsonl');pairs=sorted({r['pair_id'] for r in rows});random.Random(42).shuffle(pairs);val=set(pairs[:max(1,len(pairs)//10)]);tr=[r for r in rows if r['pair_id'] not in val];va=[r for r in rows if r['pair_id'] in val];whole=features(rows,'train');mask=np.array([r['pair_id'] not in val for r in rows]);classes=sorted({r['answer'] for r in tr});target=np.array([[r['answer']==c for c in classes] for r in tr],np.float32)
    best=None
    for reg in (50.,200.,800.):
        h=fit(whole[mask],target,reg);p=np.array(classes)[score(whole[~mask],h).argmax(1)];acc=np.mean(p==[r['answer'] for r in va]);print('validation',reg,acc,flush=True)
        if best is None or acc>best[0]:best=(acc,h)
    np.savez_compressed(ROOT/'checkpoints/change_model.npz',classes=np.array(classes),**dict(zip(('mu','sd','w','bias'),best[1])))
if __name__=='__main__':main()
