import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import read_jsonl,write_json
from src.change_model import load
from src.landcover import score
from train_change import features

def main():
    rows=read_jsonl('dataset/cdvqa/cdvqa_test.jsonl');m=load();x=features(rows,'test');p=m['classes'][score(x,tuple(m[k] for k in ('mu','sd','w','bias'))).argmax(1)];y=np.array([r['answer'] for r in rows]);out={'accuracy':float(np.mean(p==y)),'n':len(y),'per_answer_type':{}}
    for name,mask in [('yes_no',np.isin(y,['yes','no'])),('ratio',np.array([s[:1].isdigit() for s in y])),('class',~np.isin(y,['yes','no']) & np.array([not s[:1].isdigit() for s in y]))]:
        out['per_answer_type'][name]={'n':int(mask.sum()),'accuracy':float(np.mean(p[mask]==y[mask])) if mask.any() else None}
    # Compare against a question-only train-fitted baseline to expose language priors.
    from src.change_model import question_features
    from src.landcover import fit
    tr=read_jsonl('dataset/cdvqa/cdvqa_train.jsonl');import random
    pairs=sorted({r['pair_id'] for r in tr});random.Random(42).shuffle(pairs);val=set(pairs[:len(pairs)//10]);tr=[r for r in tr if r['pair_id'] not in val]
    z=np.stack([question_features(r['question']) for r in tr]);target=np.array([[r['answer']==c for c in m['classes']] for r in tr],np.float32)
    qhead=fit(z,target,50.);q=np.stack([question_features(r['question']) for r in rows]);out['question_only_baseline_accuracy']=float(np.mean(m['classes'][score(q,qhead).argmax(1)]==y))
    write_json('results/change_model.json',out);print(out,flush=True)
if __name__=='__main__':main()
