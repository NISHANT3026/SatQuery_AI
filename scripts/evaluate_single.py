import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import write_json
from src.single_model import load
from src.landcover import score
from train_single import examples,boxes,box_target,ious

def main():
    m=load();out={}
    for task in ('binary','mcq','grounding'):
        rows,x=examples('test',task);pred=score(x,tuple(m[task+'_'+k] for k in ('mu','sd','w','bias')))
        if task=='grounding':v=ious(boxes(pred,rows),box_target(rows));measure=lambda z:{'mean_iou':float(z.mean()),'acc_iou_50':float((z>=.5).mean()),'n':len(z)}
        else:v=m[task+'_classes'][pred.argmax(1)]==[r['answer'] for r in rows];measure=lambda z:{'accuracy':float(z.mean()),'n':len(z)}
        out[task]=measure(v)
        for key in ('country','category'):
            out[task]['per_'+key]={str(c):measure(v[np.array([r[key]==c for r in rows])]) for c in sorted({r[key] for r in rows},key=str)}
        print(task,measure(v),flush=True)
    write_json('results/single_model.json',out)
if __name__=='__main__':main()
