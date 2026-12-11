import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
folders=("dataset/benv2_subset/s1","dataset/benv2_subset/s2","dataset/agriculture","dataset/cdvqa/images","previews/benv2_subset/s1","previews/benv2_subset/s2")
index={};ambiguous=set()
for folder in folders:
    for p in (ROOT/folder).iterdir():
        if not p.is_file() or p.suffix.lower() not in {".tif",".png"}:continue
        path=p.relative_to(ROOT).as_posix()
        if folder.startswith("previews/"):
            path=folder.replace("previews/","dataset/")+"/"+p.stem+".tif"
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h in index and index[h]!=path: ambiguous.add(h)
        else:index[h]=path
    print(folder,len(index),flush=True)
for h in ambiguous:index.pop(h,None)
(ROOT/"checkpoints/image_hashes.json").write_text(json.dumps(index),encoding="utf-8")
