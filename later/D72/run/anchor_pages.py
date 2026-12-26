"""D72: exact anchor pages by the unmodified Daughter.generate, saved locally."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json
from time import monotonic
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load, WDIR, poem

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def weights():
    got=digest(Path(WDIR)/'model.safetensors')
    assert got=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    return got

def pages(m):
    path=ROOT/'anchor_pages.json'
    if not path.exists():
        t=monotonic()
        txt=[]
        for i in range(1,201):
            txt.append(poem(m, i))
            if i%50==0: print('anchor via stock.generate',i,round(monotonic()-t,2),'s',flush=True)
        path.write_text(json.dumps(txt,ensure_ascii=False)+'\n')
    return json.loads(path.read_text())

if __name__=='__main__':
    print('weights start',weights(), 'PREREG',digest('PREREG.md'),flush=True)
    m=load(threads=1)
    a=pages(m)
    print('anchors n',len(a),'sha',digest('anchor_pages.json'),'weights end',weights(),flush=True)
