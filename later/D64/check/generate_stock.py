"""D64 verification: deliberately use unbatched reference, no historical sampler."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import re, time, json, hashlib, os
from collections import Counter, defaultdict
here=Path(__file__).resolve().parent
assert here==Path.cwd()
sys.path.insert(0,str(here.parent.parent))
from tools.common import load, WDIR
import torch

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def prompts(run):
    txt=(here.parent/run/'PREREG.md').read_text()
    rows=[]
    for line in txt.splitlines():
        if re.match(r'^\| `\d{3}-[a-c]`',line):
            fields=re.findall('`([^`]+)`',line)
            r,c=[s.replace('⏎','\n') for s in fields if s.startswith('~')]
            rows.append((fields[0],int(fields[1]),r,c))
    assert len(rows)==24
    return rows

def intact(rows):
    groups=defaultdict(list)
    for i,(pid,_,r,_) in enumerate(rows):
        if len(r)==21: groups[pid[-1]].append(i)
    intact_controls={}
    segments=lambda r: re.findall('[^。，~\n]+[。，\n]',r)
    for group in groups.values():
        parts=[segments(rows[j][2]) for j in group]
        assert all(len(x)==4 and all(len(s)==5 for s in x) for x in parts)
        for k,i in enumerate(group):
            intact_controls[i]='~'+''.join(parts[(k+d)%len(parts)][d] for d in range(4))
    assert len(intact_controls)==23
    assert Counter(p for i in intact_controls for p in segments(rows[i][2]))==Counter(p for r in intact_controls.values() for p in segments(r))
    return intact_controls

def cases(rows):
    for group,base in [('anchor',4801),('E1',480000),('fresh',640000)]:
        for i,(_,target,r,c) in enumerate(rows):
            for j in range(10):
                seed=base+j+(100*i if group!='anchor' else 0)
                for arm,prime in [('R',r),('C',c)]: yield group,i,j,arm,seed,prime,target
    for i,r in sorted(intact(rows).items()):
        for j in range(10): yield 'E2',i,j,'Cx',480000+100*i+j,r,None
    for j in range(240): yield 'U',-1,j,'U',48001+j,'~',None

def main():
    start=time.monotonic()
    w=Path(WDIR)/'model.safetensors'
    ws=digest(w)
    assert ws=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    print('Verifier PREREG.md sha256',digest(here/'PREREG.md'),'weights pre',ws,flush=True)
    m=load(threads=1)
    print('stock model',torch.__version__,torch.get_num_threads(),'threads; nice',os.nice(0),'dtype',m.embed.dtype,'device',m.embed.device,flush=True)
    assert m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1
    rows=prompts('20261225-neon1-D48')
    assert rows==prompts('20261225-xmas-D64')
    jobs=list(cases(rows))
    assert len(jobs)==1910 and len({(p,s) for _,_,_,_,s,p,_ in jobs})==len(jobs)
    out=here/'stock.jsonl'
    with torch.inference_mode(),out.open('w',encoding='utf-8') as f:
        for n,job in enumerate(jobs,1):
            group,i,j,arm,seed,prime,target=job
            assert 1 not in m.encode(prime) and len(prime)+80<=m.c['period']
            entire=m.generate(prime,80,temperature=0.85,seed=seed)
            assert 1 not in m.encode(entire) and len(entire)==len(prime)+80 and entire.startswith(prime)
            print(json.dumps([*job,entire[len(prime):]],ensure_ascii=False),file=f)
            if n%100==0 or n in (1,10,len(jobs)):
                f.flush(); print(f'Stock {n}/{len(jobs)} elapsed={time.monotonic()-start:.2f}s',flush=True)
    print('No unknown tokens, stock sha256',digest(out),flush=True)
    print('weights post',digest(w),flush=True); assert digest(w)==ws

if __name__=='__main__': main()
