"""Run as dpy reader.py 1 (then 2, 3). Fresh stateless process per sheet.
Only data inputs: calibration.json, that session's own anonymized sheet.
"""
import sys,os,json,hashlib,datetime
from pathlib import Path
sys.dont_write_bytecode=True
from features import score

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='microseconds')
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
assert len(sys.argv)==2 and sys.argv[1] in ('1','2','3') and os.nice(0)>=15
start=now(); here=Path('cpu'+sys.argv[1]); cal=Path('calibration.json'); sheet=here/'sheet.jsonl'
model=json.loads(cal.read_bytes()); choices=[]
for i,line in enumerate(sheet.read_text().splitlines(),1):
    idx,f,d,a,b=json.loads(line); assert i==idx and 1<=d<=40 and len(a)==len(b)==73
    s=score(a,b,d,f,model)
    choices.append(f'{idx} {"A" if s>=0 else "B"} {s!r}\n')
assert len(choices)==1152
ans=here/'responses.txt'; data=''.join(choices)
if ans.exists():
    assert ans.read_text()==data; print('Reproduced',here,len(choices),sha(ans))
else:
    with ans.open('x') as w: w.write(data)
    done=dict(start=start,end=now(),pid=os.getpid(),files={str(x):sha(x) for x in [cal,sheet,ans,Path('features.py'),Path('reader.py')]})
    with (here/'reader.lock').open('x') as w: json.dump(done,w,sort_keys=True)
    print('Sealed statistical session',here,len(choices),sha(ans))
