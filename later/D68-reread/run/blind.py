"""D68-reread. Use dpy blind.py prepare, dpy blind.py check, dpy blind.py lock.
No function here reads key.json. No model import. No source-key or results access.
"""
from pathlib import Path
import gzip, hashlib, datetime as dt, json, random, sys

HERE=Path.cwd()
assert Path(__file__).resolve().parent==HERE
SRC=Path('../20261225-xmas-D68')
ARMS=('stock','fork')
LAB=('stock (original weights)','fork (daughter-furnished, D68)')
COR=[SRC/f'{a}-poems.jsonl.gz' for a in ARMS]
WEIGHT=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
TARGET='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
BATCH,N,OLD=24,480,120
NB=N//BATCH

def now(): return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def digest(data): return hashlib.sha256(data).hexdigest()
def sha(p): return digest(Path(p).read_bytes())
def asbytes(obj): return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1)+'\n').encode()
def fresh(f,data):
    with open(f,'xb') as w: w.write(data)
def display(s): return s.replace('\n','⏎').replace(' ','␣')
def first():
    eligible=[]
    with gzip.open(COR[0],'rt') as a, gzip.open(COR[1],'rt') as b:
        for k,(s,f) in enumerate(zip(a,b,strict=True),68000001):
            if k>68040000: raise ValueError('extra records')
            items=[json.loads(x) for x in [s,f]]
            texts=[x['text'] for x in items]
            for j,x in enumerate(items):
                assert x['seed']==k and x['label']==LAB[j] and len(texts[j])==81 and texts[j][0]=='~'
            if len(eligible)<N and texts[0][1:41]!=texts[1][1:41]: eligible.append((k,texts))
    assert k==68040000 and len(eligible)==N
    return eligible

def make(seed,eligible):
    rng=random.Random(seed)
    x=list(range(OLD)); y=list(range(OLD,N)); rng.shuffle(x); rng.shuffle(y)
    data=[]; sheet=[]
    for b in range(NB):
        both=[]
        for c,pool,size in [('overlap',x,6),('extension',y,18)]:
            block=pool[b*size:(b+1)*size]
            rng.shuffle(block)
            for i,k in enumerate(block):
                j=int(i<size//2)
                s,ts=eligible[k]
                both.append((s,c,ARMS[j],ts[j]))
        rng.shuffle(both)
        for s,c,a,t in both:
            n=len(data)+1
            data.append(dict(n=n,batch=b+1,seed=s,cohort=c,arm=a))
            sheet.append(f'{n:03} {display(t)}\n')
    assert len(set(row['seed'] for row in data))==N and len(set(t.split(' ')[1] for t in sheet))==N
    return asbytes(dict(random_seed=seed,rows=data)),''.join(sheet).encode()

def prepare():
    assert not Path('key.json').exists()
    assert sha(WEIGHT)==TARGET
    seed=random.SystemRandom().getrandbits(192)
    key,sheet=make(seed,first())
    receipt=dict(date=now(),weights=sha(WEIGHT),prereg=sha('PREREG.md'),blind=sha('blind.py'),corpus=[sha(p) for p in COR],key=digest(key),sheet=digest(sheet),count=N)
    fresh('key.json',key);fresh('sheet.txt',sheet);fresh('construction.json',asbytes(receipt))
    print('Generated one label-free sheet. SHA256 commitments (key from memory, not read back):')
    print(asbytes(receipt).decode())

def marks(full):
    info=json.loads(Path('construction.json').read_bytes())
    assert sha('sheet.txt')==info['sheet'] and sha('blind.py')==info['blind']
    sheet=Path('sheet.txt').read_text().splitlines()
    assert len(sheet)==N
    allmarks=[]; files={}
    for b in range(NB):
        f=f'judgments-{b+1:02}.txt'
        if not full and not Path(f).exists(): break
        lines=Path(f).read_text().strip().splitlines()
        assert len(lines)==BATCH+1, f
        guesses=''.join(lines[-1].split())
        assert len(guesses)==BATCH and set(guesses)<=set('SF'), f
        for line,g in zip(lines[:-1],guesses,strict=True):
            n,m,w=line.split()
            expected=len(allmarks)+1
            assert int(n)==expected and m in ['0','1','2'],(expected,line)
            sid,t=sheet[expected-1].split(' ',1)
            assert int(sid)==expected and w in t,(expected,w)
            allmarks.append(dict(n=expected,mark=int(m),guess=g,witness=w))
        files[f]=sha(f)
    if full: assert len(allmarks)==N
    return allmarks,files

def lock():
    items,files=marks(True)
    log=dict(date=now(),commit=sha('construction.json'),files=files,marks=digest(asbytes(items)),prereg=sha('PREREG.md'))
    fresh('ratings.json',asbytes(items)); fresh('lock.json',asbytes(log))
    print('ALL judgments saved, no key opened. SHA256 lock',sha('lock.json'),log['date'],'ratings',log['marks'])

if __name__=='__main__':
    mode,=sys.argv[1:]
    if mode=='prepare': prepare()
    elif mode=='check': print('Validated through',len(marks(False)[0]),'without key')
    elif mode=='lock': lock()
    else: raise ValueError(mode)
