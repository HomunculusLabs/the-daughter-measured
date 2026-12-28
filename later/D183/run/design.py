from pathlib import Path as P
import json, hashlib, datetime, re, string, random, itertools
from collections import Counter
WEIGHT=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PRE='eeee85192a79c2d441174950b28686727435c7fdfb439bf2e51b8d5c79bfd91d'
D111=P('../20261227-burn-D111'); D34=P('../20261224-wave4-D34')
START,N=183270001,1152
SIG='。，？！/'
FMT='SEF'
ABC=string.ascii_letters+string.digits+''.join(chr(i) for i in range(0x410,0x510) if chr(i).isalpha())

def sha(f): return hashlib.sha256(P(f).read_bytes()).hexdigest()
def dumps(data): return json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
def read(f): return json.loads(P(f).read_bytes())
def rows(f): return [json.loads(x) for x in P(f).read_text().splitlines()]
def save(name,text):
    p=P(name); p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists(): assert p.read_bytes()==text.encode(),name
    else:
        with p.open('x') as w: w.write(text)

def timestamp(): return datetime.datetime.now().astimezone().isoformat(timespec='microseconds')
def seal(name,files):
    assert sha('PREREG.md')==PRE and sha(WEIGHT)==WH
    save(name,dumps(dict(at=timestamp(),files={str(f):sha(f) for f in files})))
    print('sealed',name,sha(name))

def check(name):
    t=read(name)
    for f,h in t['files'].items(): assert sha(f)==h,f
    return t['at']

def mask(t):
    assert t.startswith('~')
    s=[]
    for c in t:
        if c in '~ \n':
            if s and s[-1] not in SIG: s.append('/')
        else: s.append(c)
    a=''.join(s).rstrip('/')
    b=re.sub('([。，？！])/',r'\1',re.sub('[~ \n]+','/',t)).strip('/')
    assert a==b and all(c in SIG or '\u4e00'<=c<='\u9fff' for c in a)
    return a

def first(x,y): return next((i for i,(a,b) in enumerate(zip(x,y),1) if a!=b),None)

def early(a,b):
    m,n=mask(a[:81]),mask(b[:81]); assert min(len(m),len(n))>=40
    return m[:40]!=n[:40]

def ledger():
    records=rows('candidates.jsonl'); views={}
    for k,(s,ok,a,b) in enumerate(records):
        assert s==START+k and min(len(a),len(b))>=97
        x,y=mask(a)[:73],mask(b)[:73]; assert len(x)==len(y)==73
        assert early(a,b)==ok==(x[:40]!=y[:40])
        if ok: views[s]=(x,y,first(x,y))
    assert records[-1][1] and len(views)==N
    return records,views

def skeleton(t): return ''.join(c if c in SIG else 'x' for c in t)

def recode(x,y,rng):
    src=sorted(set(x+y)-set(SIG)); glyphs=list(ABC[:len(src)]); rng.shuffle(glyphs)
    mp=dict(zip(src,glyphs,strict=True)); assert len(set(mp.values()))==len(src) and not set(SIG)&set(glyphs)
    a,b=x.translate(str.maketrans(mp)),y.translate(str.maketrans(mp))
    rev=str.maketrans({v:k for k,v in mp.items()})
    assert (a+b).translate(rev)==x+y and skeleton(a+b)==skeleton(x+y) and first(a,b)==first(x,y)
    assert not set(a+b)&set(src)
    return a,b

def schedule(views,entropy):
    rng=random.Random(entropy); seeds=sorted(views); rng.shuffle(seeds)
    paper={k:[] for k in '123abc'}
    for group,samp in [('123',seeds),('abc',seeds[:192])]:
        for idx in range(0,len(samp),192):
            cells=list(itertools.product(itertools.permutations(FMT),itertools.product('AB',repeat=3)))*4
            rng.shuffle(cells)
            for seed,(permutation,sides) in zip(samp[idx:idx+192],cells,strict=True):
                x,y,d=views[seed]; displays={'S':(skeleton(x),skeleton(y)),'E':recode(x,y,rng),'F':(x,y)}
                for k,f,c in zip(group,permutation,sides,strict=True):
                    a,b=displays[f]; a,b=(a,b) if c=='B' else (b,a)
                    paper[k].append((seed,c,f,d,a,b))
    for k,sheet in paper.items():
        rng.shuffle(sheet); assert len(set(x[0] for x in sheet))==len(sheet)
        assert set(Counter((f,c) for s,c,f,*_ in sheet).values())=={len(sheet)//6}
    return paper

def material(paper):
    out={}; key={}
    for k,sheet in paper.items():
        key[k]=[[s,c,f] for s,c,f,*_ in sheet]
        if k.isdigit():
            out[f'cpu{k}/sheet.jsonl']=''.join(dumps([i,f,d,a,b]) for i,(s,c,f,d,a,b) in enumerate(sheet,1))
        else:
            for j in range(8):
                out[f'eye{k}/page{j+1}.txt']=''.join(f'{i:03d} {f} d={d}\nA {a}\nB {b}\n' for i,(s,c,f,d,a,b) in enumerate(sheet[24*j:24*j+24],24*j+1))
    out['key.json']=dumps(key); return out
