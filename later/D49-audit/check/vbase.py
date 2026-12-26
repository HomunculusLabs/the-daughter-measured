"""Read-only common data paths. Never imports D49 or D49-audit. Run from this directory only, under dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,gzip,json,math,re,itertools,time
from collections import Counter,defaultdict
from datetime import datetime
here=Path.cwd()
assert here.name=='20261225-burn-D49-audit-v'
runs=here.parent
A=runs/'20261225-burn-D49-audit'
D=runs/'20261225-wave7-D49'; C=D/'cache'; phon=runs/'20261224-wave2-D15'
N=Path('Briefs/D49 - steering her into rhyme.md')
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
hashfile=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert hashfile(W)==expected
sys.path.insert(0,str(runs.parent))
from tools.common import load,Daughter
import torch as T
T.set_grad_enabled(False);M=load(threads=1); V=M.vocab; ids=M.id
F=T.float64
letters=[i for i,x in enumerate(V) if x not in '＊~。，？！ \n']
closers=[ids[x] for x in '~。？！\n']
R={}
for s in (phon/'sheet.tsv').read_text().splitlines()[1:]:
    c,_,_,p=s.split('\t');c={'␣':' ','⏎':'\n'}.get(c,c)
    rows=[int(x) for x,y in re.findall(r'(\d+):([\d.]+)',p) if 96<=int(x)<=114 and float(y)==1.]
    assert len(rows)<=1
    R[c]=next(iter(rows),-1)
assert set(R)==set(V)
family=T.tensor([R[c] for c in V]); match=(family.unsqueeze(0)==family.unsqueeze(1)) & (family>=0)
match.fill_diagonal_(False)
def same(c,d):return c!=d and R[c]==R[d] and R[c]>=0
def receipt(name):
    global start
    start=time.monotonic();sys.stdout=(here/name).open('w',buffering=1)
    print(name,datetime.now().astimezone().isoformat(),'threads',T.get_num_threads(),'torch',T.__version__,hashfile(W))
def done():
    print('DONE',datetime.now().astimezone().isoformat(),round(time.monotonic()-start,2),'seconds',hashfile(W)); assert hashfile(W)==expected
def raw(name):
    with gzip.open(C/f'poems-{name}.tsv.gz','rt') as f:
        for line in f:
            n,s=line.rstrip('\n').split('\t');yield int(n),s.replace('⏎','\n')
def cache(arm,typ='arm'):return T.load(C/f'{typ}-{arm}.pt',map_location='cpu',weights_only=True)
def stanzas(s,soft=False):
    # generator returns lists of (cleaned content, offset of last character, normalized punctuation, clean for sheet)
    start=1; line=[]; stanza=[];clean=True
    for i,c in enumerate(s[1:],1):
        if c in ('~。？！\n， ' if soft else '~。？！\n'):
            if line: stanza.append((''.join(line),end,c if c in '。？！' else '。',clean))
            line=[];clean=True
            if c=='~':
                if stanza:yield stanza
                stanza=[]
        elif c in '， ':
            if line:clean=False
        else:
            line.append(c);end=i
    if stanza:yield stanza
def rng(seed):return T.Generator().manual_seed(seed)
def resample(n,salt,count=10000):
    # use identical generator stream for exact audit of rounding; draw counts by a different aggregation
    g=rng(20261225+salt)
    w=T.zeros((count+1,n),dtype=F);w[0,:]=1
    for z in w[1:].split(200):
        x=T.randint(n,z.shape,generator=g); z.scatter_add_(1,x,T.ones_like(z))
    return w
def bounds(v,alpha=.025):return [v[0].item()]+T.quantile(v[1:],T.tensor([alpha,1-alpha],dtype=F)).tolist()
def show(v,fmt='.3f',scale=1,alpha=.025):
    xx=[format(k*scale,fmt) for k in bounds(v,alpha)]
    return xx[0]+' ['+', '.join(xx[1:])+']'
