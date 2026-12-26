"""D49 audit. No functions from the target run. All paths external to the audit are read only."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
import math,hashlib,itertools,re,gzip,json
from datetime import datetime
H=Path.cwd(); R=H.parent; X=R/'20261225-wave7-D49'; CACHE=X/'cache'; D15=R/'20261224-wave2-D15'
VAULT=Path('~/Documents/Main Vault/50-59 Action/50 - Active Projects/Daughter EIM1')
NOTE=VAULT/'Briefs/D49 - steering her into rhyme.md'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def hashof(p): return hashlib.sha256(p.read_bytes()).hexdigest()
sys.path[:0]=[str(R.parent),str(D15)]
from tools.common import load,Daughter
import torch as T
T.set_grad_enabled(False)
T.set_num_threads(1)
F=T.float64
assert hashof(W)==SHA
m=load(threads=1)
V=m.vocab; I=m.id
SPECIAL='~＊。，？！\n '; CLOSE='~。？！\n'
CH=[c for c in V if c not in SPECIAL]; words=T.tensor([I[c] for c in CH]); cl=T.tensor([I[c] for c in CLOSE]); isword=T.zeros(len(V),dtype=T.bool); isword[words]=True
# Read D15's external pronunciation coding only for the original 18-class comparison.
from sounds import load_table
pinyin=load_table(); PY={c:d['r18'] for c,d in pinyin.items()}
sheet={}
for ln in (D15/'sheet.tsv').read_text().splitlines()[1:]:
    c,_,_,sounds=ln.split('\t'); c={'⏎':'\n','␣':' '}.get(c,c)
    rr=[int(i) for i,x in (u.split(':') for u in sounds.split()) if 96<=int(i)<=114 and float(x)==1]
    assert len(rr)<=1
    sheet[c]=rr[0] if rr else -1
assert set(sheet)==set(V)
row=T.tensor([sheet[c] for c in V]); mates=(row[:,None]==row[None,:]) & (row[:,None]>=0) & ~T.eye(len(V),dtype=T.bool)
def rh(a,b): return a!=b and sheet[a]>=0 and sheet[a]==sheet[b]
def cls(a,b): return a!=b and PY[a]==PY[b]
assert all(int(m.W['descriptors'][96:115,I[c]].argmax())+96==sheet[c] for c in CH if sheet[c]>=0)
class PointOff(Daughter):
    def _scores(self,x,name,index):
        s=super()._scores(x,name,index)
        return T.full_like(s,-T.inf) if name=='pointer' else s

def new(k=1,off=False):
    w={key:t.clone() for key,t in m.W.items()}; w['descriptors'][96:115,:]*=k
    return (PointOff if off else Daughter)(w,{'config':m.c,'vocab':V})

def arm(name): return T.load(CACHE/f'arm-{name}.pt',weights_only=True,map_location='cpu')
def poems(name):
    with gzip.open(CACHE/f'poems-{name}.tsv.gz','rt') as f:
        return [(int(i),s.replace('⏎','\n')) for i,s in (l.rstrip('\n').split('\t') for l in f)]
def text15(): return (D15/'corpus.txt').read_text().replace('⏎','\r').rstrip('\n').split('\n')
def d15(): return [s.replace('\r','\n') for s in text15()]
def d28():
    with gzip.open(R/'20261224-wave4-D28/cache/poems-INTACT.tsv.gz','rt') as f:
        return [(int(p[0]),p[1].replace('⏎','\n')) for p in (s.rstrip('\n').split('\t') for s in f)]
def donors(off=False):
    for path,seed in [('wave6-D47/poems-fresh',4700001),('wave5-D42/poems',4200001),('wave5-D42/poems-fresh',4210001)]:
        with gzip.open(R/('20261224-'+path+('-off' if off else '-on')+'.jsonl.gz'),'rt') as f:
            a=[json.loads(l) for l in itertools.islice(f,10000)]; assert len(a)==10000
            yield seed,a

def lines(s,soft=False):
    # split on completed boundaries only; match offsets back to original poem
    end='[~。？！\n， ]' if soft else '[~。？！\n]'; last=1; stanza=[]; out=[]
    for mark in re.finditer(end,s[1:]):
        stop=mark.start()+1; chunk=s[last:stop].lstrip('， '); last=stop+1
        if chunk:
            tok=chunk.replace('，','').replace(' ',''); t=stop-1-(len(chunk)-len(chunk.rstrip('， ')))
            assert s[t]==tok[-1]
            stanza.append((tok,t,mark.group(),len(tok)==len(chunk)))
        if mark.group()=='~' and stanza: out.append(stanza); stanza=[]
    if stanza: out.append(stanza)
    return out

def gen(salt): return T.Generator().manual_seed(20261225+salt)
def weights(n,salt,reps=10000,batch=200):
    g=gen(salt)
    for _ in range(reps//batch):
        chosen=T.randint(n,(batch,n),generator=g)+T.arange(batch)[:,None]*n
        yield T.bincount(chosen.flatten(),minlength=batch*n).reshape(batch,n).double()
def ci(vec,lo=.025): return [float(x) for x in T.quantile(vec.double(),T.tensor([lo,1-lo],dtype=F))]
def tri(est,samples,fmt='.3f',mult=1):
    a,b=ci(samples); return f'{est*mult:{fmt}} [{a*mult:{fmt}}, {b*mult:{fmt}}]'
def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
def setup(file):
    sys.stdout=open(H/file,'w',buffering=1); print(stamp(),file,'sha256 start',hashof(W),'threads',T.get_num_threads())
def finish():
    assert hashof(W)==SHA
    print(stamp(),'sha256 end',hashof(W),'DONE')
if __name__=='__main__':
    print(stamp(),T.__version__,T.get_num_threads(),len(CH),len(d15()),len(d28()),len(poems('STOCK')),len(arm('STOCK')['rec']),hashof(W))
    print('max values',m.W['descriptors'][96:115].amax(0).unique().tolist()[:12]); print('no row',[(c,float(m.W['descriptors'][96:115,I[c]].max())) for c in CH if sheet[c]<0])
