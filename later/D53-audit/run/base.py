"""Local helpers. No imports from the study under audit."""
import sys, gzip, json, hashlib, time, os, math
from pathlib import Path
sys.dont_write_bytecode=True
import torch as T
T.set_num_threads(1); T.set_grad_enabled(False)
D=Path('../20261225-wave7-D53'); LAN=Path('../..').resolve(); root=Path.home()/'Projects/daughter-eim1'
S=Path('../20261225-wave7-D52'); sheet=Path('../20261224-wave2-D15/sheet.tsv')
note=Path.home()/'Documents/Main Vault/Briefs/D53 - what brings the cat.md'
sys.path.insert(0,str(LAN))
from tools.common import load, WDIR
WEIGHT=Path(WDIR)/'model.safetensors'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
stocksha='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert digest(WEIGHT)==stocksha
m=load(threads=1); W=m.W; V=m.vocab; I=m.id; cat=I['貓']; L=len(V); assert L==384
T0=time.time(); SEED=20261225; start=53000001; dbl=T.float64
names=('aging','kinship','time','winter','wine'); chars=['白髮老霜絲頭','姊妹姐娘女親家','年歲昔今','冬雪寒','酒滴醉']; marks='~。，？！\n '
word=T.tensor([c not in marks+'貓＊' for c in V]); words=word.nonzero().view(-1); groups=[[I[c] for c in cs] for cs in chars]; others=[v for v in words.tolist() if V[v] not in ''.join(chars)]
rows=W['descriptors'][:96]>.4; where=rows[76]
def rng(seed=SEED):return T.Generator().manual_seed(seed)
def data(f):
    with gzip.open(f,'rt',encoding='utf8') as z: return list(map(json.loads,z))
def encode(ps):
    return T.tensor([list(map(I.__getitem__,p)) for p in ps],dtype=T.long)
def sample():
    p=data(D/'poems.jsonl.gz'); x=encode(p); assert x.shape==(290000,81) and not (x[:,0]!=0).any() and not (x==1).any()
    raw=T.load(D/'odds.pt',weights_only=True,map_location='cpu').double(); assert raw.shape==x[:,1:].shape and raw.min()>0 and raw.max()<1
    flags=x[:,1:]==cat; free=~flags.any(1); h=raw.clone(); h[(x[:,:80]==cat).cummax(1).values]=0
    return p,x,free,raw,h
def neighbour(freq):
    cnt=freq.tolist(); pool=[i for i in others if cnt[i]>0]; return {a:sorted([b for b in pool if b!=a],key=lambda b:abs(math.log(cnt[b]/cnt[a])))[:20] for a in words.tolist() if cnt[a]}
def shadows(ids,near,offset):
    q=T.randint(20,(len(ids),40000),generator=rng(SEED+offset)); a=T.tensor([near[x] for x in ids]).gather(1,q).T
    no_repeat=T.ones(len(a),dtype=T.bool)
    for j in range(1,len(ids)):no_repeat &= ~(a[:,:j]==a[:,j,None]).any(1)
    a=a[no_repeat][:10000]; assert len(a)==10000
    return a
def stamp(msg):print(f'{time.time()-T0:.1f}s {msg}',flush=True)
