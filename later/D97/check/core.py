"""D97-v independent forward. Integrates batches of left-to-right streams,
with support for branching and sharing a single stream's history. Log partition
computed after pointer scatter and temperature. No D97 code imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os,time,hashlib,math,gzip,contextlib,traceback
origin=time.monotonic()
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D97-v'
src=here.parent/'20261225-burn-D97'
archive=here.parent/'20261225-wave7-D52'/'corpus.txt.gz'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR, Daughter
import torch as t
from torch.nn.functional import linear
assert os.nice(0)>=15
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
t.set_num_threads(1)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
weights=Path(WDIR)/'model.safetensors'
ref='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='8727066fe97324ec59ea857e71e23253791892bd7632ab4efe02817b416aba3f'
@contextlib.contextmanager
def log(label):
    with open(here/'output.txt','a',encoding='utf8',buffering=1) as f, contextlib.redirect_stdout(f):
        print('\nIndependent verification 2026-12-25 D97-v',label,'PREREG.md',sha('PREREG.md'))
        assert sha('PREREG.md')==reg
        print('weights before',sha(weights),'cpu threads',t.get_num_threads(),'nice',os.nice(0))
        assert sha(weights)==ref
        try:
            yield
        except BaseException:
            traceback.print_exc(file=f)
            raise
        finally:
            print('weights after',sha(weights),'PREREG.md after',sha('PREREG.md'))
            assert sha(weights)==ref and sha('PREREG.md')==reg
        clock(label+' finished')
def clock(msg):print(msg,'wall seconds %.2f'%(time.monotonic()-origin),flush=True)
def seed(i):return t.Generator(device='cpu').manual_seed(i)
assert sha(weights)==ref
m=load(threads=1)
w=m.W
v=m.vocab
idx=m.id
C=idx['貓']; A=idx['＊']; T=.85; S=9700001; N=1024; L=80
assert (idx['~'],A)==(0,1)
assert m.embed.device.type=='cpu' and m.embed.dtype==t.float64
census=(w['bias'][0].exp()*(57714/384)).round().long()-1
D=t.tensor([i for i,ch in enumerate(v) if ch.isalpha() and census[i]>0])
M=len(D)
assert M==374 and all(0x4e00<=ord(v[d])<=0x9fff for d in D)
assert census.sum()==57330 and {v[k] for k in (census==0).nonzero().flatten()}==set('貓幸')
assert (w['bias'][0]==w['bias']).all()
J=t.arange(M)
def j(ch):return D.tolist().index(idx[ch])
X=w['descriptors'].T
# Differences to existing cat: no replacement of the word vectors or bias.
G=X.index_select(0,D)-X[C]
tag=G.clone(); tag[:,96:]=0
features=t.stack([G,tag,G-tag])
E=m.embed[C]+linear(features,w['input.meaning'])
U=m.unembed[C]+linear(features,w['output.meaning'])
def copy_model(ch,mode):
    z=dict(w); z['descriptors']=w['descriptors'].clone()
    rows=[slice(None),slice(96),slice(96,None)][mode]
    z['descriptors'][rows,C]=X[idx[ch],rows]
    f=Daughter(z,dict(config=m.c,vocab=v))
    a=j(ch)
    assert (f.embed[C]-E[mode,a]).abs().max()<1e-12 and (f.unembed[C]-U[mode,a]).abs().max()<1e-12
    return f
def stock(f,ids):
    u=f.forward(ids)/T; u[...,A]=-t.inf
    return u.log_softmax(-1)
def old_poems():
    with gzip.open(archive,'rt',encoding='utf8') as f:
        mat=t.tensor([m.encode(line.rstrip('\n').replace('⏎','\n')) for line in f])
    assert mat.shape==(4000,L+1) and not (mat==A).any()
    return mat

def norm(x):return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
# Unnormalized sampler probabilities: form word + pointer weights BEFORE
# normalization; exponentiate once to combine repeated token ids. No joint
# partition needed because it cancels inside the final sampling softmax.
def combine(word,ptr,ids):
    word=word.exp()
    word.scatter_add_(1,ids,ptr.exp())
    word[:,A]=0
    return word.pow_(1/T)
heads=[['layers.%d.heads.%d'%(l,h) for h in range(2)] for l in range(2)]+[['pointer']]
proj=[t.cat([w[n+'.'+a] for n in ns for a in ('qkv' if len(ns)==2 else 'qk')]) for ns in heads]
out=[t.cat([w[n+'.o'] for n in ns],1) for ns in heads[:2]]

class Cache:
    def __init__(self,batch):
        self.past=t.zeros(5,batch,L+2,128)
        self.values=t.empty(4,batch,L+2,128)
        self.end=0
    def step(self,ids,end_emb=None,end_u=None,parent=None):
        # Normal write of the shared left-to-right history, or read-only
        # branch with altered current token. No moving data across experiments.
        i=self.end; b=len(ids); assert ids.size(1)==i+1
        branch=end_emb is not None
        x=m.embed[ids[:,-1]] if not branch else end_emb
        for l,names in enumerate(heads):
            r=norm(x); arr=linear(r,proj[l]).split(128,dim=1); ctx=[]
            for h,_ in enumerate(names):
                g=2*l+h
                q,k=arr[3*h:3*h+2]
                keys=self.past[g]; pos=w['position.%d'%(h if l<2 else 2)][i,:i+1]
                if branch:
                    prev=keys[:,:i]
                    if parent is None:
                        dot=linear(q,prev[0]); left=keys[0,i,:64]
                    else:
                        dot=t.bmm(prev[parent],q[:,:,None]).squeeze(2); left=keys[parent,i,:64]
                    now=(q[:,:64]*left+q[:,64:]*k[:,64:]).sum(1,keepdim=True)
                    scr=t.cat((dot,now),1)
                else:
                    keys[:,i,64:]=k[:,64:]; keys[:,i+1,:64]=k[:,:64]
                    scr=t.bmm(keys[:,:i+1],q[:,:,None]).squeeze(2)
                score=scr*(128**-.5)+pos
                if l==2:
                    word=linear(r,m.unembed,w['bias'][i])
                    if end_u is not None: word[:,C]=(r*end_u).sum(1)+w['bias'][i,C]
                    if not branch:self.end+=1
                    return combine(word,score,ids),r,word
                prob=score.softmax(-1); val=arr[3*h+2]; past=self.values[g]
                if not branch:
                    past[:,i]=val
                    context=t.bmm(prob[:,None],past[:,:i+1]).squeeze(1)
                else:
                    if parent is None:context=prob[:,:i]@past[0,:i]
                    else:context=t.bmm(prob[:,None,:i],past[:,:i][parent]).squeeze(1)
                    context=context+prob[:,i:]*val
                ctx.append(context)
            x=x+linear(t.cat(ctx,dim=1),out[l])
            x=x+linear(linear(norm(x),w['layers.%d.first'%l]).relu(),w['layers.%d.second'%l])

def generate():
    fresh=t.zeros((N,L+1),dtype=t.long)
    # Short-lived state stored only in RAM. Keep just the sampled text for
    # subsequent scripts, never tensors from the model.
    for base in range(0,N,128):
        seq=fresh[base:base+128]; cache=Cache(len(seq)); rng=[seed(S+base+g) for g in range(len(seq))]
        for i in range(L):
            a,_,_=cache.step(seq[:,:i+1])
            for ix,g in enumerate(rng): seq[ix,i+1]=t.multinomial(a[ix]/a[ix].sum(),1,generator=g)
        clock('fresh through %d'%(base+len(seq)))
    return fresh

def read_new():
    p=Path('fresh.txt')
    assert sha(p) in Path('output.txt').read_text()
    seq=t.tensor([m.encode(row.replace('⏎','\n')) for row in p.read_text().split('\n') if row])
    assert seq.shape==(N,L+1) and not ((seq==C)|(seq==A)).any()
    return seq

def probes():
    audit=(src/'output.txt').read_text().splitlines()
    for left,d,y in [('~我','愛','你')]+[('~',a,b) for a,b in zip('聽名歲花我','見字月兒愛')]:
        pairs={}
        for typ,z in [('stock',m),('real',m)]+[(s,copy_model(d,i)) for i,s in enumerate(['full','tag','sound'])]:
            char=d if typ=='real' else '貓'
            p=stock(z,t.tensor([m.encode(left+char)])).exp()[0]
            a,b=float(p[-2,idx[char]]),float(p[-1,idx[y]])
            pairs[typ]=a*b
            num=[f'{a:.9g}',f'{b:.9g}',f'{100*b:.4f}%',f'{a*b:.9g}']
            line=next(l for l in audit if l.startswith(d+' '+typ+' '))
            assert all(x in line for x in num), (line,num)
            print('probe',d,typ,left+char+'→'+y,'left, right (%), joint:',*num)
            if d=='愛':
                alt=stock(z,t.tensor([m.encode('~我的')])).exp()[0,-1,idx[char]].item()
                print(typ,'愛 ~我/~我的=%.4f'%(a/alt))
                assert any(l.startswith('  '+typ+' ') and f'~我/~我的={a/alt:.4f}x' in l for l in audit)
        print(d,'full/stock joint %.4f'%(pairs['full']/pairs['stock']))
        assert any(l.startswith(d+' full/stock') and f"joint={pairs['full']/pairs['stock']:.4f}x" in l for l in audit)

if __name__=='__main__':
    with log('stock, in-memory probes and generation'):
        print('D97',N,'poems',S,'..',S+N-1,'bare ~ plus',L,'at',T,'candidate prefixes',N*L,'D52 4000')
        print('census',int(census.sum()),'貓 count',int(census[C]),'donors',M,'full cards',len(t.unique(X[D],dim=0)),'rows 0–95 tag 96–127 sound')
        probes()
        old=old_poems()
        print('D52 digest',sha(archive)); assert sha(archive) in (src/'output.txt').read_text()
        for r in [0,1999,3999,128]:assert m.generate('~',L,T,5200001+r)==m.decode(old[r].tolist())
        print('archived seeds 3/3 plus extra matched')
        assert m.generate('~',L,T,20261225)+'\n'==(src/'poem.txt').read_text()
        print('stock ritual seed 20261225 matched')
        fresh=generate()
        for r in [0,193,417,589,813,N-1,19,22]:assert m.generate('~',L,T,S+r)==m.decode(fresh[r].tolist())
        print('stock.generate 6/6 plus extras matched; fresh containing cat',int((fresh==C).any(1).sum()))
        assert not (fresh==C).any()
        p=here/'fresh.txt'
        p.write_text(''.join(m.decode(row).replace('\n','⏎')+'\n' for row in fresh.tolist()))
        print('fresh.txt sha256',sha(p))
        assert t.equal(read_new(),fresh)
