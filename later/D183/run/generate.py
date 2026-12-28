"""D183. dpy generate.py. Cached CPU generation; full causal verification before assignments.
See D34 write() for K/V scheme, D111-v for independent causal replay idea.
"""
import sys,os,time,math
sys.dont_write_bytecode=True
from design import *
assert P.cwd()==P(__file__).resolve().parent
assert sha('PREREG.md')==PRE and sha(WEIGHT)==WH
check('freeze.lock')
sys.path.insert(0,str(P.cwd().parents[1]))
from tools.common import load,Daughter,WDIR
from daughter import rms_norm
import torch
sys.stdout.reconfigure(line_buffering=True)
log=[]
def report(*parts):
    s=' '.join(map(str,parts)); log.append(s); print(s)
start=time.monotonic()
m=load(threads=1); W=m.W
assert P(WDIR)==WEIGHT.parent and torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
report('D183 EIM-1',timestamp(),'CPU',torch.__version__,m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
report('PREREG sha256',sha('PREREG.md'),'weight SHA256 before',sha(WEIGHT))
head='layers.0.heads.0'; stop=m.id['。']; opening=m.id['~']

class Cut(Daughter):
    def __init__(self): self.__dict__.update(vars(m))
    def forward(self,ids,cache=None):
        self.pages=ids
        return super().forward(ids,cache)
    def _scores(self,x,name,index):
        q=super()._scores(x,name,index)
        if name==head:
            pos=torch.arange(self.pages.shape[1]).expand_as(self.pages)
            keys=pos.masked_fill(self.pages!=opening,-1).cummax(1).values
            r,t=(self.pages==stop).nonzero(as_tuple=True)
            assert (keys[r,t]>=0).all()
            q[r,t,keys[r,t]]=-torch.inf
        return q
cut=Cut()

def batch(seeds,off,steps=96):
    b=len(seeds); width=m.c['width']; half=width//2; V=m.c['vocab']; root=math.sqrt(width)
    assert steps<=128
    gs=[torch.Generator().manual_seed(s) for s in seeds]
    names=[f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]
    ids=torch.full((b,steps+1),opening,dtype=torch.long); last=torch.zeros(b,dtype=torch.long)
    keys={n:torch.zeros(b,steps,width,dtype=m.embed.dtype) for n in names+['pointer']}
    vals={n:torch.empty_like(keys[n]) for n in names}
    def score(h,n,i,t):
        k=h@W[n+'.k'].T; q=h@W[n+'.q'].T
        keys[n][:,t,half:]=k[:,half:]
        if t+1<steps: keys[n][:,t+1,:half]=k[:,:half]
        return (keys[n][:,:t+1]@q.unsqueeze(2)).squeeze(2)/root+W[f'position.{i}'][t,:t+1]
    for t in range(steps):
        z=ids[:,t]; last[z==opening]=t; where=(z==stop).nonzero().flatten(); x=m.embed[z]
        for l in range(2):
            h=rms_norm(x); residual=0
            for i in range(2):
                n=names[l*2+i]; s=score(h,n,i,t)
                if off and n==head: s[where,last[where]]=-torch.inf
                vals[n][:,t]=h@W[n+'.v'].T
                residual=residual+(s.softmax(-1).unsqueeze(1)@vals[n][:,:t+1]).squeeze(1)@W[n+'.o'].T
            x=x+residual
            x=x+(rms_norm(x)@W[f'layers.{l}.first'].T).relu()@W[f'layers.{l}.second'].T
        h=rms_norm(x)
        logits=h@m.unembed.T+W['bias'][t]
        both=torch.cat([logits,score(h,'pointer',2,t)],1).softmax(1)
        lp=both[:,:V].scatter_add(1,ids[:,:t+1],both[:,V:]).log(); lp[:,1]=-torch.inf
        for row,(q,g) in enumerate(zip((lp/.85).softmax(1),gs)):
            ids[row,t+1]=torch.multinomial(q,1,generator=g)[0]
    return [m.decode(x) for x in ids.tolist()]

def causal(s,arm,t):
    g=torch.Generator().manual_seed(s); cache={}
    lp=arm.forward(torch.tensor([m.encode(t[:-1])]),cache)[0]; lp[:,1]=-torch.inf
    draws=[torch.multinomial(p,1,generator=g).item() for p in (lp/.85).softmax(1)]
    assert m.decode(draws)==t[1:],(s,type(arm).__name__)
    assert cache['copy'].sum()>0
    for i,ch in enumerate(t[:-1]):
        if ch=='。': assert (cache[head][0,i,t.rindex('~',0,i)].item()==0)==(arm is cut)
    return len(draws)

def free(row):
    s,ok,a,b=row
    for arm,t in zip([m,cut],[a,b]):
        for k in (80,len(t)-1): assert arm.generate('~',k,temperature=.85,seed=s)==t[:k+1]

def main():
    arch=D111/'candidates.jsonl'
    assert sha(arch)=='99f66a559f0ca18b3dc42e4a7dc8dd2009e0abe6477f7c4389a3ac4864a1a472'
    prev=rows(arch)[:8]; seeds=[x[0] for x in prev]
    for j in [0,1]: assert batch(seeds,j)==[x[2+j] for x in prev]
    report('D111 archived 8/8 pairs both arms exact 96 draws',sha(arch))
    p=m.generate('~',80,temperature=.85,seed=20261227)+'\n'
    assert p==(D111/'poem.txt').read_text(); save('poem.txt',p); report('Separate stock poem 20261227 SHA256',sha('poem.txt'))
    if not P('candidates.jsonl').exists():
        got=0; data=[]
        while got<N:
            n=min(128,N-got); seeds=range(START+len(data),START+len(data)+n)
            for s,a,b in zip(seeds,batch(seeds,0),batch(seeds,1),strict=True):
                if min(len(mask(a)),len(mask(b)))<73:
                    x,y=batch([s],0,128)[0],batch([s],1,128)[0]
                    assert x.startswith(a) and y.startswith(b); a,b=x,y
                ok=early(a,b); got+=int(ok); data.append(dumps([s,ok,a,b]))
            print('progress: eligible',got,'elapsed',round(time.monotonic()-start,1))
        save('candidates.jsonl',''.join(data))
    records,views=ledger()
    report('D34 scheme: ~ T=0.85 ON vs CUT L0H0 。 to last ~ blocked, pointer ON, raw 80 eligibility by 40, visible 73 of masked 96; extended pairs',sum(len(x[2])>97 for x in records))
    report('consecutive',START,'through',records[-1][0],'candidates',len(records),'retained',len(views),'excluded',len(records)-len(views),'ledger SHA256',sha('candidates.jsonl'))
    for row in records[:8]+records[-1:]: free(row)
    report('stock generate and independent masked generate exact 9/9 pairs, both lengths and arms')
    n=sum(causal(s,m,a)+causal(s,cut,b) for s,_,a,b in records)
    report('all causal prefix draws exactly replayed',f'{n}/{n}','and attention gates pass; elapsed',round(time.monotonic()-start,2))
    assert sha(WEIGHT)==WH
    report('weight SHA256 after generation',sha(WEIGHT))
    if not P('entropy.txt').exists(): save('entropy.txt',os.urandom(32).hex()+'\n')
    paper=schedule(views,int(P('entropy.txt').read_text(),16)); sheets=material(paper)
    for f,t in sheets.items(): save(f,t)
    if not P('generation.lock').exists():
        save('generation.txt','\n'.join(log)+'\n')
        seal('generation.lock',['freeze.lock','candidates.jsonl','poem.txt','generation.txt','entropy.txt',*sheets])
    else: print('replay',check('generation.lock'))
if __name__=='__main__':
    with torch.inference_mode(): main()
