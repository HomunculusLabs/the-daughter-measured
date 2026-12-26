"""Independent D75-v trajectories: fuse projections, precompute layer-zero tables.
Only outputs in this directory. Run with campaign dpy samples.py.
"""
import sys
sys.dont_write_bytecode=True
import ast, hashlib, json, os, time
from pathlib import Path
import torch as t
from torch.nn.functional import linear
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
model_file=Path(WDIR)/'model.safetensors'
D75=Path('../20261225-burn-D75')
EXPECTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
H='layers.1.heads.1'

def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def say(*args):
    line=' '.join(map(str,args))
    with open('output.txt','a') as out: print(line,file=out)
    print(line,flush=True)

def gate(stage):
    sha=digest(model_file)
    say(stage,'elapsed %.1fs'%(time.monotonic()-start),'stock',sha,'config',digest(Path(WDIR)/'config.json'),'PREREG',digest('PREREG.md'))
    assert sha==EXPECTED and digest('PREREG.md')=='3490095e798e0bc88ccbfcfbc08e6fb6b9062ad6261642d39824757b6d25b20f'
    assert digest(Path(WDIR)/'config.json')=='36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'

def setup():
    m=load(threads=1); z=load(threads=1)
    z.W[H+'.o'].zero_()
    assert m.W[H+'.o'].norm()>0 and m.embed.device.type=='cpu' and t.get_num_threads()==1 and m.embed.dtype==t.float64
    say('cpu',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
    return m,z

def stems():
    # Literal from the older D44 experiment (no import of the other workers' code).
    source=ast.parse(Path('../20261224-neon1-D44/analyze.py').read_text())
    return next(ast.literal_eval(x.value) for x in source.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='A1_PREFIXES')

def rn(x):return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)

class Sampling:
    def __init__(self,m):
        self.m=m
        self.C=m.c['width'];self.w=m.W
        def stack(prefix, fields):return t.cat([self.w[prefix+'.'+k] for k in fields])
        self.emb_qkv=linear(rn(m.embed),t.cat([stack('layers.0.heads.'+str(h),'qkv') for h in (0,1)]))
        self.hi=t.cat([stack('layers.1.heads.'+str(h),'qkv') for h in (0,1)])
        self.ptr=stack('pointer','qk');self.pos=[self.w['position.'+str(i)] for i in range(3)]
        self.ov=[[self.w[f'layers.{l}.heads.{h}.o'] for h in (0,1)] for l in (0,1)]
    def __call__(self,base,strings,n,off):
        B=len(strings); L=len(strings[0]); T=L+n-1; d=self.C; half=d//2
        assert all(len(x)==L for x in strings) and T<=128
        ids=t.zeros((B,T+1),dtype=t.long)
        ids[:,:L]=t.tensor([self.m.encode(x) for x in strings]);assert not ids.eq(1).any()
        rng=[t.Generator().manual_seed(base+i) for i in range(B)]
        keys=t.zeros(5,B,T+1,d); values=t.empty(4,B,T,d)
        def logits(idx,q,k,which):
            keys[idx,:,j,half:]=k[:,half:]; keys[idx,:,j+1,:half]=k[:,:half]
            return t.bmm(q.unsqueeze(1),keys[idx,:,:j+1].transpose(1,2))[:,0]/(d**0.5)+self.pos[which][j,:j+1]
        for j in range(T):
            ids0=ids[:,j]; x=self.m.embed[ids0]
            for l in (0,1):
                parts=self.emb_qkv[ids0] if not l else linear(rn(x),self.hi[:(3 if off else 6)*d])
                for h,p in enumerate(parts.split(d*3,-1)):
                    idx=2*l+h; q,k,v=p.split(d,-1)
                    values[idx,:,j]=v
                    att=logits(idx,q,k,h).softmax(1)
                    x=x+linear(t.bmm(att[:,None],values[idx,:,:j+1])[:,0],self.ov[l][h])
                x=x+linear(linear(rn(x),self.w[f'layers.{l}.first']).clamp_min(0),self.w[f'layers.{l}.second'])
            x=rn(x); q,k=linear(x,self.ptr).chunk(2,-1)
            pointer=logits(4,q,k,2)
            if j<L-1:continue
            lex=linear(x,self.m.unembed,self.w['bias'][j]); mix=t.cat((lex,pointer),1).softmax(1)
            p=mix[:,:lex.size(1)].clone(); p.scatter_add_(1,ids[:,:j+1],mix[:,lex.size(1):]); p[:,1]=0.
            probs=p.pow(1/.85); probs/=probs.sum(1,keepdim=True)
            ids[:,j+1]=t.cat([t.multinomial(v,1,generator=g) for v,g in zip(probs,rng)])
        return [self.m.decode(row) for row in ids.tolist()]

def main():
    gate('sampling start');m,z=setup(); sample=Sampling(m)
    prompts=stems();assert len(prompts)==12
    def arm(name,base,count,n,off=False,sign=None):
        inputs=['~']*count if sign is None else [prompts[i%12].partition('。')[0]+'。'+sign for i in range(count)]
        out=[]; model=z if off else m
        for i in range(0,count,128):
            out.extend(sample(base+i,inputs[i:i+128],n,off))
            if i==0:
                assert model.generate(inputs[0],n,temperature=0.85,seed=base)==out[0],name
            if (i+128)%512==0:say('progress',name,len(out),'%.1fs'%(time.monotonic()-start))
        assert model.generate(inputs[-1],n,temperature=0.85,seed=base+count-1)==out[-1],name
        assert all(s.startswith(prefix) and len(s)==len(prefix)+n and '＊' not in s for s,prefix in zip(out,inputs))
        f=Path(name+'.json'); f.write_text(json.dumps(out,ensure_ascii=False))
        say('trajectories',name,'seeds',base,'..',base+count-1,'n=',len(out),'draws',n,'stock API endpoints match 2/2',digest(f),'elapsed %.1fs'%(time.monotonic()-start))
    arm('anchor',1,200,80)
    arm('bare',7500001,2048,80)
    arm('ext',7530001,512,48)
    for off,label in [(False,'stock'),(True,'zero')]:
        for sign,slug in [('~','T'),('\n','N')]:arm(label+slug,7510001,1536,64,off,sign)
    arm('bareoff',7500001,1024,80,True)
    ritual=m.generate('~',80,temperature=.85,seed=20261225)
    Path('poem.txt').write_text(ritual)
    assert ritual==(D75/'poem.txt').read_text()
    say('ritual 20261225 exact stock poem:',ritual.replace('\n','⏎').replace(' ','␣'))
    gate('sampling end')

if __name__=='__main__': main()
