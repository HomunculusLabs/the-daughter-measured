"""D180-v: re-score, replay and decompose from scratch; no target code imports.
Run with campaign dpy verify.py in this directory, then audit.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, gzip, hashlib, json, math, time, traceback
import torch

sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR, Daughter

src=Path('../20261227-burn-D180')
stock=Path(WDIR)/'model.safetensors'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
snapshot={f.name:digest(f) for f in src.iterdir() if f.is_file()}
assert Path.cwd().name=='20261227-burn-D180-v'
log=open('output.txt','w',buffering=1)
def say(*items):
    print(*items,file=log,flush=True);print(*items,flush=True)
N=800; seeds=range(180115001,180115001+N); temps=[.85,.50]
T=80; V=384; batch=10; both=range(2)
t0=time.monotonic()
def pin(stage):
    say(stage, 'D180-v PREREG', digest(Path('PREREG.md')), 'code',digest(Path(__file__)), 'weights', digest(stock))
    assert digest(stock)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert digest(Path('PREREG.md'))=='90118bd169ff2f0bb35e259c1bb9f92abeb943596d2f912d2be1c5949e574ef1'
    assert snapshot=={f.name:digest(f) for f in src.iterdir() if f.is_file()}
    assert snapshot['PREREG.md']=='8d9445e389b6e289125cad30b5ec7e39d6ea6303950e92101d4f2910fc23caef'
err={}
def test(label,x):
    v=float(torch.as_tensor(x).abs().max())
    assert v<1e-9,(label,v)
    err[label]=max(v,err.get(label,0))

def read_inputs(m):
    out=(src/'output.txt').read_text()
    for name,sha in sorted(snapshot.items()):
        say('original',name,'sha256',sha)
        if name in ('PREREG.md','analyze.py'): assert out.count(sha)==2
        if name=='seeds.tsv.gz': assert sha in out
    assert out.count(digest(stock))==2
    for path in (Path(WDIR)/'config.json',Path(WDIR).parents[1]/'daughter.py'):
        assert digest(path) in out; say(path.name,digest(path))
    for first,second in [('PREREG.md','analyze.py'),('analyze.py','output.txt'),('output.txt','brief.md')]:
        assert (src/first).stat().st_mtime_ns<(src/second).stat().st_mtime_ns
    say('mtime order PREREG < analysis < output < brief; matching pre/post pins')
    data=gzip.decompress((src/'pages.jsonl.gz').read_bytes()); sha=hashlib.sha256(data).hexdigest()
    say('uncompressed pages sha256',sha); assert sha in out
    pages={}
    for s,w,h,text in map(json.loads,data.splitlines()):
        assert (s,w,h) not in pages and len(text)==T+1 and text[0]=='~' and '＊' not in text
        ids=[m.id[c] for c in text]; assert m.decode(ids)==text and 1 not in ids
        pages[s,w,h]=ids
    assert set(pages)=={(s,w,h) for s in seeds for w in both for h in both}
    with gzip.open(src/'seeds.tsv.gz','rt') as f:
        names=f.readline().rstrip().split('\t'); a=torch.tensor([list(map(float,line.split())) for line in f],dtype=torch.float64)
    assert len(names)==len(set(names))==a.shape[1] and names[0]=='seed'
    assert a[:,0].tolist()==list(seeds) and torch.isfinite(a).all()
    say('distinct (seed,W,h) pages',len(pages),'seed range',min(seeds),max(seeds),'rows',len(a),'metrics',a.shape[1]-1)
    return pages,dict(zip(names[1:],a[:,1:].T))

# Separate key halves instead of shifting a combined K. No pointer softmax:
# sum exponentiated scores into the character denominator before normalization.
def norm(x):return torch.nn.functional.rms_norm(x,(x.size(-1),),eps=1e-6)
def calc(x,edits,weights):
    b,t=x.shape; tril=torch.ones(t,t,dtype=torch.bool).tril(); half=weights['pointer.q'].size(0)//2
    def att(z,path,pos):
        a,c=(z @ weights[path+'.q'].T).split(half,dim=-1)
        u,v=(z @ weights[path+'.k'].T).split(half,dim=-1)
        dots=c @ v.mT
        dots[:,:,1:]+=a @ u[:,:-1].mT
        score=dots/math.sqrt(2*half)+weights['position.'+str(pos)][:t,:t]
        return score.masked_fill(~tril, -torch.inf)
    emb,read,bias=edits
    residual=emb.T[x]
    for layer in ('layers.0.','layers.1.'):
        n=norm(residual)
        for i in both:
            path=layer+'heads.'+str(i)
            pr=att(n,path,i).softmax(-1)
            residual=residual + ((pr @ n) @ weights[path+'.v'].T) @ weights[path+'.o'].T
        residual=residual+torch.relu(norm(residual) @ weights[layer+'first'].T) @ weights[layer+'second'].T
    z=norm(residual)
    v=(z@read+bias[:t]).exp()
    ptr=att(z,'pointer',2).exp()
    extra=v.new_zeros(v.shape).scatter_add_(2,x[:,None,:].expand_as(ptr),ptr)
    def asprob(a):return a/a.sum(-1,keepdim=True)
    return torch.stack((asprob(v),asprob(v+extra))),extra>0

def build_specs(m):
    w=m.W
    inp,out=[w[k+'.meaning']@w['descriptors'] for k in ['input','output']]
    own=w['input.word'],w['output.word']; complete=inp+own[0],out+own[1]
    return {'intact':(*complete,w['bias']),'D':(*own,w['bias']),'C':(*complete,torch.zeros_like(w['bias'])),'S':(inp,out,w['bias'])}

def references(m):
    # Independent released forward controls: mask the position table of the
    # pointer in memory so its entire block has no finite score.
    args=dict(config=m.c,vocab=m.vocab); mods={}
    for key,tensors in [('intact',[]),('C',['bias']),('D',['descriptors']),('S',['input.word','output.word'])]:
        w={k:torch.zeros_like(v) if k in tensors else v for k,v in m.W.items()}
        mods[key,1]=Daughter(w,args)
        mods[key,0]=Daughter({**w,'position.2':torch.full_like(w['position.2'],-torch.inf)},args)
    return mods

prompt_ref={}; n_replay=0; direct=0
FUN=('D0','D1','scD','scGap','CD','DC','net')
def rescore(xy,ss,w,h,specs,m,mods,trace):
    global n_replay
    x,y=xy[:,:-1],xy[:,1:]; ids=y
    # Use first occurrence per character, not counts of earlier copies.
    earliest=torch.full((len(x),V),T)
    earliest.scatter_reduce_(1,x,torch.arange(T).expand_as(x),reduce='amin')
    seen=earliest[:,None,:]<=torch.arange(T)[:,None]
    raw={}
    for key,edit in specs.items():
        p,sup=calc(x,edit,m.W)
        assert torch.equal(seen,sup) and (p>0).all()
        test('raw sum',p.sum(-1)-1)
        if trace:
            for r in both:
                for cut in (1,9,46,80):
                    ref=mods[key,r].forward(x[:2,:cut])
                    test('all variants vs reference truncated logs',p[r,:2,:cut].log()-ref)
        raw[key]=p
    base=raw.pop('intact'); costs=torch.stack([torch.log(base/raw[k]) for k in 'DCS'])
    # Winner is the index of the largest positive cost unless the runner up is too close.
    ranks,order=costs.sort(dim=0);winners=order[-1].clone();del order
    winners[ranks[-1]-ranks[-2]<=1e-9]=4; winners[ranks[-1]<=0]=3
    del ranks,raw
    values={}
    for r in both:
        for j,label in enumerate(('D','C','S','none','tie')):
            values[label+str(r)]=(winners[r]==j)
            if j<3:values['h'+label+str(r)]=costs[j,r]
    values['CD']=(winners[0]==1)&(winners[1]==0); values['DC']=(winners[0]==0)&(winners[1]==1)
    values['repeat']=seen
    stored={}
    def record(t,q,name,z):
        assert z.shape==ids.shape
        k=f'{w}:{h}:{t}:{q}:{name}'; assert k not in stored
        if t!='emit':
            a=prompt_ref.setdefault((t,q,name),z[0,0]);test('identical prompt',z[:,0]-a)
        stored[k]=z.mean(axis=1)
    for name,z in values.items():record('emit','-',name,z.gather(-1,ids[...,None])[...,0].double())
    f={k:values[k].double() for k in ('CD','DC','D0','D1')}
    f['scD']=f['D1']-f['D0'];f['scGap']=f['scD']+values['C0']-values['C1'].double();f['net']=f['CD']-f['DC']
    for t,temp in enumerate(temps):
        # Intact nomination by normalized powers on the masked set. For the
        # actual writer only, replay each original seed in causal order.
        weights=base**(1/temp);weights[...,1]=0;weights/=weights.sum(dim=-1,keepdim=True)
        test('nomination mass',weights.sum(dim=-1)-1)
        if t==h:
            for seed,prob,truth in zip(ss,weights[w],ids):
                gen=torch.Generator().manual_seed(int(seed))
                got=[torch.multinomial(row,1,generator=gen).item() for row in prob]
                assert got==truth.tolist(),(seed,w,h);n_replay+=len(got)
        pr=weights*seen;pn=weights*(~seen)
        rep=pr.sum(-1);first=pn.sum(-1)
        assert (rep>0).all() and (first>0).all()
        test('repeat monotonicity violation',(rep[1]-rep[0]).clamp_max(0))
        test('unseen conditional',pn[0]/first[0,...,None]-pn[1]/first[1,...,None])
        for q in both:
            for name,z in values.items():record(t,q,name,(weights[q]*z).sum(-1))
        # Integrate candidate-level indicator differences, not differences
        # of rounded shares. Compute each conditional on each prefix first.
        for name,z in f.items():
            vr=(pr*z).sum(-1);vn=(pn*z).sum(-1);a=vr/rep;b=vn/first
            for q in both:
                for suffix,j in [('rep',vr),('new',vn),('a',a),('b',b)]: record(t,q,name+'.'+suffix,j[q])
            # Hybrid mass/within states, endpoints historical notation.
            def hybrid(i,j,k):return rep[i]*a[j]+first[i]*b[k]
            start=hybrid(0,0,0);end=hybrid(1,1,1)
            l=hybrid(1,0,0);ll=hybrid(1,1,0);rr=hybrid(0,1,1);rrr=hybrid(0,1,0)
            parts={'massAt0':l-start,'withinAt1':ll-l,'firstAt1':end-ll,
                   'withinAt0':rrr-start,'firstAt0':rr-rrr,'massAt1':end-rr,
                   'mass':(rep[1]-rep[0])*(a-b).mean(0),
                   'within':rep.mean(0)*(a[1]-a[0]),
                   'first':first.mean(0)*(b[1]-b[0])}
            for stem in ['mass','within','first']:
                test('symmetric vs paths',parts[stem]-(parts[stem+'At0']+parts[stem+'At1'])*.5)
            test('split identity',(vr[1]+vn[1])-(vr[0]+vn[0])-parts['mass']-parts['within']-parts['first'])
            test('first component',parts['first'])
            for suffix,j in parts.items():record(t,'split',name+'.'+suffix,j)
    return stored

@torch.inference_mode()
def main():
    global direct
    pin('start');m=load(threads=1)
    say('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
    assert m.id['~']==0 and m.id['＊']==1 and len(m.id)==V
    pages,refdata=read_inputs(m)
    specs=build_specs(m);mods=references(m)
    result={};n_test=0
    for w in both:
        for h in both:
            for s in seeds[:2]:
                text=mods['intact',w].generate('~',T,temps[h],int(s))
                assert m.encode(text)==pages[s,w,h];direct+=1
            arm={}
            for start in range(0,N,batch):
                ss=seeds[start:start+batch];xy=torch.tensor([pages[s,w,h] for s in ss])
                d=rescore(xy,ss,w,h,specs,m,mods,start==0)
                for k,val in d.items():arm.setdefault(k,[]).append(val)
            for k,blocks in arm.items():
                z=torch.cat(blocks);test('per-seed aggregates',refdata[k]-z);n_test+=len(z);result[k]=z
            say(f'W={w} h={h} ({temps[h]:.2f}) matched {len(arm)} fields on {len(seeds)} seeds; direct {len(seeds[:2])}; replay {len(seeds)*T}; time since start {time.monotonic()-t0:.1f}s')
    assert set(result)==set(refdata)
    say('compared',n_test,'per-seed values, fields',len(result),'seed rows',len(seeds),'all passed')
    say('direct generation',direct,'of',len(seeds[:2])*4,'matched; causal seed replay',n_replay,'of',4*N*T,'matched')
    ritual=m.generate('~',T,.85,20261227)
    assert ritual+'\n'==(src/'poem.txt').read_text() and json.dumps(ritual,ensure_ascii=False) in (src/'output.txt').read_text()
    say('ritual exact seed 20261227',json.dumps(ritual,ensure_ascii=False))
    for label,e in sorted(err.items()):say('max abs error',label,'%.10g'%e)
    fresh=load(threads=1)
    assert all(torch.equal(n,fresh.W[k]) for k,n in m.W.items()) and torch.equal(m.embed,fresh.embed) and torch.equal(m.unembed,fresh.unembed)
    say('stock equality',len(fresh.W),'plus projections')
    torch.save(result,'recomputed.pt');say('recomputed.pt sha256',digest(Path('recomputed.pt')))
    pin('end');say('D180-v MODEL REPLAY PASS')
if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc(file=log);raise
