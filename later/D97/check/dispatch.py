"""Fresh verification, stand-alone. No use of D97 or previous verifier code. Only read the data and stock implementation."""
import sys
sys.dont_write_bytecode=True
import hashlib, csv, gzip, time, re, os
from pathlib import Path
import torch as t
from torch.nn import functional as F
here=Path.cwd()
assert here.name=='20261225-burn-D97-v'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR, Daughter
orig=here.parent/'20261225-burn-D97'
held=here.parent/'20261225-wave7-D52/corpus.txt.gz'
weights=Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=time.monotonic()
def show(*s):
    print(*s,flush=True)
    with open('dispatch.log','a',encoding='utf8') as f: print(*s,file=f)
def elapsed(note): show(note,'wall seconds',round(time.monotonic()-start,2))
show('\nD97-v new verification',time.strftime('%F %T %z'),Path(sys.argv[0]).name,sha(Path(sys.argv[0])))
show('registration',sha(Path('PREREG.md')),'weights before',sha(weights))
assert sha(weights)==expected
t.set_grad_enabled(False);t.set_default_dtype(t.float64)
m=load(threads=1)
V=m.vocab; idx=m.id; W=m.W; C=idx['貓']; U=idx['＊']; temp=.85
assert t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu'
show('stock CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
report=(orig/'output.txt').read_text()
table=list(csv.DictReader((orig/'donors.tsv').open(),delimiter='\t'))
raw=(W['bias'][0]-W['bias'][0,C]).exp()-1
count=raw.round().long(); donors=t.tensor([i for i,ch in enumerate(V) if ch.isalpha() and count[i]>0])
chars=[V[i] for i in donors]; n=len(donors); a=t.arange(n); D=W['descriptors'].T
assert chars==[r['donor'] for r in table] and n==374
assert count[donors].tolist()==[int(r['count']) for r in table] and int(count.sum())==57330 and bool((W['bias']==W['bias'][0]).all())
assert set(V[i] for i in t.where(count==0)[0])==set('貓幸')
assert t.unique(D[donors],dim=0).shape[0]==373
assert float((raw-count).abs().max())<.01
sheet={}
for line in (here.parent/'20261224-wave2-D15/sheet.tsv').read_text().splitlines()[1:]:
    ch,v,*_=line.split('\t');sheet[ch.replace('⏎','\n').replace('␣',' ')]=int(v)-1
assert [sheet[c] for c in V]==count.tolist()
show('D15 -1 all 384; D17 total',count.sum().item(),'count 0=貓幸. D97 donors',n,'373 distinct 128-entry cards; rows 0–95 / 96–127. Stock T=0.85, id 1 blocked.')
assert sha(held) in report
fresh=t.tensor([m.encode(s.replace('⏎','\n')) for s in Path('fresh.txt').read_text().splitlines()])
with gzip.open(held,'rt') as g: older=t.tensor([m.encode(s.removesuffix('\n').replace('⏎','\n')) for s in g])
assert fresh.shape==(1024,81) and older.shape==(4000,81) and not (fresh==C).any()
for rows in (fresh,older): assert (rows[:,0]==idx['~']).all() and not (rows==U).any()
show('fresh.txt',sha(Path('fresh.txt')),'D52',sha(held))
def rng(seed): return t.Generator().manual_seed(seed)
def fork(ch,part='full'):
    r={'full':slice(None),'tag':slice(96),'sound':slice(96,None)}[part]
    d=W['descriptors'].clone();d[r,C]=d[r,idx[ch]]
    model=Daughter(dict(W,descriptors=d),{'config':m.c,'vocab':V})
    assert t.equal(model.W['bias'],W['bias'])
    assert t.equal(model.embed[donors],m.embed[donors]) and t.equal(model.unembed[donors],m.unembed[donors])
    return model
def prep(z): z[...,U]=-t.inf;return (z/temp).softmax(-1)
def prob(model,ids): return prep(model.forward(ids))
def chk(k,x):
    fmt=9 if k=='cat_prob' else 7
    errors=[(i,s[k],f'{float(v):.{fmt}f}') for i,(s,v) in enumerate(zip(table,x)) if float(s[k])!=float(f'{float(v):.{fmt}f}')]
    if errors: show(k,'rounding or worse',len(errors),errors[:5]);assert all(abs(float(u)-float(v))<=1.01*10**-fmt for j,u,v in errors)
def finish():
    assert all(t.equal(W[k],v) for k,v in load(threads=1).W.items()) and sha(weights)==expected
    show('weights after',sha(weights));elapsed('completed')

def direct():
    for offset,pop,test in [(9700001,fresh,[0,193,417,589,813,1023]),(5200001,older,[0,1999,3999])]:
        assert all(m.generate(seed=offset+i)==m.decode(pop[i].tolist()) for i in test)
    assert m.generate(seed=20261225)+'\n'==(orig/'poem.txt').read_text()
    show('generate exact 6/6 fresh 9700001..9701024 + 3/3 D52 5200001..5204000 + ritual 20261225')
    for c,nxt in zip('愛聽名歲花我','你見字月兒愛'):
        pre='~我' if c=='愛' else '~';joints=[]
        for mode in ['stock','full','tag','sound','real']:
            z=m if mode in ['stock','real'] else fork(c,mode); key=c if mode=='real' else '貓'
            p=prob(z,t.tensor([m.encode(pre+key)]))[0];left=float(p[-2,idx[key]]);right=float(p[-1,idx[nxt]])
            s=f'{c} {mode:5} P({key}|{pre})={left:.9g} P({nxt}|{pre}{key})={right:.9g} ({100*right:.4f}%) joint={left*right:.9g}'
            show(s);assert s in report;joints.append(left*right)
            if c=='愛':
                ratio=left/float(prob(z,t.tensor([m.encode('~我的')]))[0,-1,idx[key]])
                show(mode,f'~我/~我的={ratio:.4f}x');assert f'~我/~我的={ratio:.4f}x' in report
        show(c,f'joint={joints[1]/joints[0]:.4f}x');assert f'joint={joints[1]/joints[0]:.4f}x' in report
    elapsed('literal forks verified')

def replay(pop,seed):
    # Teacher-forced stock logits and sequential random draws. By induction every verified next symbol fixes the prefix for the next step.
    for j in range(0,len(pop),32):
        rows=pop[j:j+32];p=prob(m,rows[:,:-1])
        for i,line in enumerate(p):
            gen=rng(seed+j+i)
            got=t.cat([t.multinomial(q,1,generator=gen) for q in line])
            assert t.equal(got,rows[i,1:]),(seed+j+i,t.where(got!=rows[i,1:]))
    elapsed(f'replay {len(pop)} starting at {seed}: all {80*len(pop)} sampled steps exact')

def vectors(side):
    # use donor projection minus its own vector plus cat-specific vector, partial additive changes from stock.
    lookup=m.embed if side=='input' else m.unembed
    delta=D[donors]-D[C];mmap=W[side+'.meaning']
    full=lookup[donors]-W[side+'.word'].T[donors]+W[side+'.word'].T[C]
    tag=lookup[C]+delta[:,:96]@mmap[:,:96].T
    sound=lookup[C]+delta[:,96:]@mmap[:,96:].T
    assert (full+lookup[C]-tag-sound).abs().max()<1e-13
    return t.cat((full,tag,sound))

def summarize(which,B,Fmat,T,S):
    X=Fmat.diag();part=100*(1-X.mean()/B.mean());pcount=int((B>X).sum());err=Fmat-X[:,None]
    rank=(err< -1e-10).sum(1)+1
    beat=((err>1e-10).double().sum(1)+.5*((err.abs()<=1e-10).sum(1)-1))/(n-1)
    unique=(err<=1e-10).sum(1)==1
    close=F.normalize(D[donors,:96])@F.normalize(D[donors,:96]).T;close.fill_diagonal_(-t.inf)
    def near(c):
        dif=err.gather(1,t.argsort(c,descending=True,stable=True)[:,:10]);return ((dif>1e-10).double()+.5*(dif.abs()<=1e-10)).mean(1)
    original=near(close)
    for col,vec in [('stock',B),('full',X),('tag',T),('sound',S),('rank',rank),('beat',beat),('unique',unique),('near',original)]: chk(which+'_'+col,vec)
    # Diagnose the failed verifier check on raw argmin; require vocabulary order for identical cards.
    rawlabels=[chars[j] for j in Fmat.argmin(1)]; expectedlabels=[r[which+'_best'] for r in table]
    discrepancies=[i for i,(x,y) in enumerate(zip(rawlabels,expectedlabels)) if x!=y]
    show(which,'raw argmin label mismatches',len(discrepancies))
    for i in discrepancies:
        x,y=rawlabels[i],expectedlabels[i];f,g=chars.index(x),chars.index(y)
        discrepancy=float(Fmat[i,g]-Fmat[i,f]);side='input' if which=='R' else 'output'
        z=vectors(side)
        show('raw label discrepancy target',chars[i], 'ours',x,'D97',y,'distance gap',discrepancy,'recovered vector max diff',float((z[f]-z[g]).abs().max()))
        assert t.equal(D[idx[x]],D[idx[y]]) and 0<=discrepancy<1e-10
        xx,yy=fork(x),fork(y)
        assert t.equal(xx.embed,yy.embed) and t.equal(xx.unembed,yy.unembed)
        assert all(t.equal(xx.W[key],yy.W[key]) for key in W)
        show('duplicate cards: explicit forks bit identical; vocabulary tie-break required')
    canonical=Fmat.clone()
    for i in range(n):
        same=t.where((D[donors]==D[donors[i]]).all(1))[0]
        if len(same)>1:
            assert (Fmat[:,same]-Fmat[:,i,None]).abs().max()<1e-10
            canonical[:,same]=Fmat[:,same[0],None]
    assert [chars[j] for j in canonical.argmin(1)]==expectedlabels
    show(which,'vocabulary tie-break labels match for all',n)
    off=~t.eye(n,dtype=t.bool);nullgen=rng(20261325+(which=='R'))
    randoms=t.stack([t.randperm(n,generator=nullgen) for _ in range(4999)])
    null=Fmat[a,randoms].mean(1);p=(1+int((null<=X.mean()+1e-14).sum()))/5000
    show(which, f'stock={B.mean():.6f} full={X.mean():.6f} recovered={part:.2f}% improved={pcount}/{n}; unique={int(unique.sum())}/{n}; median beaten={t.quantile(beat,.5):.6f}')
    show(which,f'10 rivals: {100*original.mean():.2f}%; off-diagonal={Fmat[off].mean():.6f} beats unedited={float((Fmat<B[:,None])[off].double().mean()):.6f}; 4999 bijections min={null.min():.6f} mean={null.mean():.6f} p={p:.6f}')
    show(which,f'tag={100*(1-T.mean()/B.mean()):.2f}% sound={100*(1-S.mean()/B.mean()):.2f}% full beats tag {int((X<T).sum())}/{n} failures vs stock:',[chars[i] for i in t.where(X>=B)[0]])
    # compare mathematical ties in tag cosine (integer dot products on the original float lattice)
    d=D[donors,:96];num,den=t.unique(d).tolist()[0].as_integer_ratio();scale=max(v.as_integer_ratio()[1] for v in t.unique(d).tolist());sc=(d*scale).long().tolist();assert (d*scale==(d*scale).round()).all()
    norms=[sum(x*x for x in row) for row in sc]; assert min(norms)>0
    # dot products are integers after scaling. Recover as Python ints with an exact integer dot for each near-cutoff tie.
    from fractions import Fraction
    rival_idx=[]
    for i,vs in enumerate(close.tolist()):
        ids=sorted((j for j in range(n) if j!=i),key=lambda j:-vs[j]);cut=vs[ids[9]]
        high=[j for j in ids if vs[j]>cut+1e-13];same=[j for j in range(n) if abs(vs[j]-cut)<=1e-13]
        def exact(j):
            dot=sum(x*y for x,y in zip(sc[i],sc[j]));return Fraction(dot*abs(dot),norms[j])
        rival_idx.append((high+sorted(same,key=exact,reverse=True))[:10])
    ed=err.gather(1,t.tensor(rival_idx));en=((ed>1e-10).double()+.5*(ed.abs()<=1e-10)).mean(1)
    show(which,'exact cosine tie sensitivity (diagnostic) changed win fractions',int((en!=original).sum()),f'mean {100*en.mean():.2f}%')
    assert pcount/n>=.75 and part>=40 and t.quantile(beat,.5)>=.90 and p<=.005
    show(which,'PASS incl ranks, negatives and means. All rows compared with donors.tsv.')
    return unique

def writing():
    # Capture final states by observing stock's pointer call; reconstruct temperature-scaled *unnormalized* masses with copies.
    outputs=vectors('output'); keep=m._scores; observed={}
    def observe(x,key,which):
        score=keep(x,key,which)
        if key=='pointer':observed.update(x=x,pointer=score)
        return score
    m._scores=observe
    # Separate half-banks of cross-entropies. Memory bound by sharing reference and candidate arrays.
    parts=[]; estimates=[]; de=[]; maxerr=0.; lift=[]
    for half in fresh.split(512):
        masks=[];refs=[];candidate=[];single=[[],[]]
        for ids in half[:,:-1].split(16):
            p=prob(m,ids);x=observed['x'];z=x@m.unembed.T+W['bias'][0]
            lift.append(t.stack((z.softmax(-1)[:,:,C],(ids==idx['的']).double()),-1).view(-1,2))
            mass=z.exp().scatter_add(2,ids[:,None,:].expand(-1,80,-1),observed['pointer'].exp());mass[:,:,U]=0
            raw=mass**(1/temp);maxerr=max(maxerr,float((raw/raw.sum(-1,keepdim=True)-p).abs().max()))
            old=raw[:,:,C].clone();raw[:,:,C]=0
            denom=raw.sum(-1,keepdim=True)
            new=((x@outputs.T+W['bias'][0,C])/temp).exp();new=new/(new+denom)
            y=t.cat((p[:,:,C,None],new[:,:,:n]),2)
            if not masks and not parts:
                for j in [*range(0,n,19),chars.index('愛')]:
                    truth=prob(fork(chars[j]),ids[:2]); maxerr=max(maxerr,float((truth[:,:,C].log()-y[:2,:,j+1].log()).abs().max()))
                    realized=fresh[:2,1:,None];lik=truth.gather(2,realized)/p[:2].gather(2,realized)
                    maxerr=max(maxerr,float((lik[:,:,0].cumprod(1)-((1-y[:2,:,j+1])/(1-y[:2,:,0])).cumprod(1)).abs().max()))
            weight=((1-y)/(1-y[:,:,:1])).cumprod(1);first=y.clone();first[:,1:]*=weight[:,:-1]
            estimates.append(first.sum(1));de.append((first*(ids==idx['的']).unsqueeze(-1)).sum(1))
            candidate.append(y.flatten(0,1));refs.append(p[:,:,donors].flatten(0,1))
            masks.append((~(ids[:,:,None]==donors).cummax(1).values).flatten(0,1))
            for h in range(2): single[h].append(new[:,:,(1+h)*n:(2+h)*n].flatten(0,1).contiguous())
        valid=t.cat(masks).double(); ref=t.cat(refs)*valid; vs=t.cat(candidate)
        masks.clear(); refs.clear(); candidate.clear()
        coverage=ref.sum(0); q=ref/coverage; selfterm=t.xlogy(q,q).sum(0)
        c=valid.T@vs; cross=q.T@vs.log(); cols=[cross]; norms=[c]
        for group in single:
            comp=t.cat(group);group.clear();cols.append((q*comp.log()).sum(0)[:,None]);norms.append((valid*comp).sum(0)[:,None]);del comp
        allc=t.cat(norms,1);penalty=t.cat(cols,1)
        parts.append((coverage, selfterm, allc, penalty))
        kl=selfterm[:,None]+allc.log()-penalty
        show('W half',len(parts),f'mean gain={(kl[:,0]-kl[a,a+1]).mean():.6f}')
        del vs,ref,q,valid
    m._scores=keep
    # Joint KL = weighted sum of within-half KL + KL of the two half masses.
    totalD=sum(p[0] for p in parts);totalC=sum(p[2] for p in parts);joint=0
    for d,h,c,v in parts:
        f=(d/totalD)[:,None];joint=joint+f*(h[:,None]+c.log()-v+(f/(c/totalC)).log())
    prior=t.cat(lift);yes=prior[:,1].bool();show('W sampler, edit log and path LR worst',maxerr,'prepointer after 的 lift',f'{prior[yes,0].mean()/prior[~yes,0].mean():.4f}')
    assert maxerr<1e-9
    hits=t.cat(estimates);rates=hits.mean(0);shares=t.cat(de).sum(0)/hits.sum(0); love=chars.index('愛')+1
    delta=hits[:,love]-hits[:,0];se=delta.std()/len(hits)**.5
    for j in [0,love]:show('incidence',('stock' if j==0 else '愛'),f'{100*rates[j]:.5f}% first after 的 {100*shares[j]:.2f}%')
    show('paired 愛 minus stock absolute rate',f'{delta.mean():+.10f} paired SE {se:.10f} standardized {delta.mean()/se:.4f}')
    r=rates[1:];show('range',chars[r.argmin()],f'{100*r.min():.5f}%',chars[r.argmax()],f'{100*r.max():.5f}% median {100*t.quantile(r,.5):.5f}%')
    chk('cat_prob',rates[1:]);chk('cat_after_de_share',shares[1:])
    unique=summarize('W',joint[:,0],joint[:,1:n+1],joint[:,-2],joint[:,-1]);elapsed('W')
    norm=(totalC[a,a+1]/totalC[:,0]).log()
    with open('normalizers.tsv','w') as f:
        for c,v,u in zip(chars,norm,unique): print(c,float(v),int(u),sep='\t',file=f)
if __name__=='__main__':
    direct();replay(fresh,9700001);writing();replay(older,5200001);finish()
