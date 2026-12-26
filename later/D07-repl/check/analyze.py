"""Independent D07-repl check. No execution/import of the candidate code.
Use the mandated dpy wrapper from this directory after replay.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from contextlib import redirect_stdout
import hashlib, json, os, copy, csv, time, math
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR
import daughter as stock
import torch as T
from torch.nn.functional import linear, pad, normalize
T.set_num_interop_threads(1)
D=T.float64
base=Path('../20261225-burn-D07-repl')
old=Path('../20261224-wave1-D07')
config=Path(WDIR)/'config.json'
weights=config.with_name('model.safetensors')
notes=(base/'output.txt').read_text().splitlines()

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def integrity(marker):
    seen={}
    for f in [weights,config,Path(stock.__file__),old/'output.txt',Path('PREREG.md'),Path('analyze.py')]+sorted(base.iterdir()):
        if f.is_file():
            h=digest(f)
            seen[str(f)]=h
            print(marker, str(f), h)
            if f in [weights,config,Path(stock.__file__),old/'output.txt'] or (f.parent==base and f.name in ['PREREG.md','anchor.py','analyze.py','poem.txt','anchor.jsonl','fresh.jsonl','blocks.tsv','shuffles.tsv']):
                assert sum(h in s for s in notes) == (2 if f in [weights,base/'PREREG.md'] else 1)
    assert seen[str(weights)]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert seen['PREREG.md']=='20b9adecb158da7f38307894a6ec5161ab7b443db21b998c107cec0d0935d158'
    assert seen[str(base/'PREREG.md')]=='ac4dccb3348a506aee49990d345740059fd09500f431801a4e18f228e3cc3798'
    assert seen[str(base/'output.txt')]=='c22441358a100d9741e5c6b278746f1f343c404de69f14703be4972109fe0720'
    return seen

def peak(x):
    a=float(x.abs().max()); assert math.isfinite(a); return a

def small(x,eps=1e-8):
    a=peak(x); assert a<eps,a; return a

def fmt(x,d=5): return ' / '.join(f'{v:.{d}f}' for v in x)
def corroborate(line, *values):
    for val in values: assert str(val) in notes[line-1],(line,str(val),notes[line-1])
    print(f'Confirmed output L{line}:',*values)

def gen(seed): return T.Generator().manual_seed(seed)

def ids(m,name):
    recs=[json.loads(line) for line in (base/(name+'.jsonl')).read_text().splitlines()]
    return T.tensor([m.encode(x['text']) for x in recs])

def ledger(file,pairs):
    with (base/file).open() as f:
        rd=csv.reader(f,delimiter='\t'); print(file,next(rd)); rows=list(rd)
    assert [(int(r[0]),int(r[1])) for r in rows]==pairs
    return T.tensor([list(map(float,r[2:])) for r in rows],dtype=D)

# Observe returns by Python frame introspection. Do not replace stock functions.
class BeforeReadout(Exception): pass

def observe(m,ids,short=False):
    seen=[]
    def record(frame,event,value):
        if event=='return' and frame.f_code is stock.rms_norm.__code__:
            if frame.f_back.f_code is stock.Daughter.forward.__code__:
                seen.append((frame.f_locals['x'], value))
                if short and len(seen)==5: raise BeforeReadout()
    prev=sys.getprofile(); lp=None
    try:
        sys.setprofile(record)
        lp=m.forward(ids)
    except BeforeReadout:
        assert short
    finally:
        sys.setprofile(prev)
    assert len(seen)==5
    return (seen[0][0],seen[2][0],seen[4][0],seen[4][1]),lp

def eigen(x,counts=None):
    # Weighted covariance avoids materializing the repeated dictionary.
    return T.linalg.eigvalsh(T.cov(x.reshape(-1,128).T, fweights=counts))

def pr(x,counts=None):
    v=eigen(x,counts); v=v/v.sum(); return v.dot(v).reciprocal()

def four(states): return T.stack([pr(y) for y in states])

def four_fast(states):
    # For the shuffle audit only: squared covariance trace vs trace of covariance squared.
    out=[]
    for h in states:
        a=T.cov(h.flatten(0,1).T)
        out.append(a.trace()**2 / T.dot(a.flatten(),a.T.flatten()))
    return T.stack(out)

def within(h,ids):
    ids=ids.flatten(); x=h.reshape(ids.numel(),-1)
    # pooled within-character variance by group, rather than residualizing samples
    n=len(ids); counts=ids.bincount(); groups=[x[ids==i] for i in counts.nonzero().ravel()]
    ss=sum(y.var(0,correction=0).sum()*len(y) for y in groups)
    return ss/(n-len(groups))/x.var(0).sum()

def h3(r): return r[...,1:3].amin(-1)/r[...,0] >= 1.10

def random_dirs(m,seq,begin,num):
    e=m.embed; radii=(e-e.mean(0)).square().sum(1).sqrt()
    c=seq.flatten().bincount(minlength=384); rows=[]
    for s in range(begin,begin+num):
        r=normalize(T.randn((384,128),generator=gen(s),dtype=D),dim=1)*radii[:,None]
        rows.append(T.stack([pr(r),pr(r,c)]))
    return T.stack(rows)

def scramble(m,seed):
    p=copy.copy(m); p.W=m.W.copy(); g=gen(seed); n=0
    for name,w in m.W.items():
        if name.startswith('layers.'):
            n+=1; assert w.ndim==2
            perm=T.randperm(w.numel(), generator=g).reshape(w.shape)
            p.W[name]=T.take(w,perm)
    assert n==20
    return p

def anchors(m,a,solo):
    assert tuple(a.size())==(100,81)
    assert tuple(m.embed.size())==(384,128)
    k=T.eye(128,dtype=D)[:10]; equal=T.cat([k,-k]) + 1.7
    test=T.stack([pr(equal),pr(T.arange(7,dtype=D)[:,None]*T.arange(128)[None,:])]); small(test-T.tensor([10,1]))
    corroborate(13,fmt(test,6))
    table=pr(m.embed); corroborate(14,f'{table:.1f}'); corroborate(15,f'{table:.12f}')
    assert m.decode(a[0].tolist()) in (old/'output.txt').read_text().splitlines()
    corroborate(22,'True MATCH'); assert a[:10].numel()==810 and a[:10].unique().numel()==129
    corroborate(23,'(810, 129)')
    null=random_dirs(m,a[:10],1000,20); corroborate(24,fmt(null.mean(0),1))
    probe='~今夜的月色真好，我想你。~春風吹落梨花雪，你在哪裏？'
    check=T.tensor([m.encode(probe)]); longer=check.repeat(1,10)[:,:128]
    assert 1 not in check and longer.size(1)==128
    bad=copy.copy(m); bad.W=m.W.copy(); bad.W['position.0'],bad.W['position.1']=m.W['position.1'],m.W['position.0']
    delta=peak(bad.forward(check)-m.forward(check)); assert delta>1e-6; corroborate(65,f'{delta:.9e}')
    parts=[]; emissions=[]
    for i,page in enumerate([check,longer,*a.split(10)]):
        st,lp=observe(m,page); emissions.append(small(lp-m.forward(page)))
        if i>=2: parts.append(st)
    assert max(emissions)==0; corroborate(26,'0.0 MATCH')
    prefix=0.
    for n in range(1,82):
        last=observe(m,a[:1,:n])[0]
        prefix=max(prefix,*(small(x[0,-1]-z[0,n-1]) for x,z in zip(last,parts[0])))
    print(f'prefix gap {prefix:.3e}'); corroborate(28,'True MATCH')
    rows=T.stack([four(p) for p in parts]); pooled=four([T.cat(seq,0) for seq in zip(*parts)])
    corroborate(29,fmt(rows[0],1)); corroborate(30,fmt(rows[0,1:]/rows[0,0],2))
    corroborate(31,fmt(rows.mean(0),1)); corroborate(32,fmt(pooled,1))
    ok2=rows.amax(-1)<=32; ok3=h3(rows); corroborate(33,str((int(ok2.sum()),int(ok3.sum()))))
    assert 30<=table<=75 and ok2.all() and ok3.all() and ((T.stack([table,rows[0,0]])/null.mean(0)-1).abs()>.10).any()
    corroborate(35,'SUPPORTED MATCH'); hits=[s for s in notes if s.startswith('anchor ') and s.endswith(' MATCH')]; assert len(hits)==13
    corroborate(46,f'{len(hits)} of {len(hits)} PASS')
    for j,p in enumerate((m.W['input.word'].T,m.embed-m.W['input.word'].T)):
        corroborate(37+j,f'PR {pr(p):.1f}',f'{p.var(0).sum()/m.embed.var(0).sum():.1%}')
    for j,z in enumerate(parts[0]):
        ev=eigen(z); corroborate(39+j,f'{ev.max()/ev.sum():.1%}',f'{within(z,a[:10]):.1%}')
    corroborate(43,fmt(four([z[a[:10]!=m.id['。']] for z in parts[0]]),1))
    corroborate(44,fmt(four([v[:,0][a[:10]] for v in solo]),1))
    old_controls=T.stack([four(observe(scramble(m,s),a[:10],True)[0]) for s in range(3000,3020)])
    corroborate(45,fmt(old_controls.mean(0),1),fmt(old_controls.amin(0),1),fmt(old_controls.amax(0),1))
    print('Unrounded original means:',fmt(rows.mean(0),10))
    return rows.mean(0)

# Each endpoint is a query into the same STRICT past and one additional private self slot.
# This is different from repairing a natural attention diagonal by a difference product.
def endpoints(m,baseids,history):
    w=m.W; b,n=baseids.size(); rot=(T.arange(b)[:,None]-T.arange(b)[None,:])%b
    tokens=baseids[rot].transpose(1,2).contiguous()  # history, absolute position, offset
    assert T.equal(tokens.sort(0).values,baseids.sort(0).values.unsqueeze(-1).expand_as(tokens))
    states=[m.embed[tokens]]
    future=T.ones(n,n,dtype=T.bool).triu(0)[None,:,None,:]
    for d in [0,1]:
        original=stock.rms_norm(history[d]); query=stock.rms_norm(states[-1]); ss=[]
        for h in [0,1]:
            head=f'layers.{d}.heads.{h}.'
            Q=linear(query,w[head+'q']); K=linear(original,w[head+'k']); V=linear(original,w[head+'v'])
            # Keys of earlier tokens, plus lagged coordinate part for the extra slot.
            lag=pad(K[:,:-1,:64],(0,0,1,0)); prevkey=T.cat([lag,K[:,:,64:]],dim=2)
            selfkey=T.cat([lag.unsqueeze(2).expand(-1,-1,b,-1),linear(query,w[head+'k'][64:])],dim=-1)
            logits=T.einsum('btrd,bjd->btrj',Q,prevkey)/math.sqrt(128)
            pos=w['position.'+str(h)][:n,:n]
            logits=(logits+pos[None,:,None,:]).masked_fill(future,-T.inf)
            private=(Q*selfkey).sum(-1)/math.sqrt(128)+pos.diagonal()[None,:,None]
            prob=T.cat([logits,private[...,None]],dim=3).softmax(3)
            vals=T.einsum('btrj,bjd->btrd',prob[:,:,:,:n],V) + prob[:,:,:,n:]*linear(query,w[head+'v'])
            ss.append(linear(vals,w[head+'o']))
        r=states[-1]+(ss[0]+ss[1]); ff='layers.'+str(d)+'.'
        h1=linear(stock.rms_norm(r),w[ff+'first']).relu()
        states.append(r+linear(h1,w[ff+'second']))
    states.append(stock.rms_norm(states[-1]))
    return tokens,states

def fresh(m,ids,solo,oldmean):
    starts=range(737102501,737102801,10)
    expected=ledger('blocks.tsv',[(s,r) for s in starts for r in range(10)]).reshape(30,10,5)
    trials=[]; pool=[]; isolated=[]; literal=[]; identity=[]; tap=[]; nchecks=0; same=[]
    for j,x in enumerate(ids.split(10)):
        traces,logp=observe(m,x); pool.append(traces); tap.append(small(logp-m.forward(x)))
        toks,y=endpoints(m,x,traces); identity.extend(small(z[:,:,0]-u) for z,u in zip(y,traces))
        same.append((toks[:,1:,1:]==x[:,1:,None]).double().mean())
        if j in (0,14,29):
            for t in (0,1,8,40,80):
                with_end=T.cat([x[:,:t].repeat_interleave(9,0),toks[:,t,1:].reshape(-1,1)],dim=1)
                full,_=observe(m,with_end)
                for lvl in range(4):
                    literal.append(small(full[lvl][:,-1]-y[lvl][:,t,1:].reshape(-1,128)))
                nchecks+=len(with_end)
            print(f'Block {j}: all literal hybrid-prefix checks through {nchecks}, max state gap {max(literal):.3e}')
        costs=-logp[:,:80].gather(-1,toks[:,1:]).mean((0,1))
        pr_rows=T.stack([four(traces)]+[four([u[:,:,i] for u in y]) for i in range(1,10)])
        trials.append(T.column_stack([pr_rows,costs])); small(trials[-1]-expected[j])
        hist=x.flatten().bincount(minlength=384)
        isolated.append(T.stack([pr(z[:,0],hist) for z in solo]))
    actual=T.stack(trials); iso=T.stack(isolated); natural=actual[:,0,:4]; rotated=actual[:,1:,:4]
    print('All rotation offset-indexed PR / raw next-token NLL cells',actual.numel(),'worst gap from TSV',small(actual-expected))
    print('Zero-shift vs stock endpoint error',max(identity),'literal prefixes',nchecks,'worst gap',max(literal),'profiling vs stock logP gap',max(tap))
    print('Input PR gap all rotations',small(rotated[:,:,0]-natural[:,None,0]),'same-character share in non-prompt mismatches',float(T.stack(same).mean()))
    p=[T.cat(z) for z in zip(*pool)]; pooled=four(p); dictpr=pr(m.embed)
    null=random_dirs(m,ids,737103001,99); names=ids.unique(); equal=pr(m.embed[names]); ratios=T.stack([dictpr,pooled[0]])/null.mean(0)
    corroborate(74,f'{dictpr:.5f}',fmt(null.mean(0))); corroborate(75,fmt(null.amin(0)),fmt(null.amax(0)),fmt(ratios))
    corroborate(76,f'{len(names)} of {len(m.embed)}',f'{equal:.5f}',f'{pooled[0]/equal:.5f}')
    corroborate(78,fmt(four([z[ids!=m.id['。']] for z in p]))); corroborate(79,fmt(pooled))
    corroborate(81,' / '.join(f'{within(z,ids):.2%}' for z in p))
    corroborate(82,fmt(four([z[:,0][ids] for z in solo])))
    corroborate(83,fmt(iso.mean(0)),f'H3 {h3(iso).sum()}/{len(iso)}')
    r1=(30<=dictpr<=75 and (ratios<.9).all().item()); assert r1 and pooled[0]<equal/2
    corroborate(84,str(r1)); u=natural.mean(0); oldpub=T.tensor([float(f'{v:.1f}') for v in oldmean],dtype=D)
    pubdiff=100*(u-oldpub)/oldpub; diff=100*(u/oldmean-1)
    corroborate(88,fmt(u),fmt(natural.amin(0)),fmt(natural.amax(0)))
    corroborate(91,fmt(pubdiff),f'{peak(pubdiff):.5f}%'); print('Diagnostic using UNROUNDED old means instead:',fmt(diff),'max',f'{peak(diff):.5f}%')
    h2=(natural.amax(1)<=32).sum().item(); h3nat=h3(natural).sum().item()
    corroborate(92,f'<=32): {h2}/30',f'>=1.10 times input): {h3nat}/30'); r2=min(h2,h3nat)>=27 and peak(pubdiff)<=10
    assert r2; corroborate(93,str(r2))
    # Independent percentile code: draw multiplicities, sort the sample means, interpolate explicitly.
    ix=T.randint(30,(10000,30),generator=gen(737105000)); mult=T.zeros(10000,30,dtype=D)
    mult.scatter_add_(1,ix,T.ones_like(ix,dtype=D)); assert (mult.sum(1)==30).all()
    def limits(data):
        draws=(mult @ data / 30).sort(0).values
        def q(p):
            low,frac=divmod(p*(len(draws)-1),1); i=int(low)
            return draws[i]*(1-frac)+draws[i+1]*frac
        return q(.025),q(.975)
    a,b=limits(natural); corroborate(89,fmt(a),fmt(b))
    alt=rotated.mean(1); gap=100*(natural-alt)/natural; low,high=limits(gap)
    corroborate(97,fmt(alt.mean(0)))
    for k in (1,2,3): corroborate(98+k,f'{gap[:,k].mean():.5f} [{low[k]:.5f}, {high[k]:.5f}]')
    corroborate(102,f'{h3(rotated).sum()}/{h3(rotated).numel()}',f'{h3(alt).sum()}/{len(alt)}')
    n0=actual[:,0,4]; n1=actual[:,1:,4].mean(1); delta=n1-n0
    corroborate(103,f'natural {n0.mean():.5f}; swapped {n1.mean():.5f}')
    l,h=limits(delta); corroborate(104,f'{delta.mean():.5f} [{l:.5f}, {h:.5f}]')
    assert l>.50 and high[-1]<-5; corroborate(105,'lower >0.50 nats: True','±5%: SEPARATED')
    print('Mean of block percentage effects vs overall ratio effect (diagnostic)',f'{gap[:,-1].mean():.5f}',f'{100*(1-alt[:,-1].mean()/u[-1]):.5f}')
    print('Signed paired block checks: swapped loss higher',int((delta>0).sum()),'final PR higher',int((gap[:,-1]<0).sum()),'of',len(delta))
    print('R1, R2 and mismatch control PASS')
    return natural

def summarize_shuffles(x,nat):
    assert small(x[:,:,0]-nat[:,0])<1e-8
    masked=x.mean(1); ranks=(masked[:,1:]>=nat.mean(0)[1:]).sum(0); thresholds=(ranks.double()+1)/(len(x)+1)
    for k in (1,2,3):
        z=masked[:,k]
        corroborate(118+k,f'trained {nat[:,k].mean():.5f}; control mean {z.mean():.5f} min {z.min():.5f} max {z.max():.5f}; >=trained {ranks[k-1]}/{len(x)} p={thresholds[k-1]:.2f}')
    passes=((x[:,:,1:3]/nat[None,:,:1]).mean(1).amin(1)>=1.10)
    corroborate(122,f'{passes.sum()}/{len(passes)}',f'{h3(x).sum()}/{h3(x).numel()}')
    r3=(thresholds<=.05).all().item(); assert r3; corroborate(123,str(r3))
    return masked[:,1:].argmax(0).tolist()

def shuffles(m,ids,nat,t0):
    seeds=range(737104001,737104100); starts=range(737102501,737102801,10)
    scr=ledger('shuffles.tsv',[(s,b) for s in seeds for b in starts]).reshape(99,30,4)
    print('First: reaggregate all prespecified shuffles from ledger.')
    maxima=summarize_shuffles(scr,nat)
    critical=sorted({0,49,98,*maxima});print('Maximizers by depth:',[seeds[k] for k in maxima])
    trial=T.empty_like(scr); err=[]
    for i,k in enumerate(critical+[j for j in range(len(seeds)) if j not in critical],1):
        salt=seeds[k]; masked=scramble(m,salt)
        for j,page in enumerate(ids.split(10)):
            z=observe(masked,page,short=True)[0]
            if i==1 and j==0:
                real=observe(masked,page)[0]; assert max(small(a-b) for a,b in zip(z,real))==0
                print('Pre-readout shortcut vs full stock and cov identity vs eigen PR',small(four(real)-four_fast(z)))
            trial[k,j]=four_fast(z)
        err.append(small(trial[k]-scr[k]))
        if i<=len(critical) or not i%10 or i==len(seeds): print(f'Stock shuffle replay {i}/{len(seeds)} seed={salt} running max abs discrepancy {max(err):.3e}, elapsed {time.monotonic()-t0:.1f}s')
        if i==len(critical): print('Critical seeds (first, middle, last and all closest challengers) reproduced. R3 passes. Continuing all other draws.')
    print('Stock all fresh scramble cells:',trial.numel(),'max abs difference',small(trial-scr))
    summarize_shuffles(trial,nat)

@T.inference_mode()
def main():
    t0=time.monotonic(); print('Independent replication verification D07-repl-v:',time.strftime('%FT%T%z'))
    assert 'Stock regeneration PASS' in Path('replay.txt').read_text()
    before=integrity('START'); m=load(threads=1)
    print('torch',T.__version__,m.embed.device,m.embed.dtype,T.get_num_threads(),T.get_num_interop_threads(),'nice',os.nice(0))
    assert m.embed.dtype==D and T.get_num_threads()==1 and m.embed.device.type=='cpu'
    a=ids(m,'anchor'); b=ids(m,'fresh'); assert tuple(b.size())==(300,81)
    solo=observe(m,T.arange(384).reshape(-1,1))[0]
    means=anchors(m,a,solo); n=fresh(m,b,solo,means); shuffles(m,b,n,t0)
    assert before==integrity('END')
    corroborate(126,'R criteria met 3/3'); corroborate(131,'D07-repl verdict: REPLICATED')
    print('Independent measurement checks PASS. elapsed seconds',round(time.monotonic()-t0,2))

if __name__=='__main__':
    with open('measurements.txt','w',buffering=1) as fp, redirect_stdout(fp): main()
    print('Completed. See measurements.txt')
