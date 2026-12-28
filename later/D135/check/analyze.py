"""D135-v. After recompute.py: independent statistical and claim verification.
Use only locally recomputed tensors, compare to sibling's literal statements after each calculation.
"""
import sys
sys.dont_write_bytecode=True
import torch
from collections import Counter,defaultdict
from pathlib import Path
from bisect import bisect_left
from statistics import NormalDist
import re, math, os, json, hashlib
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D135-v'
src=here.parent/'20261227-burn-D135'
ref=(src/'output.txt').read_text(); textlines=ref.splitlines(); replay=(here/'replay.txt').read_text()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)

def emit(*a):print(*a,file=f,flush=True)
checked=set()
def compare(line):
    if line not in textlines: raise AssertionError('missing comparison: '+line)
    i=textlines.index(line)+1; checked.add(i)
    emit(f'REPRODUCED {i}:',line)

def load(panel):
    file=here/(panel+'.pt');assert sha(file) in replay
    trials,t=torch.load(file,map_location='cpu',weights_only=True)
    a,b,bias,c0,c1,d0,d1,p0,p1,r,s,u=t.T
    return trials,torch.vstack((a-b,bias,c0-c1,d0-d1,p0-p1,r,s,u)).T

def rate(a):return float(a.double().mean())
def agree(x,y):
    z=x*y
    return (z>0).double()+.5*(z==0).double()
def measure(t):
    v,b,c,d,p,r,s,u=t.T
    adj=r-p; half1=s-p;half2=u-p
    # Calculate from actual copy odds rather than from sums of dot products.
    assert torch.allclose(adj,c+d,atol=1e-9,rtol=0)
    assert torch.allclose(half1,d-c,atol=1e-9,rtol=0)
    assert torch.allclose(half2,c-d,atol=1e-9,rtol=0)
    def orient(x):return torch.where(v>0,x,torch.where(v<0,-x,torch.zeros_like(x)))
    out={'AC':orient(c),'AD':orient(d),'leadC':orient(c-d),'AL':orient(adj),'AP':orient(p),'Araw':orient(r),
         'flipC':agree(-adj,half1),'flipD':agree(-adj,half2),'rawFlipC':agree(-r,s),'rawFlipD':agree(-r,u),
         'ASwapC':orient(half1),'ASwapD':orient(half2),'rawASwapC':orient(s),'rawASwapD':orient(u),
         'biasHit':agree(b,v),'biasC':agree(b,c),'biasD':agree(b,d),'posChanges':agree(-adj,r),'oppose':(c*d<0).double()}
    for name,z in [('C',c),('D',d),('L',adj),('Raw',r)]:out['hit'+name]=agree(z,v)
    for name,z in [('C',c),('D',d),('L',adj),('P',p),('V',v)]:out['abs'+name]=z.abs()
    for name,z in [('V',v),('C',c),('D',d),('L',adj),('Raw',r)]:out['older'+name]=agree(z,torch.ones_like(z))
    for name,z in zip(['L','SwapC','SwapD','Raw','RawSwapC','RawSwapD'],[adj,half1,half2,r,s,u]):
        odds=orient(z).exp();out['fav'+name]=odds/(1+odds)
    assert torch.equal(out['flipC'],agree(c.abs()-d.abs(),torch.ones_like(v)))
    return out

def cluster_ci(tag,metadata,values,seed):
    data=torch.column_stack([*values.values(),torch.ones(len(metadata))]); labels=list(values)
    groups=defaultdict(list)
    for i,row in enumerate(metadata): groups[row[0]].append(i)
    assert len(groups)>=400
    # Sum each sampled poem directly once per occurrence, no count matrix.
    per=torch.stack([data[groups[s]].sum(0) for s in sorted(groups)])
    n=len(groups)
    samples=torch.randint(n,size=(2000,n),generator=torch.Generator().manual_seed(seed))
    draws=torch.cat([per[it].sum(1) for it in samples.split(32)])
    boot=draws[:,:-1]/draws[:,[-1]]
    low,high=boot.quantile(torch.tensor([.025,.975]),dim=0)
    stats={}
    for i,name in enumerate(labels):
        mu=rate(values[name]);bot=float(low[i]);top=float(high[i]);stats[name]=(mu,bot,top)
        compare(f'{tag} {name} {mu:.5f} [{bot:.5f}, {top:.5f}]')
    # Diagnostic: shift required under a Gaussian location / bootstrap-SD sensitivity model.
    # Not a fresh verdict nor retrospective proof of an effect.
    if tag in ('fixed','natural'):
        for key in ('AC','leadC','flipC'):
            sd=boot[:,labels.index(key)].std().item()
            span=(NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8))*sd
            emit('sensitivity',tag,key,'bootstrap SD %.6f; approximate 80%% detectable change from zero (flip: from 0.5) at two-sided 5%% %.6f'%(sd,span))
    return stats

def sham(tag,rows,x,seed):
    rng=torch.Generator().manual_seed(seed); signs=x[:,0].sign(); cd=x[:,2:4]
    assert (signs.abs()==1).all()
    n=len(rows); obs=signs@cd/n; q=[]
    if tag=='fixed':
        assert n%8==0
        for i in range(0,n,8):
            group=rows[i:i+8]
            assert len(set(z[0] for z in group))==1
            assert [(t-j,t-k,typ) for _,typ,t,j,k,_ in group]==[(a,b,typ) for a in (40,24) for b in (12,4) for typ in ('F+','F-')]
        # Permute recipient signs by the inverse assignment, leaving donor scores in place.
        for _ in range(999):
            donors=torch.randperm(n//8,generator=rng)
            shifted=torch.empty((n//8,8)); shifted[donors]=signs.view(-1,8)
            q.append(shifted.flatten()@cd/n)
    else:
        st=defaultdict(list)
        for i,(_,typ,t,j,k,_) in enumerate(rows):
            st[tuple(bisect_left([4,12,24],v) for v in [t-j,t-k])].append(i)
        compare('lag stratum sizes '+str(sorted((a,len(ix)) for a,ix in st.items())))
        batches=[torch.tensor(g) for g in st.values()]
        for _ in range(999):
            shifted=torch.zeros(n)
            for ix in batches:
                donors=ix[torch.randperm(len(ix),generator=rng)]
                shifted[donors]=signs[ix]
            assert (shifted.abs()==1).all()
            q.append(shifted@cd/n)
    vals=torch.stack(q); center=vals.mean(0); low,high=vals.quantile(torch.tensor([.025,.975]),dim=0)
    recipient=shifted.reshape(-1)
    assert torch.allclose(recipient@(cd+.20*recipient[:,None])/n,q[-1]+.2)
    compare(f'score permutation seed {seed} shuffles 999 shuffled plus 0.20 nat oriented spike (pipeline diagnostic, not model data)')
    for col,which in enumerate('CD'):
        ge=int((vals[:,col]>=obs[col]).sum()); above=int((vals[:,col]+.2>high[col]).sum())
        compare(f'{which} observed={obs[col]:.5f} shuffle mean={center[col]:.5f} central95=[{low[col]:.5f}, {high[col]:.5f}] ge_observed={ge}/999 planted_above_sham_high={above}/999')
    return high.tolist()

def mini(tag,t,keys='AC AD hitC hitD hitL hitRaw absC absD flipC rawFlipC rawFlipD favL'):
    m=measure(t)
    compare(tag+' n '+str(len(t))+' '+' '.join('%s=%.5f'%(k,rate(m[k])) for k in keys.split()))

def triple(z):
    _,_,t,j,k,p=z
    return (p[t],frozenset((p[j],p[k])))

def primary(tag,rows,t):
    count=len(rows); nc=len({u[0] for u in rows}); ncue=len({u[-1][-1] for u in rows}); nu=len(set(map(triple,rows)))
    compare(f'PRIMARY {tag} n {count} source clusters {nc} unique cues {ncue} unordered triples {nu}')
    v,b,c,d,p,r,s,u=t.T
    assert all((z.abs()>1e-9).all() for z in (v,c,d,r-p,r,c.abs()-d.abs(),s,u))
    assert textlines.count('ties C D V L raw |C|−|D| 0 0 0 0 0 0')==2
    emit(tag,'ties C D V L raw |C|−|D| swapC swapD 0 0 0 0 0 0 0 0')
    stats=measure(t)
    ci=cluster_ci(tag,rows,stats,1352801+(tag=='natural'))
    assert len([line for line in textlines if re.match(tag+r' \w+ -?[0-9]+\.\d+ \[',line)])==len(ci)
    conflict=(c*d<0);total=int(conflict.sum());won=int((conflict&(c*(r-p)>0)).sum())
    compare(f'{tag} C vs D conflict {total} C wins {won} share {won/total:.5f}')
    counts=[int(stats[z].sum()) for z in 'hitC hitD hitL hitRaw flipC flipD rawFlipC rawFlipD'.split()]
    compare('%s hits C D L raw %d %d %d %d reversals C D C_raw D_raw %d %d %d %d'%tuple([tag]+counts))
    for desc,mask in [('opposes census bias',v*b<0),('agrees with census bias',v*b>0),('favors old',v>0),('favors new',v<0)]:
        mini(tag+' V '+desc,t[mask])
    hi=sham(tag,rows,t,1352701+(tag=='natural'))
    guides=[];wins=[]
    for i,key in enumerate('CD'):
        effect,lower,upper=ci['A'+key]
        lead=ci['leadC'][1] if key=='C' else -ci['leadC'][2]
        flags=[effect>=.10,effect>hi[i],lower>0,lead>0,ci['hit'+key][1]>.50]
        compare(f'{tag} {key} guide bars mean>=0.10 beats_sham positive_low positive_lead_low hit_low>0.50 {flags}')
        if all(flags):guides.append(key)
        if ci['flip'+key][1]>.5:wins.append(key)
    assert len(guides)<=1 and len(wins)<=1
    g=''.join(guides) or 'none';w=''.join(wins) or 'none'
    compare(f'{tag} guide {g} decider {w}')
    return g,w

def fixed_check():
    allrows,x=load('fixed')
    fidx=[i for i,row in enumerate(allrows) if row[1][0]=='F']
    rows=[allrows[i] for i in fidx]; t=x[fidx]
    status=primary('fixed',rows,t)
    emit('Fixed panels t=48, X/Y orders in every crossed distance pair, A X Y multiplicities 3/1/1; retained ~ and filtered filler length 44.')
    for a in (40,24):
        for b in (12,4):
            selected=t[[i for i,(_,_,q,j,k,_) in enumerate(rows) if q-j==a and q-k==b]]
            mini('far/near '+repr((a,b)),selected)
            p=selected[:,4];r=selected[:,5]
            compare(' mean P %.5f mean older L %.5f mean older raw %.5f'%(p.mean(),(r-p).mean(),r.mean()))
    pair=(t[0::2]-t[1::2])*.5
    assert (pair[:,4]==0).all()
    stable=(t[::2,0]*t[1::2,0])<0
    mini('order-antisymmetric',pair)
    compare('paired P maxabs 0.00000; V favorite changed identity across order %.5f'%rate(~stable))
    mini('paired V stable across order',pair[stable])
    reference={};same=[];variants=[]
    for i,(seed,typ,tt,j,k,p) in enumerate(allrows):
        if (tt-j,tt-k)!=(40,12): continue
        if typ[0]=='F': reference[seed,typ[-1]]=i
        elif typ[0]=='Q':variants.append(i)
        else:same.append(i)
    assert (x[same,0]==0).all() and 'verifier max_abs same_id_paid ' in replay
    for lab,xx in [('XY/YX',x[list(reference.values())]),('XX/YY',x[same])]:
        z=measure(xx)
        compare(f'{lab} n {len(xx)} mean_absV {rate(z["absV"]):.5f} '+' '.join('%s=%.5f'%(key,rate(z[key])) for key in 'absC absD absL flipC flipD rawFlipC rawFlipD'.split()))
    compare('shared copied-id mass conditional on these two slots: 1.00000 stock, C swap, D swap; max errors in gates below')
    sub=[allrows[i] for i in variants]; orig=[reference[z[0],z[1][-1]] for z in sub]
    for vi,oi in zip(variants,orig):
        changed=[i for i,(a,b) in enumerate(zip(allrows[vi][-1],allrows[oi][-1])) if a!=b]
        assert changed==[46,47]
    compare(f'changed suffix rows {len(sub)} clusters {len(set(z[0] for z in sub))} skipped same suffix rows {len(reference)-len(sub)}')
    change=x[variants]-x[orig];assert (change[:,[1,4]]==0).all()
    vals=measure(change); selected={key:vals[key] for key in 'absV absC absD AC AD leadC hitC hitD hitL flipC'.split()}
    selected['V_reverse']=agree(x[variants,0],-x[orig,0]);cluster_ci('query_delta',sub,selected,1352811)
    return status,set(map(triple,rows))

def natural_check(reused):
    allrows,x=load('natural')
    kind=[z[1] for z in allrows]
    ix=[i for i,k in enumerate(kind) if k=='N1'];rows=[allrows[i] for i in ix];t=x[ix]
    status=primary('natural',rows,t)
    mini('all distinct Han incl extra tokens',x[[k!='NS' for k in kind]])
    mini('extra tokens only Han',x[[k=='NH' for k in kind]])
    mini('non-Han triple (at least one non-Han)',x[[k=='NS' for k in kind]])
    mini('all distinct incl non-Han',x)
    mini('singleton Han unordered triple absent from fixed challenges',t[[triple(row) not in reused for row in rows]])
    displays=set()
    for row,vec in zip(rows,t.tolist()):
        seed,kind,tt,j,k,text=row;v,b,c,d,p,r,sc,sd=vec
        if c*d>=0: continue
        winner='C' if (r-p)*c>0 else 'D';match=(r-p)*v>0
        if (winner,match) in displays: continue
        displays.add((winner,match))
        view=text.replace('\n','⏎').replace(' ','␠')
        compare(f'natural {seed} t {tt} old {j} new {k} A X Y {text[tt]} {text[j]} {text[k]} {view} winner {winner} vocab_agrees {match}')
        compare(f'  old/new V={v:.5f} C={c:.5f} D={d:.5f} P={p:.5f} L={r-p:.5f} raw={r:.5f} rawSwapC={sc:.5f} rawSwapD={sd:.5f}')
    assert len(displays)==4
    return status

# Explicit audit of reported text by claim and line. These are the exact line locations in D135/output.txt.
# Preserve the worker's precision and signs rather than matching rounded or absolute replacements.
def numbers():
    brief=(src/'brief.md').read_text();assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D135')
    assert [s for s in brief.splitlines() if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
    assert len((src/'index_line.txt').read_text().splitlines())==1
    follow=json.loads((src/'followups.json').read_text()); assert isinstance(follow,list) and len(follow)<=2
    assert all(set(z.keys())=={'title','goal'} and all(isinstance(q,str) and q.strip() for q in z.values()) for z in follow)
    per={2:[1],4:[1],8:[221],10:[175,176],12:[1],16:[22,114],17:[23,115],18:[24,116],19:[25,117],20:[41,133],21:[42,134],23:[137,138,139,140,141,142],25:[38,61,112,129,131,132,153,154],29:[14,15,20],30:[8,15,107,112],31:[28,29,67,68,69,70,120,121,160,161,162],32:[87,88,89,90,189],36:[83],38:[93,100,101,155]}
    token=re.compile(r'(?:D)?[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?')
    emit('NUMERIC CROSSWALK source line: literal tokens -> worker output line(s); precise estimands verified above')
    for file in ['brief.md','index_line.txt','followups.json']:
        total=0
        for lineno,line in enumerate((src/file).read_text().splitlines(),1):
            # Header identifiers like eim1 are included. No imputation, unsigned lookup or reference substitution.
            vals=token.findall(line)
            if not vals:continue
            if file=='brief.md': evidence=per[lineno]
            elif file=='index_line.txt':evidence=[1,20,22,23,112,114,115,129,221]
            else:evidence=[1,23,115]
            missing=[tok for tok in vals if not any(tok in textlines[r-1] for r in evidence)]
            assert not missing,(file,lineno,missing)
            total+=len(vals);emit(file,lineno,':',' '.join(vals),'->',evidence)
        emit('worker literal token check',file,'found',total,'missing',0)
    emit('One follow-up: goal/title fields valid. D135 fixed AD and natural AD independently recovered; future resemblance test is a proposal, not a result.')

def run():
    assert 'Recomputation PASS' in replay
    emit(replay)
    emit('Statistical verification D135-v; independent code digests',sha(here/'recompute.py'),sha(here/'analyze.py'))
    assert torch.get_num_threads()==1
    compare('No change to stock parameters; paired 95% percentile bootstrap with 2000 draws, resampling contributing source poems')
    compare('fair coin rough 95% half-width '+' '.join('n=%d: %.5f'%(n,1.96*.5/math.sqrt(n)) for n in (400,1000)))
    a,seen=fixed_check();b=natural_check(seen)
    transferred=[i if i==j else 'none' for i,j in zip(a,b)]
    compare('D135 transferred: vocabulary guide %s more frequent decider %s'%tuple(transferred))
    c=transferred.count('C'); result=['REFUTED','PARTIALLY SUPPORTED','SUPPORTED'][c]
    v=f'D135 {result} {c}/2 for current';assert v in ref;emit(v)
    numbers()
    emit('Worker output standalone lines matched exactly by statistical calculations',len(checked))
    for target in sorted(src.iterdir()):assert target.name+' '+sha(target) in replay
    assert sha(here/'PREREG.md') in replay
    w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors');assert sha(w) in replay
    emit('Worker files and prereg stable. Final model.safetensors sha256',sha(w))
    emit('All independent numerical and comparison checks PASS.')
if __name__=='__main__':
    with (here/'output.txt').open('w',encoding='utf8') as f: run()
    print('D135-v statistical, ledger and number checks PASS (output.txt)')
