"""D96-v: numeric and provenance checks followed by primary randomization checks.
No original worker code executed. Reuse only torch generator seeds and block shapes for replay.
"""
import sys
sys.dont_write_bytecode=True
import math, time, traceback, csv, re, statistics, collections
from pathlib import Path
from replay import init, sha, gate, record, readtable, rng, other, t
N=1999
end=1798251900 # 21:25 EST, leaving finalization reserve
log=(other/'output.txt').read_text()
rows={d['matrix']:d for d in readtable('atlas')}
spec=collections.defaultdict(list)
for d in readtable('spectra'):spec[d['matrix']].append(d)

def assertclose(a,b,eps=1e-10):
    assert math.isclose(float(a),float(b),abs_tol=eps,rel_tol=eps),(a,b)
def cv(a):
    u=a.mean(-1,keepdim=True)
    return ((a/u-1).square().mean(-1)).sqrt()
def normstat(a):
    b=a.square(); row=cv(b.sum(-1).sqrt()); col=cv(b.sum(-2).sqrt())
    return t.maximum(row*math.sqrt(a.shape[-1]),col*math.sqrt(a.shape[-2])),col
def pr(x):
    z=x@x.mT
    return z.diagonal(dim1=-2,dim2=-1).sum(-1).square()/z.square().sum((-1,-2))
def pval(flag):return (flag.sum().item()+1)/(flag.numel()+1)
def batches():return [32]*(N//32)+[N%32]
def signs(shape,g):return (t.empty(shape).bernoulli_(.5,generator=g)-.5)*2

def receipts():
    record('D96 source audit',sha(__file__),'target output',sha(other/'output.txt'))
    assert log.count(sha(other/'PREREG.md'))==2 and 'GATES ALL PASS' in log and 'Traceback' not in log
    for item in ['analyze.py','PREREG.md','spectra.tsv','norms.tsv','atlas.tsv','cuts.tsv','poem_costs.tsv','poem.txt']:
        s=sha(other/item);assert s in log;record(item,s)
    for name in ['index_line.txt','brief.md']:
        txt=(other/name).read_text(); nums=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?',txt)
        assert all(q in log for q in nums)
        record('literal check',name,sha(other/name),len(nums),'missing=0; original tokens', ' '.join(nums))
    assert len((other/'index_line.txt').read_text().splitlines())==1
    assert (other/'PREREG.md').stat().st_mtime<(other/'analyze.py').stat().st_mtime<(other/'output.txt').stat().st_mtime
    record('mtimes: original PREREG < analyze.py < output; digests match; not external timestamps')
    # Independent per-poem aggregation (including percentiles of bootstrapped means)
    vals={}; err=0.; rr=rng(968000); sample=t.randint(0,96,(2000,96),generator=rr)
    for x,y in zip(readtable('cuts'),readtable('poem_costs'),strict=True):
        k=x['matrix']; cut=x['cut']; assert y['cut']==cut and y['matrix']==k and (k,cut) not in vals
        total=t.tensor([float(y[str(seed)]) for seed in range(960001,960097)])
        vals[k,cut]=total.mean().item()
        lo,hi=t.quantile(total[sample].mean(1),t.tensor([.025,.975])).tolist()
        exp=[vals[k,cut],float(total[:48].mean()),float(total[48:].mean()),lo,hi]
        err=max(err,*(abs(a-float(x[b])) for a,b in zip(exp,['mean','first','last','lo95','hi95'])))
        assert float(x['p95'])<=float(x['p99'])<=float(x['max'])
        if k=='ALL':
            line=next(a for a in log.splitlines() if a.startswith('JOINT last='+cut[4:]+' '))
            assert all(f'{float(x[col]):.9f}' in line for col in ['mean','lo95','hi95','max','stress'])
    assert len(vals)==7+26*26 and err<1e-12
    record('poem_costs.tsv vs cuts.tsv',len(vals),'rows x 96, splits and percentile bootstrap (2000), max delta',err)
    hits=[]; power=[]; rel=[]; cheaper=[]; bands=[]; leading=[]; crosses=[]
    for k,d in rows.items():
        tl=vals[k,'last32']; hd=vals[k,'first32']; rnd=[vals[k,f'random{i}'] for i in range(8)]; eq=[vals[k,f'equal_spectrum{i}'] for i in range(8)]
        r=statistics.median(rnd);e=statistics.median(eq)
        for val,col in [(r,'rand'),(e,'eq'),(tl,'tail'),(hd,'head'),(tl/r,'ratio'),(tl/e,'eqratio')]:assertclose(val,d[col],1e-12)
        line=next(x for x in log.splitlines() if x.startswith('TAIL '+k+' '))
        for tag,val in [('mean',tl),('random32',r),('equal32',e),('top32',hd)]:assert tag+'='+f'{val:.9f}' in line
        ok=tl<=.001 and tl<=r*.25 and r>.001; assert d['h3']==str(ok)
        if ok:hits.append(k)
        if r>.001:power.append(k)
        if hd>.001:leading.append(k)
        if tl<=.001 and tl<=r/4:rel.append(k)
        if tl<e:cheaper.append(k)
        b=[vals[k,f'{i+1}:{i+16}'] for i in range(0,128,16)]
        if b[-1]<min(b[:-1]):bands.append(k)
        if min(rnd)<=.001<max(rnd):crosses.append(k)
    record('H3 saved-data reanalysis',f'{len(hits)}/26','absolute+relative',len(rel),'power',len(power),'leading>.001',len(leading),'tail<scrambled',len(cheaper),'last16 strictly cheapest',len(bands))
    record('sensitivity only: random control draws straddle .001 (not a veto)',len(crosses),crosses)
    # Drop any one of the eight draws for each matrix independently: worst/best possible pass counts.
    low=[]; high=[]
    for k in rows:
        tl=vals[k,'last32']; rd=[vals[k,'random'+str(j)] for j in range(8)]
        testmed=[statistics.median(rd[:j]+rd[j+1:]) for j in range(len(rd))]
        passes=[x>.001 and tl<=x/4 and tl<=.001 for x in testmed]
        if all(passes):low.append(k)
        if any(passes):high.append(k)
    record('D96-v exploratory H3 robustness: arbitrary omission of one random deletion per matrix, lower and upper passes',len(low),len(high),'original bar 13; can flip',sorted(set(high)-set(low)))
    assert [len(g) for g in (hits,rel,power,leading,cheaper,bands)]==[23,26,23,26,26,26]
    return len(hits)

def observed(m,keys):
    w=m.W; data=readtable('norms'); normerr=0.; specerr=0.; n=0; nsv=0
    for row in data:
        k=row['matrix']; j=int(row['index0']); x=w[k]; v=x[j] if row['axis']=='row' else x[:,j]
        normerr=max(normerr,abs(float(v.square().sum().sqrt())-float(row['L2'])))
        assertclose(v.square().sum()/x.square().sum(),row['fraction_sq'])
        if row['label']:assert row['label']=={'\n':'⏎',' ':'␣'}.get(m.vocab[j],m.vocab[j])
    assert normerr<1e-10
    for k in keys:
        x=w[k]; d=rows[k]; v=t.linalg.svdvals(x.T); nsv+=v.numel(); r=pr(x)
        assert len(spec[k])==128
        specerr=max(specerr,(v-t.tensor([float(item['sigma']) for item in spec[k]])).abs().max().item())
        assertclose(r,d['pr']); assertclose(x.square().sum()/v[0].square(),d['stable'])
        assertclose(100*v[-32:].square().sum()/x.square().sum(),d['tail_pct'])
        cdf=v.square().cumsum(0)/x.square().sum()
        for q in (90,99):assert t.searchsorted(cdf,q/100).item()+1==int(d['k'+str(q)])
        assert int((v>v[0]*1e-6).sum())==int((v>v[0]*1e-12).sum())==128
        for x1,sh in zip(v,spec[k]):assertclose(x1.square()/x.square().sum(),sh['weight_share'])
        n+=x.numel()
        ctr=x-x.mean(0)-x.mean(1,keepdim=True)+x.mean()
        block=log.split('M '+k+' shape=')[1].split('\n\n')[0]
        assert f'PR={r:.5f} PR_double_center={pr(ctr):.5f}' in block
        record('observed',k,'PR',f'{r:.5f}','center',f'{pr(ctr):.5f}','right nullity',x.size(1)-len(v),'column CV',f'{normstat(x)[1]:.6f}')
    assert specerr<1e-10 and len(data)==7168 and n==491520 and nsv==3328
    anchor=pr(m.embed-m.embed.mean(0)); assert round(float(anchor),1)==42.3
    D=w['descriptors']; s=t.linalg.svdvals(D.T); assert t.linalg.matrix_rank(D)==128
    record('D07 anchor',f'{anchor:.1f}','all',nsv,'trained singular values rank thresholds 1e-12,1e-6 clear. Observed spectra and lengths discrepancies',specerr,normerr,'sheet min',f'{s[-1]:.9g}')
    # Every projected squared norm by orthonormal basis of the cancellation space: no matrix inverse.
    K=t.linalg.qr(t.cat([-D.T,t.eye(128)])).Q
    assert (t.cat([t.eye(384),D.T],1)@K).abs().max()<1e-12
    for i,side in enumerate(['input','output']):
        a=w[side+'.word']; b=w[side+'.meaning']; scale=100/(a.square().sum()+b.square().sum()); g=rng(966000+i)
        c=b@K[384:]; orig=scale*((a@K[:384]+c).square().sum()); z=[]
        for size in batches():
            indices=t.stack([t.randperm(384,generator=g) for j in range(size)])
            z.append((a.T[indices].mT@K[:384]+c).square().sum((1,2))*scale)
        null=t.cat(z); p=pval(null<=orig); line=next(x for x in log.splitlines() if x.startswith('GAUGE '+side+' '))
        assert f'{orig:.6f}' in line and f'{null.median():.6f}' in line and f'pLow={p:.6f}' in line
        record('QR cancel',side,f'{orig:.6f}',f'shuffle median={null.median():.6f} p={p:.6f}')

def path(a,b,g):
    # Explicitly form the product with random signed row permutations of the second factor.
    obs=(a@b).square().sum(); d=b.size(0); null=[]
    for n in batches():
        rows=t.stack([t.randperm(d,generator=g) for _ in range(n)]); signs0=signs((n,d),g)
        prod=t.bmm((a[None,:,:]*signs0[:,None,:]),b[rows])
        null.append(prod.square().sum((1,2)))
    vals=t.cat(null); ratio=obs/vals.median(); p=pval(vals>=obs)
    return float(obs),float(ratio),p, bool(ratio>=1.25 and p<=.05/14)

def paths(m):
    w=m.W; passes=[]; order=0
    for stem in sorted(k[:-2] for k in w if k.endswith('.q')):
        pairs=[(stem+'.'+part,q.T,k) for q,k,part in zip(w[stem+'.q'].chunk(2),w[stem+'.k'].chunk(2),['prev','now'])]
        if stem+'.v' in w:pairs.append((stem+'.OV',w[stem+'.o'],w[stem+'.v']))
        for key,a,b in pairs:
            obs,ratio,p,ok=path(a,b,rng(964000+order)); order+=1
            line=next(x for x in log.splitlines() if x.startswith('PATH '+key+' '))
            assert f'F2={obs:.7g}' in line and f'gain={ratio:.6f} p={p:.6f}' in line and f'H4={int(ok)}' in line
            if ok:passes.append(key)
            record('direct H4',key,f'F2={obs:.7g}',f'gain={ratio:.6f} p={p:.6f}',ok)
    record('H4',f'{len(passes)}/{order}'); assert len(passes)==14;return len(passes)

def control_matrices():
    g=rng(965000); z=t.randn(128,128,generator=g); spike=z+.65*(signs((128,1),g)*signs((1,128),g)); hetero=z.clone();hetero[:,:12]*=4
    a=z.clone();a[:,:16]*=6; b=t.randn(128,128,generator=g)
    for key,mat in [('uncoupled',b),('aligned',a.T)]:
        obs,r,p,ok=path(a,mat,g); line=f'control {key} H4={int(ok)} gain={r:.6f} p={p:.6f}'; record(line);assert line in log
    return [('iid',z),('spike',spike),('inflated',hetero)]

# PR null computed via Gram trace and squared sum, no eigenvalues needed. Edge and rank envelopes checked separately in the same pass if budget allows.
def ensemble(x,kind,seed,edges):
    g=rng(seed); tr=[]; top=[]; ds=[]; cols=[]
    for n in batches():
        shape=(n,*x.shape)
        if kind=='G':
            y=t.randn(shape,generator=g); y=y/y.square().sum((-2,-1),keepdim=True).sqrt()
        elif kind=='S':y=x*signs(shape,g)
        else:y=t.stack([x.flatten().index_select(0,t.randperm(x.numel(),generator=g)) for _ in range(n)]).view(shape)
        if kind=='P':
            d,c=normstat(y); ds.append(d);cols.append(c)
        if kind=='S':
            assert t.equal(y.abs(),x.abs().expand_as(y))
            tr.append(pr(y))
        if edges:
            gram=t.bmm(y,y.mT)
            eig=t.linalg.eigvalsh(gram,UPLO='U')
            assert eig.min()>-1e-10; top.append(eig.flip(-1).clamp_min(0).sqrt())
    return [t.cat(z) if z else None for z in (tr,ds,cols,top)]

def test(x,i,edges):
    shift,_,_,sb=ensemble(x,'S',963000+i,edges); _,disp,col,pb=ensemble(x,'P',962000+i,edges)
    d=normstat(x)[0]; ratio=float(pr(x)/shift.median()); q=float(d/disp.median()); p1=pval(shift<=pr(x));p2=pval(disp>=d)
    return ratio,p1,ratio<=.8 and p1<=.05/26,q,p2,q>=1.3 and p2<=.05/26,sb,pb,col,disp

def nulls(m,keys):
    for j,(key,x) in enumerate(control_matrices()):
        r,p1,h1,q,p2,h2,*_=test(x,100+j,False)
        line=f'control {key} H1={int(h1)} PRratio={r:.5f} pS={p1:.6f} H2={int(h2)} CVratio={q:.5f} pP={p2:.6f}'
        record(line);assert line in log
    yes1=set();yes2=set();gcache={}; counts=collections.Counter(); peak=0; checked=0; peakerr=0.
    record('primary H1 and H2 replay draws',N,'each; target all edge ensembles unless remaining time tight')
    for i,key in enumerate(keys):
        x=m.W[key]; atlas=rows[key]; width=x.size(1); sv=t.linalg.svdvals(x)
        edges=(end-time.time())>(len(keys)-i)*18
        r,p1,h1,q,p2,h2,sb,pb,col,disp=test(x,i,edges)
        if h1:yes1.add(key)
        if h2:yes2.add(key)
        assertclose(r,atlas['r1']);assertclose(q,atlas['r2'])
        assert atlas['h1']==str(h1) and atlas['h2']==str(h2)
        block=log.split('M '+key+' shape=')[1].split('\n\n')[0]
        assert f'PRratio={r:.6f} pS={p1:.6f} H1={int(h1)}' in block and f'CVratio={q:.6f} pP={p2:.6f} H2={int(h2)}' in block
        assert f'{col.median():.7g}' in block
        if edges:
            if width not in gcache:gcache[width]=ensemble(x,'G',961000+width,True)[-1]
            for kind,b in [('G',gcache[width]*x.square().sum().sqrt()),('P',pb),('S',sb)]:
                threshold=t.quantile(b[:,0],.95); n=int((sv>threshold).sum()); ptop=pval(b[:,0]>=sv[0]); peak+=int(ptop==.0005)
                assert f'pHigh={ptop:.6f} edge95={threshold:.7g} n>edge={n}' in block and n==int(atlas['n'+kind])
                bands=t.quantile(b,t.tensor([.025,.5,.975]),dim=0).T
                target=t.tensor([[float(row[kind+'_'+name]) for name in ('q025','median','q975')] for row in spec[key]])
                peakerr=max(peakerr,float((bands-target).abs().max())); counts[kind]+=n
            checked+=1
        record('replay',key,f'H1 {int(h1)} PRratio={r:.6f} pS={p1:.6f}; H2 {int(h2)} CVratio={q:.6f} pP={p2:.6f} shuffle column CV median={col.median():.7g}', 'edge checks',edges)
        if abs(q-1.30)<.005:
            # Illumination of MC noise near an effect cutoff, not a new decision rule.
            z=disp.sort().values; d=normstat(x)[0]
            record('diagnostic: ratio range using order statistics near median (index 956..1042)',key,f'{d/z[1042]:.6f}..{d/z[956]:.6f}')
    record('H1',f'{len(yes1)}/26','misses',sorted(set(keys)-yes1),'H2',f'{len(yes2)}/26','misses',sorted(set(keys)-yes2),'both',f'{len(yes1&yes2)}/26')
    record('edge counts G/P/S',counts['G'],counts['P'],counts['S'],'over',checked,'matrices; all draws beaten',peak,'of',3*checked,'band discrepancy',peakerr)
    assert peakerr<1e-8 and peak==3*checked
    if checked==26:assert [counts[k] for k in 'GPS']==[191,191,174]
    return len(yes1),len(yes2)

def main():
    m,keys=init();h3=receipts();observed(m,keys);h4=paths(m);h1,h2=nulls(m,keys)
    cc=[h1,h2,h3,h4];bars=[13,13,13,7];n=sum(v>=b for v,b in zip(cc,bars))
    record('re-derived',cc,'bars',bars,'SUPPORTED' if n==4 else 'not all pass',f'{n}/4');assert cc==[22,22,23,14]
    gate(); record('static audit PASS')
if __name__=='__main__':
    with open('output.txt','a',buffering=1) as f:
        sys.stdout=f
        try:main()
        except Exception:traceback.print_exc(file=f);raise
