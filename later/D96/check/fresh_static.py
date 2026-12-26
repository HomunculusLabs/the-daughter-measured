"""D96-v. Independent static test: MC via stored-scale Gram invariants; direct bridge products. No D96 imports."""
import sys
sys.dont_write_bytecode=True
import math,re,traceback
from collections import defaultdict
from fresh_joint import t, init, read, check, O, generator, sign, tick

N=1999

def groups():
    for begin in range(0,N,32):yield min(32,N-begin)

def energy(x):return (x*x).sum((-1,-2))

def pr(x):
    v=t.linalg.svdvals(x).square();w=v/v.sum()
    return float(1/w.dot(w))

def dispersion(x):
    # Euclidean lengths; population CV as root mean square fractional deviation.
    def cv(x):return ((x/x.mean(-1,keepdim=True)-1).square().mean(-1)).sqrt()
    c2=x.square(); r=cv(c2.sum(-1).sqrt());c=cv(c2.sum(-2).sqrt())
    return r,c,t.maximum((x.shape[-1]**.5)*r,(x.shape[-2]**.5)*c)

def tailp(v,z,high=True):
    diff=z-v if high else v-z
    assert len(z)==N
    return (1+int((diff>=0).sum()))/(len(z)+1)

def match(a,b,tol=2e-10):
    assert math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol),(a,b,tol)

def test_bridge(left,right,rng):
    # No trace shortcut. Multiply left by each scrambled right, sum all squared entries.
    size=right.shape[0]; real=energy(left@right)
    sims=[]
    for b in groups():
        shuffle=t.cat([t.randperm(size,generator=rng) for _ in range(b)])
        factors=right.index_select(0,shuffle).reshape(b,*right.shape)*sign((b,size),rng).unsqueeze(2)
        sims.append(energy(t.bmm(left.expand(b,-1,-1),factors)))
    vals=t.cat(sims); gain=float(real/vals.median()); p=tailp(real,vals)
    return gain,p,gain>=1.25 and p<=.05/14,float(real)

def bridges(W):
    heads=[f'layers.{l}.heads.{j}' for l in range(2) for j in range(2)]
    paths=[]
    for key in heads+['pointer']:
        q=W[key+'.q']; k=W[key+'.k']
        for label,q1,k1 in zip(['prev','now'],q.chunk(2),k.chunk(2)):
            paths.append((key+'.'+label,q1.T,k1))
        if key in heads:paths.append((key+'.OV',W[key+'.o'],W[key+'.v']))
    assert len(paths)==14
    good=0
    for i,(label,a,b) in enumerate(paths):
        gain,p,yes,sq=test_bridge(a,b,generator(964000+i))
        line=next(u for u in O.splitlines() if u.startswith('PATH '+label+' '))
        for val in [f'gain={gain:.6f}',f'p={p:.6f}',f'F2={sq:.7g}',f'H4={int(yes)}']:assert val in line,(val,line)
        print(f'{label} F2={sq:.7g} gain={gain:.6f} p={p:.6f} H4={yes}');good+=int(yes)
    tick('direct products H4',good,'of',len(paths));return good

# Two independent implementations for observed and reference statistics: SVD and Gram moments.
def null(x,i,kind,spectral):
    a,b=x.shape; gen=generator({'P':962000+i,'S':963000+i,'G':961000+b}[kind])
    vals=[];sig=[]
    for batch in groups():
        if kind=='S':
            y=sign((batch,a,b),gen)*x
            assert t.equal(y.abs(),x.abs().expand_as(y))
        elif kind=='P':
            indices=t.cat([t.randperm(a*b,generator=gen) for j in range(batch)])
            y=x.flatten().index_select(0,indices).view(batch,a,b)
        else:
            z=t.randn((batch,a,b),generator=gen); y=z/energy(z).sqrt().view(-1,1,1)
        gram=t.bmm(y,y.transpose(1,2))
        tr=gram.diagonal(dim1=1,dim2=2).sum(1)
        assert (tr-(1 if kind=='G' else energy(x))).abs().max()<1.e-10
        vals.append(t.stack([tr.square()/energy(gram),*dispersion(y)],1))
        if spectral:
            # Inspect the opposite Gram triangle; the observed spectrum comes from SVD, not eigenvalues.
            s=t.linalg.eigvalsh(gram,UPLO='U').flip(1)
            assert s.min()>-1.e-12
            sig.append(s.clamp_min(0).sqrt())
    return t.cat(vals),t.cat(sig) if sig else None

def classify(x,P,S):
    realpr=pr(x); realdisp=dispersion(x)[-1]; pv1=tailp(realpr,S[:,0],False); pv2=tailp(realdisp,P[:,3]);
    r1=float(realpr/S[:,0].median());r2=float(realdisp/P[:,3].median())
    return r1,pv1,r1<=.8 and pv1<=.05/26,r2,pv2,r2>=1.30 and pv2<=.05/26

def controls():
    gen=generator(965000); noise=t.randn((128,128),generator=gen)
    direction=sign((128,1),gen)*sign((1,128),gen); boost=t.ones(128);boost[:12]=4
    for j,(label,x) in enumerate([('iid',noise),('spike',noise+.65*direction),('inflated',noise*boost)]):
        P,_=null(x,j+100,'P',False);S,_=null(x,j+100,'S',False)
        r,p,h1,d,u,h2=classify(x,P,S)
        text=f'control {label} H1={int(h1)} PRratio={r:.5f} pS={p:.6f} H2={int(h2)} CVratio={d:.5f} pP={u:.6f}'
        print(text);assert text in O
    a=noise.clone();a[:,:16]*=6
    for label,b in [('uncoupled',t.randn(noise.shape,generator=gen)),('aligned',a.T)]:
        g,p,ok,v=test_bridge(a,b,gen)
        text=f'control {label} H4={int(ok)} gain={g:.6f} p={p:.6f}'
        print(text);assert text in O
    tick('All fixed controls match; not a power estimate across training runs.')

def main():
    m=init();w=m.W
    fixed={'bias','descriptors','position.0','position.1','position.2'};train=set(w)-fixed
    chart={r['matrix']:r for r in read('atlas')};assert train==set(chart) and len(train)==26 and len(w)==31
    attrs=sum(w[k].numel() for k in train); total=sum(z.numel() for z in w.values())
    print(f'D96 EIM-1 inventory {len(train)}/{len(w)} {attrs:,} of {total:,} entries, frozen {sorted(fixed)}')
    assert attrs==491520 and total==638976
    emb=(w['input.word']+w['input.meaning']@w['descriptors']).T
    d7=pr(emb-emb.mean(0)); print(f'D07 centered raw embed PR {d7:.7f} rounds to {d7:.1f}'); assert round(d7,1)==42.3
    desc=t.linalg.svdvals(w['descriptors']); print(f'descriptor numerical rank {int((desc>desc[0]*1e-6).sum())} minimum {desc[-1]:.9g}')
    specs=defaultdict(list); norms=defaultdict(list)
    for r in read('spectra'):specs[r['matrix']].append(r)
    for r in read('norms'):norms[r['matrix'],r['axis']].append(r)
    codes={};ratmin=[];double={};nr=0;nn=0
    for k in chart:
        x=w[k]; u,s,v=t.linalg.svd(x,full_matrices=False); codes[k]=s; nr+=len(s)
        item=chart[k];row=specs[k];assert len(s)==len(row)==128
        assert ((u*s)@v-x).abs().max()<1e-11
        ratmin.append(float(s[-1]/s[0]));assert s[-1]>s[0]*1e-6
        for rank in ('rank6','rank12'):assert int(item[rank])==len(s)
        for flag,ax in [('row',1),('col',0)]:
            n=norms[k,flag];lens=t.sqrt(x.square().sum(ax));assert len(n)==len(lens)
            for j,r in enumerate(n):
                assert int(r['index0'])==j;match(r['L2'],lens[j]);match(r['fraction_sq'],lens[j]**2/energy(x));nn+=1
        for j,r in enumerate(row):
            assert int(r['rank1'])==j+1; match(s[j],r['sigma']);match(s[j]**2/energy(x),r['weight_share'])
            assert int(r['U_peak_i0'])==int(t.argmax(u[:,j].abs())) and int(r['V_peak_i0'])==int(t.argmax(v[j].abs()))
        c=x-x.mean(1,keepdim=True)-x.mean(0)+x.mean(); double[k]=pr(c)
        assert f'PR={pr(x):.5f} PR_double_center={double[k]:.5f}' in O
        match(item['pr'],pr(x)); match(item['stable'],energy(x)/s[0]**2)
        match(item['tail_pct'],100*float((s[-32:]**2).sum()/energy(x)))
        for pct in [90,99]:assert int(item[f'k{pct}'])==1+int(t.searchsorted(t.cumsum(s*s,0),energy(x)*pct/100))
        print(k,tuple(x.shape),f'PR={pr(x):.5f} PR_double_center={double[k]:.5f} right_null={x.shape[1]-len(s)}')
    tick('full row rank all modes at 1e-12 and 1e-6:',nr,'distinct row/column norms checked:',nn,'minimum relative sigma',min(ratmin))
    gp=bridges(w)
    controls()
    # MC first pass: all primary tests and descriptive spectral envelopes in one scan.
    # Sensitivity only, not a new decision: conservative median bounds from binomial order statistics.
    # Use round 0-based indices symmetric about the MC median, for an individual matrix and statistic.
    lower=955; upper=N-1-lower
    from fractions import Fraction
    conf=1-float(Fraction(2*sum(math.comb(N,j) for j in range(lower+1)),1<<N))
    print('Sensitivity of S and P medians only: single-reference coverage at least',conf,'order statistics',lower+1,upper+1)
    secure1=[];secure2=[]
    gauss={}; edge_counts=dict(G=0,P=0,S=0);top_floor=0;h1s=[];h2s=[];deltas=[]
    for i,k in enumerate(chart):
        x=w[k]; s=codes[k]; key=tuple(x.shape)
        if key not in gauss:gauss[key]=null(x,0,'G',True)
        P,sp=null(x,i,'P',True);S,ss=null(x,i,'S',True);G,sg=gauss[key]
        r,p,hit1,d,t2,hit2=classify(x,P,S)
        a=chart[k];match(r,a['r1']);match(d,a['r2']);assert (str(hit1),str(hit2))==(a['h1'],a['h2'])
        assert p==t2==.0005
        if k=='output.word':print(f'output.word column CV={dispersion(x)[1]:.6f}, P median={P[:,2].median():.8f}')
        if hit1:h1s.append(k)
        if hit2:h2s.append(k)
        for observed,draws,bar,stable,low_ok in [(pr(x),S[:,0],.80,secure1,True),(float(dispersion(x)[-1]),P[:,3],1.30,secure2,False)]:
            ordered=draws.sort().values
            l,u=observed/float(ordered[upper]),observed/float(ordered[lower])
            if l<=bar<=u: print('DESCRIPTIVE median-MC sensitivity near bar',bar,k,'ratio band',l,u)
            if (u<=bar if low_ok else l>=bar):stable.append(k)
        for key,spectra in [('G',sg*energy(x).sqrt()),('P',sp),('S',ss)]:
            bounds=t.quantile(spectra,t.tensor([.025,.50,.975]),dim=0)
            cited=t.tensor([[float(row[key+'_'+tag]) for row in specs[k]] for tag in ['q025','median','q975']])
            diff=float((bounds-cited).abs().max());deltas.append(diff)
            assert diff<1.e-8,(k,key,diff)
            edge=t.quantile(spectra[:,0],.95); num=int((s>edge).sum());edge_counts[key]+=num
            assert num==int(a['n'+key]); assert tailp(s[0],spectra[:,0])==.0005;top_floor+=1
        tick(k,f'PRratio={r:.6f} pS={p:.6f} H1={hit1} CVratio={d:.6f} pP={t2:.6f} H2={hit2}')
    print('H1 misses',sorted(train-set(h1s)),'H2 misses',sorted(train-set(h2s)))
    print('H1/H2/H4',len(h1s),len(h2s),gp,'also H1&H2',len(set(h1s)&set(h2s)))
    print('Still on passing side using adverse pointwise median bounds for H1 and H2, no new tests:',len(secure1),len(secure2))
    print('All top singular values p=0.000500',top_floor,'MC size',N,'edges q95',edge_counts,'rankwise maximum difference',max(deltas))
    check();tick('Fresh static gates PASS')

if __name__=='__main__':
    with open('fresh_static.log','w',buffering=1) as sys.stdout:
        try:main()
        except Exception:
            traceback.print_exc(file=sys.stdout); raise
