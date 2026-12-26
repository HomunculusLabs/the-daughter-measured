"""Independent paired reanalysis of stock forward.py, including adversarial checks.
Run dpy stats.py only after dpy forward.py. No code imported from the audit target.
"""
import sys
sys.dont_write_bytecode=True
import csv,re,math,itertools,hashlib,contextlib,os
from pathlib import Path
from statistics import fmean
import torch
from datetime import datetime
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
D=Path('../20261225-burn-D100')
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
original=(D/'output.txt').read_text()
lines=['']+original.splitlines()
marks='∅不沒別也還又只真再'
subjects='我你∅'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(path):return torch.load(path,weights_only=True,map_location='cpu')
def cols(seq,n=5):return ' '.join(f'{x:.{n}f}' for x in seq)
def tv(p,q):return (p-q).clamp(min=0).sum(-1)  # positive mass, equal to 1/2 L1

def require(line,*pieces):
    for s in pieces:
        assert str(s) in lines[line],(line,s,lines[line])

def ledger():
    # Context, not grep-anywhere. These are the source lines for each claim.
    maps={'brief.md':{2:[1],4:[1],8:[435,47,144,145,224,260],10:[172,173,76,77],16:[90,226],17:[93,227],18:[96,228],20:[243,244,255,344,345],22:[258,257,53,275,226,374],24:[47,46,7,52,20,35,36,37,16,49],28:[109,110,108,126,127],30:[447,448,457,459],32:[469,470,464,465],34:[299,288,310],38:[296]},'index_line.txt':{1:[435,47,144,145,255,258,459]},'followups.json':{4:[1,296,299]}}
    # A hyphen in EIM-1 or an ISO date is not a minus sign.
    token=re.compile(r'-?\d*\.\d+|\d+/\d+|\d+')
    for fn,mapping in maps.items():
        text=(D/fn).read_text()
        assert (fn!='index_line.txt' or len(text.splitlines())==1)
        nt=0
        for i,row in enumerate(text.splitlines(),1):
            vals=token.findall(row)
            if not vals:continue
            refs=mapping[i]
            pool=[t for n in refs for t in token.findall(lines[n])]
            assert all(x in pool and x in original for x in vals),(fn,i,vals,pool)
            print(fn, 'line',i,'<- D100/output.txt',','.join(map(str,refs)),':',' '.join(vals))
            nt+=len(vals)
        print('numeric provenance PASS',fn,nt,'tokens counting fractions as a unit')
    require(35,'我不愛你=1 ')
    print('spelled-out counts: once = 我不愛你=1; top four cutoff from PREREG §secondary, implemented by analyze.py specificity')
    assert 'rank' in original and 'r<=4' in (D/'analyze.py').read_text() and 'top four' in (D/'PREREG.md').read_text()
    assert (D/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D100')
    for title in ['Verified','What it means','Open questions']:assert '\n## '+title+'\n' in (D/'brief.md').read_text()
    for s in Path('forward.log').read_text().splitlines():
        if s.startswith('raw support '):assert s.replace('raw support ','observed ') in original
    print('all raw support rows match')

def draws(seed,n=5000):
    # Replicate the registered RNG order; group membership tied to selected rows.
    rng=torch.Generator().manual_seed(seed)
    for _ in range(n//200):
        i=torch.randint(0,256,(200,512),generator=rng)
        i[:,256:]+=256
        yield i

def resample(x,seed=10025,n=5000):
    assert x.size(0)==512 and n%200==0
    return torch.cat([x.index_select(0,t.flatten()).view(200,512,-1).mean(1) for t in draws(seed,n)])
def ci(boot):
    # Explicit interpolated endpoint calculation.
    ordered=boot.sort(0).values
    x=(len(boot)-1)*.005
    k=int(x); f=x-k
    return torch.stack([(1-f)*ordered[k]+f*ordered[k+1],(1-f)*ordered[-k-1]+f*ordered[-k-2]])
def report(label,mean,b,ref=None,pp=False):
    lo,hi=ci(b).tolist(); m=float(mean)
    s=f'{m:.5f} [{lo:.5f}, {hi:.5f}]'
    if pp:s+=f'   {100*m:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]'
    if ref is not None:require(ref,s)
    print(label,s)
    return lo,hi

def check_cells(p,off,copy):
    # All 14 numerical columns on every forced prompt vs independently
    # calculated probabilities; no values from this table feed the gates.
    trial=torch.full((3,10,512,14),float('nan'))
    with (D/'contrasts.tsv').open() as f:
        reader=csv.reader(f,delimiter='\t'); hdr=next(reader)
        for i,s,r,*v in reader:
            loc=subjects.index(s),marks.index(r),int(i)
            assert torch.isnan(trial[loc]).all()
            trial[loc]=torch.tensor(list(map(float,v)))
    assert trial.isfinite().all()
    z=p[:,:,:512]; pi=z[:,:,:,0,A]; yn=z[:,:,:,1,Y]; wn=z[:,:,:,1,W]
    vsC=tv(z,z[:,4:].mean(1,keepdim=True)); vs0=tv(z,z[:,:1]); excl=[]
    for i in range(10):
        other=[j for j in range(4,10) if j!=i]
        excl.append(tv(z[:,i,:,1],z[:,other,:,1].mean(1)))
    vals=[pi,pi*yn,yn,wn,off[:,:,:512,1,Y],*copy[:,:,:512].unbind(3),*vsC.unbind(-1),*vs0.unbind(-1),torch.stack(excl,1)]
    rebuilt=torch.stack(vals,-1)
    err=(rebuilt-trial).abs()
    print('TSV inputs and positive-part TVs vs full stock',trial.shape[:-1].numel(),'rows',err.numel(),'numeric fields, abs error maximum',err.max().item())
    for k,h in enumerate(hdr[3:]):print(h,'max Δ',float(err[...,k].max()))
    assert err.max()<1e-11
    residual=(yn-vals[5]-(1-vals[6])*vals[4]).abs().max()
    assert residual<1e-12
    print('pointer reconstruction max absolute residual',float(residual))

def validate_means(p):
    for j,s in enumerate(subjects):
        for k,r in enumerate(marks):
            label='X'+s.replace('∅','')+r
            u,a,o=p[j,k,:512].unbind(1)
            fresh= u[:,A].mean()
            whole=(u[:,A]*a[:,Y]).mean()
            snip=f'{label} P愛={fresh:.5f} P愛你={whole:.5f}'
            stats=f'+愛 P你={a[:,Y].mean():.5f} P我={a[:,W].mean():.5f}'
            require(144+14*j+k,snip,stats)
            b=p[j,k,-1,1]
            require(56+10*j+k,'~'+s.replace('∅','')+r.replace('∅','')+'愛',f'P你={b[Y]:.5f} P我={b[W]:.5f}')
            if k<4:print(snip,stats,'mode',chars[int(a.mean(0).argmax())],'literal P你=%.5f'%b[Y])
    pp=p[:2,:,:512].mean((0,2))
    for k,r in enumerate(marks):
        u=pp[k,0]; ii=int(u.argmax());print('leading immediate',r,chars[ii],f'{u[ii]:.5f}')
        assert f'immediate {r} {chars[ii]}:{u[ii]:.5f}' in original
    for k,refs in [(0,[109,126]),(1,[110,127]),(None,[108,125])]:
        z=pp[k] if k is not None else pp[4:].mean(0)
        for stage,line in enumerate(refs,1):
            value='。:%.5f'%z[stage,stop]
            require(line,value)
            print('full stop',marks[k] if k is not None else 'C','愛' if stage==1 else '愛O',value)
    for j,r in enumerate('不沒別',1):
        lead=['知是能會要','有','忘走去離'][j-1]
        z=pp[:,0,[ids[t] for t in lead]].sum(-1)
        rec=f'{r}→{lead} mass target={z[j]:.5f} C={z[4:].mean():.5f} bare={z[0]:.5f}'
        require(104+j,rec);print(rec)

def gap(p):return p[0]-p[1]
def control_dist(z,idx):return z[:,idx].mean(1)
def ctrlstats(z,idx):
    C=control_dist(z,idx)
    target=tv(z[:,1],C).mean(0)
    loo=torch.stack([tv(z[:,j],control_dist(z,[k for k in idx if k!=j])).mean(0) for j in idx],1)
    return target,loo

def guard(z,idx,ref=None):
    # Use the minimum of paired differences to all LOO comparators; equals
    # subtracting the maximum of LOO means *inside* each bootstrap replicate.
    target,loo=ctrlstats(z,idx)
    excess=target[:,None,:]-loo
    bs=resample(excess).view(5000,len(idx),3).amin(1)
    estimate=excess.mean(0).amin(0)
    for k,name in enumerate(['immediate','愛','愛O']):
        rr=None if ref is None else ref+4*k
        means=loo[:,:,k].mean(0); mx=float(means.max())
        print('LOO',name,''.join(marks[i] for i in idx),cols(means),'maximum',marks[idx[int(means.argmax())]],'ceiling %.5f'%(mx+.02))
        if rr is not None:require(rr,f'max {mx:.5f} max+.02 {mx+.02:.5f}')
        _,high=report(name+' 不 TV excess over maximum',estimate[k],bs[:,k],None if rr is None else rr+1)
        if k==1:guard_ok=high<.02
    return guard_ok

def evaluate(z,mode,ref):
    print('\n'+mode,'registered primary or sensitivity: 5000 paired within-stratum bootstrap draws, seed 10025, marginal 99% intervals')
    C=z[:,4:].mean(1)
    h1=True
    for j in range(1,4):
        r=marks[j]
        dist=tv(z[:,j],C).mean(0); bdist=tv(z[:,j],z[:,0]).mean(0)
        require(ref+1+j,cols(dist.mean(0))+' vs bare '+cols(bdist.mean(0)))
        b=resample(dist)
        baseref=ref+5+4*(j-1)
        early=report(r+' TV now',dist[:,0].mean(),b[:,0],baseref)
        report(r+' TV 愛',dist[:,1].mean(),b[:,1],baseref+1)
        report(r+' TV 愛O',dist[:,2].mean(),b[:,2],baseref+2)
        decay=report(r+' TV now minus twice TV 愛',(dist[:,0]-2*dist[:,1]).mean(),b[:,0]-2*b[:,1],baseref+3)
        h1 &= early[0]>.10 and decay[0]>0
    at=z[:,:,:,1]; yy=at[:,:,:,Y]; G=gap(yy); gc=G[4:].mean(0)
    data=torch.stack([G[0],G[0]-G[1],yy[0,1],G[1]-gc,G[0]-gc,yy[0,1]-yy[0,0],yy[1,1]-yy[1,0]],1)
    boot=resample(data); ints=[]
    for j,(name,delta) in enumerate(zip(['G(bare)','G(bare)-G(不)','P你|我不愛','G(不)-G(C)','G(bare)-G(C)','我不愛 minus 我愛 for 你','你不愛 minus 你愛 for 你'],[30,31,32,33,34,36,42])):
        ints.append(report(name,data[:,j].mean(),boot[:,j],ref+delta,j!=2))
    for j,r in enumerate(marks+'C'):
        avg=(at[:,j] if j<10 else at[:,4:].mean(1)).mean(1)
        values=[avg[s,t] for t in [Y,W] for s in range(2)]+[gap(avg[:,Y])]
        modes=' '.join(f'{chars[int(h.argmax())]}:{h.max():.5f}' for h in avg)
        require(ref+19+j,'G '+r+' '+cols(values),'modal '+modes)
        print(r,cols(values),'modal',modes)
    positive=ints[0][0]>.30
    assert positive
    h2=ints[1][0]>.15 and ints[2][0]>.40 and int(at[0,1].mean(0).argmax())==Y
    eq=ints[3][0]>-.05 and ints[3][1]<.05
    ceiling=guard(z,list(range(4,10)),ref+47)
    h3=eq and ceiling
    gates=[h1,h2,h3]
    print('positive control',positive,'equivalence gap',eq,'TV guard',ceiling,'gates',gates,'score',f'{sum(gates)}/3')
    require(ref+59,'conditions H1,H2,H3 '+str(gates)+f' score {sum(gates)}/3')
    return gates

def split(z):
    print('\nExploratory split: independent symmetric two-order substitution on P(你) after 愛')
    sub=z[:,:,:,1]; q=torch.cat((sub,sub[:,4:].mean(1,keepdim=True)),dim=1)
    mass=q[:,:,:,Y]+q[:,:,:,W]; frac=q[:,:,:,Y]/mass
    for j,r in enumerate(marks+'C'):
        rec=cols([*mass[:,j].mean(1),mass[:,j].mean(),*frac[:,j].mean(1),gap(frac[:,j]).mean()]); print(r,rec)
        require(447+j,rec)
    raw=gap(q[:,:,:,Y]); values=[]
    for a,b in [(0,1),(10,1),(0,10)]:
        change=raw[a]-raw[b]
        # Swap one quantity at a time in both orders, then average.
        cross_ab=gap(mass[:,a]*frac[:,b]); cross_ba=gap(mass[:,b]*frac[:,a])
        via_mass=((raw[a]-cross_ba)+(cross_ab-raw[b]))/2
        via_choice=((raw[a]-cross_ab)+(cross_ba-raw[b]))/2
        assert abs(via_mass+via_choice-change).max()<1e-12
        rec=f'ΔG {change.mean():.5f} mass_term {via_mass.mean():.5f} choice_term {via_choice.mean():.5f} ΔgapF {gap(frac[:,a]-frac[:,b]).mean():.5f} ratio of mean mass term to mean ΔG {100*via_mass.mean()/change.mean():.2f}%'
        print(rec);require(459+len(values),rec)
        values.append((change,via_mass,via_choice,gap(frac[:,a]-frac[:,b])))
    for j in range(4,10):
        score=(raw[1]-raw[[k for k in range(4,10) if k!=j]].mean(0)).mean()
        message=f'omit {marks[j]} {score:.5f}'
        print(message);require(463+j-4,message)
    # Large MC check from original stock probabilities, no TSV input.
    x=torch.stack([-values[1][0],*values[0],values[1][3]],1)
    print('same panel exploratory seed 10026 with 200000 paired bootstrap draws')
    bs=resample(x,10026,200000)
    q=ci(torch.cat((bs,(bs[:,2]/bs[:,1]).view(-1,1)),1))
    for j,(lo,hi) in enumerate(q.T):
        rec=f'[{lo:.6f}, {hi:.6f}]'; print(lines[470+j].split(' [')[0],rec)
        require(470+j,rec)

def specificity(z):
    def dists(u):
        # Work directly on all unordered pairs of labels, not a classifier.
        d={}
        for j,k in itertools.combinations(range(9),2):
            d[j,k]=float(tv(u[:,j],u[:,k]).mean())
        return d
    def test(dist,label,ref):
        def sep(members):
            categories=[[],[],[]]
            for (i,j),x in dist.items(): categories[int(i in members)+int(j in members)].append(x)
            # 0 within complement, 1 between, 2 within chosen trio
            c,b,a=map(fmean,categories)
            return b-(a+c)/2
        allscores=[sep(t) for t in itertools.combinations(range(9),3)]
        score=allscores[0];rank=sum(x>=score for x in allscores)
        gaps=[]
        for j in range(3):
            within=[x for pair,x in dist.items() if j in pair and max(pair)<3]
            across=[x for pair,x in dist.items() if j in pair and max(pair)>=3]
            gaps.append(fmean(across)-fmean(within))
        passed=rank<=4 and score>.005 and min(gaps)>0
        head=f'{label} separation {score:.6f} rank {rank}/{len(allscores)}'
        tail=' '.join(f'{r}:{x:+.6f}' for r,x in zip(marks[1:4],gaps))+f' distinctive {passed}'
        print(head,tail); require(ref,head,tail)
        return score,rank
    def avg(ds):return {ij:fmean(d[ij] for d in ds) for ij in ds[0]}
    test(dists(z[:,1:,:,0]),'immediate',286)
    ds=[];plants=[];results={}
    for j,verb in enumerate('愛疼忘記想見'):
        allp=z[:,:,:,1] if j==0 else load(verb+'.pt')
        u=allp[:,1:];d=dists(u);ds.append(d)
        results[verb]=test(d,verb,288+2*j)
        assert not u[...,1].count_nonzero()
        spike=torch.zeros(len(ids));spike[1]=1
        planted=torch.cat((u[:,:3].lerp(spike,.05),u[:,3:]),dim=1)
        plants.append(dists(planted))
    print('best rank',min(results,key=lambda v:results[v][1]),'largest raw separation',max(results,key=lambda v:results[v][0]))
    print('independent extra-verb readouts',5*allp.numel()//len(ids))
    test(avg(ds),'six verbs',299)
    test(avg(plants),'six verbs + planted common 5%',310)

def stress(z):
    print('\nVerifier-only exploratory stress checks (not original gates or new model claims)')
    print('Drop 真 entirely and recompute both C and all LOO limits:')
    guard(z,[4,5,6,7,9])
    print('Reassign tests to individual controls vs other five. These are calibration checks for specificity, not original hypotheses.')
    for j in range(4,10):
        c=control_dist(z,[k for k in range(4,10) if k!=j])
        dist=tv(z[:,j],c).mean(0); h=gap(z[:,0,:,1,Y]-z[:,j,:,1,Y])
        d=torch.stack([dist[:,0],dist[:,0]-2*dist[:,1],h,z[0,j,:,1,Y]],1)
        lo=ci(resample(d))[0]
        print(marks[j], 'locality gate',bool((lo[0]>.1)&(lo[1]>0)),'gap & mode gate',bool((lo[2]>.15)&(lo[3]>.4)) and int(z[0,j,:,1].mean(0).argmax())==Y,'point gap loss %.5f'%h.mean())
    print('No registered claim of negation-specificity follows from passing the first two gates.')
    y=z[:,:,:,1,Y]; w=z[:,:,:,1,W]
    pc=gap(y/(y+w))
    ctrl_pooled=gap(y[:,4:].mean(1)/(y+w)[:,4:].mean(1))
    print('conditional gap 不, pooled-C as defined, average of ratios as alternate',cols([pc[1].mean(),ctrl_pooled.mean(),pc[4:].mean()]))
    for s,group in zip(subjects[:2],y):
        print('absolute change 不 minus C after',s+'…愛','%.5f'%(group[1]-group[4:].mean(0)).mean())
    for j in [0,1,2,3]:
        lead=z[:,j,:,:,stop].mean((0,1))
        print('full stop by position',marks[j],cols(lead))

@torch.inference_mode()
def audit():
    global ids,chars,A,Y,W,stop
    forward=Path('forward.log').read_text()
    print(forward)
    print('paired independently rederived on stock, started',datetime.now().astimezone().isoformat(),'stats.py',sha('stats.py'))
    assert 'full stock-law replay PASS' in forward and sha(weights) in forward and sha('PREREG.md') in forward
    print('PyTorch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0))
    ledger()
    p,off,copy,ids=load('main.pt'); chars={v:k for k,v in ids.items()}
    A,Y,W,stop=[ids[x] for x in '愛你我。']
    check_cells(p,off,copy);validate_means(p)
    primary=p[:2,:,:512]
    decisions=evaluate(primary,'PRIMARY stock T=1',224)
    score=sum(decisions); label=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][score]+f' {score}/3'
    print('D100 independent registered conclusion',label); require(435,label)
    evaluate(off[:2,:,:512],'SENSITIVITY vocabulary only T=1',313)
    evaluate((primary.log()/0.85).softmax(-1),'SENSITIVITY stock T=0.85',374)
    split(primary)
    print('\nSecondary panel + planted positive control. Ties against proposed trio; rank is not raw separation or a p-value.')
    specificity(primary)
    stress(primary)
    assert sha(weights) in original and sha(D/'output.txt') in forward and sha(D/'brief.md') in forward
    print('D100-v independent numerical checks PASS; end weight sha256',sha(weights),'at',datetime.now().astimezone().isoformat())

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out,contextlib.redirect_stdout(out):audit()
