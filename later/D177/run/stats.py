"""D177 stage 3. Refit, predict and attribute. Run via 20261227/dpy stats.py.
This stage reads the two previous logs, verifies the measured tables and writes output.txt.
No sampling of new poems, no model calls, no external writes.
"""
import sys
sys.dont_write_bytecode=True
from sample import t,check,sha,stamp,D107,texts
import contextlib,traceback,gzip,math
from pathlib import Path
B=2000
rng=t.Generator().manual_seed(17705)
def resample(n,b):
    a=t.randint(n,(b,n),generator=rng)
    return t.zeros(b,n).scatter_add_(1,a,t.ones(b,n))
def report(name,x,digits=7):
    assert x.shape==(B+1,) and t.isfinite(x).all(),name
    v=float(x[0]); lo,hi=t.quantile(x[1:],t.tensor([.025,.975])).tolist()
    print(f'{name}: {v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]')
    return v,lo,hi

def load_table(path):
    with gzip.open(path,'rt') as f:
        h=next(f).strip().split('\t'); data=t.tensor([[float(z) for z in line.strip().split('\t')] for line in f])
    assert data.shape[1]==len(h) and t.isfinite(data).all(); return h,data

def fresh():
    _,f=load_table('fit.tsv.gz'); _,s=load_table('test.tsv.gz')
    assert (f[:,4]==f[:,3]-f[:,2]).all() and (s[:,4]==s[:,3]-s[:,2]).all()
    u=s.reshape(-1,2,s.size(1)); assert (u[:,0,0]==t.arange(len(u))).all()
    assert (u[:,0,[0,1,2,6,7,8]]==u[:,1,[0,1,2,6,7,8]]).all() and (u[:,0,3]>u[:,1,3]).all()
    assert (u[:,0,13:]==u[:,1,13:]).all()
    cols=[0,4,5,6,9,10,11]; return f[:,cols],u[:,:,cols],u[:,0,13:].bool(),u[:,0,1].long()

def anchor_data():
    seq=texts(D107/'prefixes.txt.gz'); codes={ch:i for i,ch in enumerate(sorted(set(''.join(seq))))}
    def load(part):
        vals=[]
        with gzip.open(D107/(part+'.tsv.gz'),'rt') as f:
            next(f)
            for z in f:
                a=z.split('\t'); page,seed,cue,target,lag=map(int,a[:5]); pg=seq[seed-1071227001]
                assert target-cue==lag
                vals.append((page,lag,codes[pg[target-1]],codes[pg[cue]],float(a[9]),float(a[10])))
        return t.tensor(vals)
    return load('fit'),load('test').view(-1,2,6).flip(1)

def prediction(f,e,masks,draws):
    # Column order: page, lag, previous token, cue, M, X, [native max].
    nf=int(f[:,0].max())+1; ne=len(e); fp=f[:,0].long()
    assert fp.unique().numel()==nf and (e[:,:,0]==t.arange(ne)[:,None]).all()
    fl=f[:,1].long().clamp(max=10)-2; el=e[:,:,1].long().clamp(max=10)-2
    ft=t.cat((f[:,4:6],t.ones(len(f),1)),1); raw=e[:,:,4:6].reshape(ne,4)
    assert fl.min()>=0 and el.min()>=0
    order=[('prev',f[:,2].long(),e[:,:,2].long(),384),('cue',f[:,3].long(),e[:,:,3].long(),384)]
    if draws: order.append(('topbin',(f[:,6]*10).long(),(e[:,:,6]*10).long(),10))
    feats=[]
    for name,x,y,w in order:
        assert int(x.min())>=0 and int(y.min())>=0 and int(x.max())<w and int(y.max())<w
        fi=fl*w+x; ei=el*w+y; feats.append((fi,ei,w))
        if draws:
            counts=t.bincount(fi,minlength=9*w); print('fit',name,'nonempty',int((counts>0).sum()),'of',9*w)
            for tag,mask in masks.items():
                missing=(counts[ei[mask]]==0)
                print(tag,name,'unseen final/pen',*missing.sum(0).tolist(),'of',int(mask.sum()),'each; fraction',f'{float(missing.double().mean()):.6f}')
    if draws: print('fit interior lag slot counts 2..9 10+',t.bincount(fl).tolist())
    subsets=[t.where(mask)[0] for mask in masks.values()]; estimates=[]
    for b in range(-20,draws,20):
        if b<0: a=t.ones(1,nf); z=t.ones(1,ne)
        else: a=resample(nf,20); z=resample(ne,20)
        m=len(a); vals=a[:,fp,None]*ft[None,:,:]
        curve=t.zeros(m,9,3).index_add_(1,fl,vals); assert (curve[:,:,2]>0).all()
        mean=curve[:,:,:2]/curve[:,:,2:3]
        models=[(mean,el)]
        for fi,ei,w in feats:
            sums=t.zeros(m,9*w,3).index_add_(1,fi,vals).view(m,9,w,3)
            smoothed=(sums[:,:,:,:2]+20*mean[:,:,None,:])/(sums[:,:,:,2:]+20)
            models.append((smoothed.view(m,9*w,2),ei))
        block=[]
        for idx in subsets:
            wt=z.index_select(1,idx)
            out=[(wt @ raw[idx]).view(m,2,2)]
            for fit,keys in models:
                cells=t.zeros(m,2,fit.size(1)).scatter_add_(2,keys[idx].T[None].expand(m,-1,-1),wt[:,None,:].expand(-1,2,-1))
                out.append(cells @ fit)
            block.append(t.stack(out,1))
        estimates.append(t.stack(block,1))
    y=t.cat(estimates); assert (y>0).all() and t.isfinite(y).all()
    lifts=y[...,0]/y[...,1]; loggap=(lifts[...,0]/lifts[...,1]).log()
    return lifts,loggap

def anchor():
    f,e=anchor_data(); _,z=prediction(f,e,{'all':t.ones(len(e),dtype=t.bool)},0)
    d,lag,p,c=z[0,0]; got=[f'{x:.7f}' for x in (d.exp(),lag.exp(),p/d,c/d)]
    print('GATE old D107 rows only: actual ratio, lag-only, Pprev/D, Pcue/D',*got)
    assert got==['0.9966416','1.0000312','0.5531720','0.0241141']

def forecasts(f,e,flags):
    role,matched,lack,strict=flags.T
    masks={'all':t.ones(len(e),dtype=t.bool),'unmatched-E':role&~matched,'matched-E':matched,'no-P-support':lack,'no-strict-interior':strict}
    assert not (lack & matched).any() and (flags[:,1:]<=role[:,None]).all()
    masks={k:v for k,v in masks.items() if int(v.sum())>=500}
    stamp('FRESH composition prediction. Interior fit only; additive weight 20 lag-mean slots; topbin width 0.10. No test sound outcomes in predictors.')
    lifts,gap=prediction(f,e,masks,B); gate={}
    for j,(name,idx) in enumerate(masks.items()):
        print('\nFORECAST',name,'n',int(idx.sum()),'within-poem end/penultimate, original donors')
        native=e[idx,:,6].mean(0); print(name,'mean peak E P',*[f'{u:.7f}' for u in native])
        d,lag,p,c,top=gap[:,j].T
        report(name+' actual final lift',lifts[:,j,0,0]); report(name+' actual penultimate lift',lifts[:,j,0,1])
        report(name+' actual ratio',d.exp()); obs=report(name+' D observed log gap',d)
        resolved=obs[2]<0 or obs[1]>0
        for w,q in [('lag',lag),('prev',p),('cue',c),('topbin',top)]:
            tag=name+' '+w
            report(tag+' predicted ratio',q.exp()); val=report(tag+' P log gap',q)
            report(tag+' residual log D-P',d-q); report(tag+' residual ratio',(d-q).exp())
            if resolved: report(tag+' share P/D',q/d)
            else: print(tag,'share unstable; no claim')
            if w=='prev': neg=val[2]<0
        diff=report(name+' prev minus cue log forecast',p-c)
        if resolved: report(name+' prev minus cue share',(p-c)/d)
        gate[name]=obs[2]<0 and neg and diff[2]<0 and float(p[0]/d[0])>=.30 and float((p[0]-c[0])/d[0])>=.20
        print('forecast gate',name,gate[name],'cutoffs 0.30 and 0.20')
    print('D177 composition verdict all',gate['all'],'unmatched-E',gate['unmatched-E'])

def boot(arr):
    n=len(arr); v=arr.reshape(n,-1); avg=[v.mean(0,keepdim=True)]
    for i in range(0,B,50): avg.append((resample(n,50) @ v)/n)
    return t.cat(avg).view(B+1,*arr.shape[1:])

def check_sensitivity(name,diff):
    centered=diff[1:]-diff[0]; lo,hi=t.quantile(centered,t.tensor([.025,.975])).tolist(); ps=[]
    for shift in (-.002,.002):
        z=centered+shift; pr=float(((z<lo)|(z>hi)).double().mean()); ps.append(pr)
        print(name,'B-S location shift',f'{shift:+.3f}','sensitivity',f'{pr:.2%}')
    print(name,'sensitivity >=80% both ways',min(ps)>=.8,'centered 95%',f'[{lo:.7f}, {hi:.7f}]')

def attribute(tag,cube,meta,primary=False):
    print('\nCROSS',tag,'pairs',len(cube),'orientation 0 vs 1. L_ij = baseline i, score change j. Log units unless lift or ratio.')
    n=len(cube); vals=boot(t.cat((cube.reshape(n,16),meta[:,:2],meta[:,4:]),1)); mass=vals[:,:16].reshape(-1,2,2,2,2)
    assert (mass>0).all(); x=(mass[...,0]/mass[...,1]).log()
    peak=report(tag+' peak0-peak1',vals[:,16]-vals[:,17]); print(tag,'mean peaks 0 1 and TV 0 1',*[f'{v:.7f}' for v in vals[0,16:]])
    l00,l01,l10,l11=x[:,0,0,0],x[:,0,0,1],x[:,1,1,0],x[:,1,1,1]
    for key,u in [('00',l00),('01',l01),('10',l10),('11',l11)]: report(tag+' lift '+key,u.exp())
    g=l00-l11; b0,b1=l00-l10,l01-l11; s0,s1=l00-l01,l10-l11
    b=(b0+b1)*.5; s=(s0+s1)*.5
    shape=(x[:,0,:,:]-x[:,1,:,:]).mean((1,2)); label=(x[:,:,0,:]-x[:,:,1,:]).mean((1,2))
    err=max(float((shape+label-b).abs().max()),float((b+s-g).abs().max()),float((l01-l10-b+s).abs().max()))
    assert err<1e-12; print(tag,'max additive error',err)
    report(tag+' observed ratio',g.exp()); G=report(tag+' G',g)
    report(tag+' simple baseline changes0',b0); report(tag+' simple baseline changes1',b1)
    report(tag+' simple score base0',s0); report(tag+' simple score base1',s1)
    report(tag+' interaction',b0-b1)
    report(tag+' B baseline',b); report(tag+' S score change',s); dom=report(tag+' B-S = exchanged log gap',b-s)
    report(tag+' exchanged ratio',(l01-l10).exp()); sh=report(tag+' shape',shape); report(tag+' labels',label); sl=report(tag+' shape-labels',shape-label)
    if G[2]<0 or G[1]>0:
        for name,v in [('B',b),('S',s),('shape',shape),('labels',label)]: report(tag+' '+name+'/G',v/g)
    else: print(tag,'G unresolved; no shares')
    if primary:
        check_sensitivity(tag,b-s)
        if len(cube)<3000: result='underpowered'
        elif G[2]>=0: result='no resolved deficit'
        elif dom[2]<0 and b0[0]<0 and b1[0]<0:
            result='baseline, specifically shape' if sh[2]<0 and sl[2]<0 else 'baseline, not specifically shape by rule'
        elif dom[1]>0 and s0[0]<0 and s1[0]<0: result='score change'
        else: result='mixed/unresolved'
        print(tag,'mechanism verdict:',result)
        return result,peak[1]>0

def edited(tag,cube,swap):
    # S computed on original readout scores and after preceding-token exchange;
    # both use the same two original baselines for both sources of the changes.
    original=t.stack([cube[:,0,0],cube[:,1,1]],1)
    mass=boot(t.stack([original,swap],1)); assert (mass>0).all()
    lens=(mass[...,0]/mass[...,1]).log()
    s,ss=(lens[:,:,:,0]-lens[:,:,:,1]).mean(2).T
    print('\nPREDECESSOR',tag,'pairs',len(cube),'different Han immediately preceding, native baselines held fixed')
    report(tag+' pre-edit S',s); report(tag+' swapped-prev S',ss)
    pre=report(tag+' previous contribution (S-Sswap)/2',(s-ss)*.5); report(tag+' remainder (S+Sswap)/2',(s+ss)*.5)
    print(tag,'negative predecessor contribution',pre[2]<0)

def matched(e,flags,seeds):
    header,ds=load_table('pairs.tsv.gz'); assert len(header)==50
    ij=ds[:,:2].long(); n=len(ij); assert ij.unique().numel()==2*n and (seeds[ij]==ds[:,2:4]).all()
    assert flags[ij[:,0],1].all() and not flags[ij[:,1],0].any() and int(flags[:,1].sum())==n
    meta=ds[:,8:14]; orig=e[ij,t.arange(2)[None,:]]
    assert (orig[:,:,1]==ds[:,6,None]).all() and (orig[:,:,3]==ds[:,7,None]).all()
    assert (orig[:,:,2]==meta[:,2:4]).all() and (orig[:,:,6]-meta[:,:2]).abs().max()<1e-10
    cube=ds[:,26:42].reshape(n,2,2,2,2).clone(); swap=ds[:,42:].reshape(n,2,2,2).clone()
    ok=swap.sum((1,2,3))>0; same=meta[:,2]==meta[:,3]; assert not (ok&same).any()
    diff=meta[:,0]-meta[:,1]; valid=diff.abs()>1e-12; rev=diff< -1e-12
    print('\nGATE panel links, native peaks, lags, cues and disjoint pairs PASS',n,'pairs; non-ties',int(valid.sum()),'E higher',int((diff>1e-12).sum()),'P higher',int(rev.sum()),'ties',int((~valid).sum()),'E higher among non-ties',f'{float((diff[valid]>0).double().mean()):.2%}')
    ep,peak=attribute('E/P',cube,meta,True)
    edited('E/P',cube[ok],swap[ok]); attribute('E/P-same-prev',cube[same],meta[same]); attribute('E/P-diff-prev',cube[~same],meta[~same])
    # Keep donor A and B and M,X in their original order. Reverse ONLY the two pages.
    cube[rev]=cube[rev].flip((1,2,3)); swap[rev]=swap[rev].flip((1,2)); meta[rev]=meta[rev][:,[1,0,3,2,5,4]]
    assert (meta[valid,0]>meta[valid,1]).all()
    hl,_=attribute('H/L',cube[valid],meta[valid],True)
    edited('H/L',cube[ok&valid],swap[ok&valid]); strong=diff.abs()>=.20
    attribute('H/L-topgap>=0.20',cube[strong],meta[strong])
    print('\nD177 matched mechanism: E/P',ep,'; H/L',hl,'; E-P peak positive',peak,'; general peaked-end account supported',ep==hl=='baseline, specifically shape' and peak)

def main():
    for log,success,paths in [('generate.log','GENERATION PASS',['sample.py','prefixes.txt.gz','poem.txt']),('measure.log','MEASURE PASS',['analyze.py','fit.tsv.gz','test.tsv.gz','pairs.tsv.gz'])]:
        s=Path(log).read_text(); assert success in s and all(sha(path) in s for path in paths)
        print(s,end=''); print(log,'sha256',sha(log))
    check('pre-statistics'); code=sha('stats.py'); print('stats.py sha256',code)
    stamp('D177 estimates with 95% percentile intervals; 2000 independent bootstrap refits by poem, crossovers by whole disjoint pair, RNG 17705')
    anchor(); f,e,flags,seeds=fresh(); forecasts(f,e,flags); matched(e,flags,seeds)
    check('post-statistics'); assert code==sha('stats.py'); print('stats.py sha256',code)
    stamp('D177 END PASS: integrity gates and calculations. See separate prediction and mechanism votes above.')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as log, contextlib.redirect_stdout(log):
        try: main()
        except BaseException: traceback.print_exc(file=log); raise
