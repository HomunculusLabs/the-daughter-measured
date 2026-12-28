"""Independent event resampling and exact conditional distance check. dpy statistics_check.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict
import hashlib,datetime,os
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64)
base=Path(__file__).resolve().parent
assert Path.cwd()==base and base.name=='20261227-burn-D127-v'
src=base.with_name('20261227-burn-D127')
ledger=(src/'output.txt').read_text()
runlog=Path('output.txt').read_text()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert 'FORWARD PASS' in runlog and sha('recomputed.pt') in runlog and sha(src/'output.txt') in runlog
report=open('stats.log','w',encoding='utf-8',buffering=1)
def log(*a):print(*a,file=report)
log('D127-v | resampling |',datetime.datetime.now().astimezone().isoformat(),'statistics_check.py',sha('statistics_check.py'))
d=t.load('recomputed.pt',map_location='cpu',weights_only=True)
pid=d['pid']; prev=d['previous_seen']; n=len(pid); N=20000; R=3000; eps=1e-10
isrepeat=prev>=0
modes=['full','held','locked','off']
allidx=t.ones(n,dtype=t.bool)
masks={'all':allidx,'first':~isrepeat,'repeat':isrepeat,'yes':prev==1,'other':prev==0}
changed=(d['C_n101']-d['D_n101']).abs()>eps
bins={k:(d['full_C']*k).floor().long()+k*isrepeat.long() for k in (20,100)}
assert bins[20].max()<40 and bins[100].max()<200
for k,grp in bins.items():
    counts=t.bincount(grp,minlength=2*k)
    log('shuffle width',f'{1/k:.2f}','nonempty',int((counts>0).sum()),'of',len(counts),'singletons',int((counts==1).sum()),'largest',int(counts.max()))

def vals(mode,direction):
    arr=t.stack([d[f'{mode}_{dev}{lab}'] for dev in 'RK' for lab in 'ABJ']).reshape(2,3,n)
    return (arr[0],arr[1],arr.mean(0))['RKH'.index(direction)]

def direct(a,b,c,pids=None):
    # O(sum n_cell^2) for empirical checks; also leave out own poem donors.
    distance=away=0.
    for cell in c.unique():
        ix=t.where(c==cell)[0]
        x=(a[ix,None]+b[ix][None]).abs()
        distance += x.sum().item()/len(ix)
        if pids is not None:
            allowed=pids[ix,None]!=pids[ix][None]
            assert allowed.any(1).all()
            away += ((x*allowed).sum(1)/allowed.sum(1)).sum().item()
    return distance,away

class ShuffleLoss:
    # |x|+|y|-|x+y| is twice the smaller magnitude if signs oppose, zero
    # otherwise. Split by which member has the smaller magnitude. On one
    # side count ties and on the other exclude ties. Use weights from the
    # poem draw to count these partners, separately for each sign and bin.
    def __init__(self,a,b,c,k):
        self.count=2*k; self.c=c
        gathered=[]; offsets=[]; end=[]; tails=[]; factors=[]; strat=[]; i=0
        for cell in c.unique():
            for sign in (-1,1):
                left=t.where((c==cell)&(sign*a>0))[0]
                right=t.where((c==cell)&(sign*b<0))[0]
                if min(len(left),len(right))==0:continue
                for x,y,L,Q,tie in [(a,b,left,right,True),(b,a,right,left,False)]:
                    order=Q[y[Q].abs().argsort(descending=True)]
                    finish=t.searchsorted(-y[order].abs(),-x[L].abs(),right=tie)
                    keep=finish>0
                    J=L[keep]
                    gathered.append(order); offsets.append(t.full_like(J,i)); end.append(i+finish[keep]); i+=len(order)
                    tails.append(J); factors.append(2*x[J].abs()); strat.append(c[J])
        self.take,self.before,self.after,self.ix,self.mult,self.cell=[t.cat(j) for j in [gathered,offsets,end,tails,factors,strat]]
    def __call__(self,e,ns):
        counts=t.nn.functional.pad(e.index_select(1,self.take).cumsum(1),(1,0))
        num=counts.index_select(1,self.after)-counts.index_select(1,self.before)
        loss=t.zeros((len(e),self.count)).index_add_(1,self.cell,num*e.index_select(1,self.ix)*self.mult)
        return (loss/ns.clamp_min(1)).sum(1)

xy={}
for m in modes:
    for direction in 'RKH':
        a,b,j=vals(m,direction)
        x=xy[m+direction]=dict(A=a,B=b,J=j,G=a.abs()+b.abs(),L=j.abs(),add=(a+b).abs(),inter=(j-a-b).abs(),absA=a.abs(),absB=b.abs())
        x['opp']=((a*b<0)&(a.abs()>eps)&(b.abs()>eps)).double()
        x['expected']=((a>eps)&(b< -eps)).double()
        x['pos']=(j>eps).double();x['neg']=(j< -eps).double()
        x['half']=((2*x['L']<=x['G'])&(x['G']>eps)).double()
        x['domA']=((a.abs()>2*b.abs())&(a.abs()>eps)).double()
        x['domB']=((b.abs()>2*a.abs())&(b.abs()>eps)).double()

plans={};empirical={}
for key in ('fullR','fullK','fullH','heldR','heldK','heldH','fine'):
    k=100 if key=='fine' else 20
    get=xy['fullH' if key=='fine' else key]
    a,b=get['A'],get['B']
    plans[key]=(ShuffleLoss(a,b,bins[k],k),k)
    directval,away=direct(a,b,bins[k],pid if k==20 else None)
    empirical[key]=directval/get['G'].sum().item()
    log('All-pairs',key,'u',f'{empirical[key]:.8f}','diagnostic excluding donors in same poem',f'{away/get["G"].sum():.8f}' if k==20 else 'not used')
# Recompute registered arithmetic challenges exactly, plus conditional random
# pairing as an audit-only check that this metric does not mechanically pass.
a,b,j=vals('full','H');rev=t.empty_like(a);perm=t.empty_like(a)
gtest=t.Generator().manual_seed(12779)
for c in bins[20].unique():
    ii=t.where(bins[20]==c)[0]; ii=ii[a[ii].abs().argsort()]
    rev[ii]=-a[ii.flip(0)].abs(); perm[ii]=b[ii[t.randperm(len(ii),generator=gtest)]]
for name,u,v in [('perfect',a,-a),('reversed',a.abs(),rev),('diagnostic-SHUFFLED seed 12779',a,perm)]:
    mag=(u.abs()+v.abs()).sum().item()
    r=(u+v).abs().sum().item()/mag
    null=direct(u,v,bins[20])[0]/mag
    result=f'{name}: a={r:.6f} shuffle={null:.6f} gain={null-r:+.6f}'
    log('Arithmetic only:',result)
    if not name.startswith('diagnostic'):assert result in ledger

# Whole poems, including absent poems; keep each resampled occurrence's
# weight. No event is ever resampled separately from its siblings.
# Use disjoint time-batched draws, a single RNG stream, histogram counts;
# derive standardized group means from opposite-group frequency per site.
gen=t.Generator().manual_seed(1272026)
mat={'one':t.ones(n),'C':d['full_C'],'D':d['full_D']}
for key,val in xy.items():
    for lab,q in val.items():
        if key.startswith('full') or lab in ('G','J','L','A','B','add','opp','absA','absB'):mat[key+lab]=q
    for group in ('yes','other','first','repeat'):
        if key[-1]!='H' and group not in ('yes','other'):continue
        for lab in ('G','J','L','A','B','add'):
            mat[group+key+lab]=val[lab]*masks[group]
for group,mask in masks.items():
    mat[group+'n']=mask.double();mat[group+'C']=mask*d['full_C']
    log('Plant',group,'sites',int(mask.sum()),'poems',len(pid[mask].unique()),'mean P(見)',f'{d["full_C"][mask].mean():.5f}')
for group,mask in [('changed',changed),('unchanged',~changed)]:
    mat[group+'n']=mask.double()
    mat[group+'oppFull']=xy['fullH']['opp']*mask
    for q in ('absA','absB','G','L','opp'):
        mat[group+q]=xy['heldH'][q]*mask
X=t.stack(list(mat.values()),1)
steps=defaultdict(list)
ix=t.where(isrepeat)[0]; channels=t.stack([xy[m+'H'][lab][ix] for m in modes for lab in ['G','J']],1)
which=prev[ix]; where=bins[20][ix]-20
bins_rep=where+which*20
logs=[]
for rep in range(0,R,24):
    sz=min(R-rep,24)
    indices=t.randint(N,(sz,N),generator=gen)
    mult=t.bincount((indices+t.arange(sz)[:,None]*N).flatten(),minlength=sz*N).reshape(sz,N)
    if rep==0: mult=t.cat([t.ones(1,N,dtype=t.long),mult])
    assert (mult.sum(1)==N).all()
    w=mult.index_select(1,pid).double()
    totals=w@X
    for key,val in zip(mat,totals.T):steps[key].append(val)
    counts={k:t.zeros((len(w),2*k)).index_add_(1,c,w) for k,c in bins.items()}
    for key,(plan,k) in plans.items():steps[key+'loss'].append(plan(w,counts[k]))
    wr=w.index_select(1,ix)
    # For a yes site the multiplier is no/(yes+no), and vice versa.
    freq=t.zeros((len(w),40)).index_add_(1,bins_rep,wr).view(len(w),2,20)
    frac=freq/freq.sum(1,keepdim=True).clamp_min(1)
    for h in (1,0):
        match=wr*(which==h)*frac[:,1-h].index_select(1,where)
        if rep==0:
            log('Overlap group',h,'total weight',f'{match[0].sum():.2f}','Kish sites',f'{match[0].sum()**2/match[0].square().sum():.1f}','counts by bin',freq[0,h].long().tolist())
        steps['w'+str(h)].append(match.sum(1))
        sums=match@channels
        for m,ratio in zip(modes,(sums[:,1::2]/sums[:,::2]).T):steps[m+'std'+str(h)].append(ratio)
    if (rep+sz)%600==0:print('bootstrap',rep+sz,flush=True)
v={key:t.cat(parts) for key,parts in steps.items()}
assert all(len(x)==R+1 and x.isfinite().all() for x in v.values())
assert t.allclose(v['w0'],v['w1'])
log('Whole-poem bootstrap 3000 draws at torch seed 1272026; 95% intervals. Observed counts followed by paired resamples. N=20000; minimum eligible sites',int(v['one'][1:].min()))
matched=[]
def bounds(x):return t.quantile(x[1:],t.tensor([.025,.975])).tolist()
def ci(x,f='.5f'):
    s=[format(float(q),f) for q in [x[0],*bounds(x)]]
    return s[0]+' ['+s[1]+', '+s[2]+']'
def require(token):
    if token not in ledger:raise AssertionError('not found in worker output: '+token)
    matched.append(token)
def emit(token):require(token);log(token)

total=v['one']; delta=(v['C']-v['D'])/total
emit('P(見) C '+ci(v['C']/total,'.6f')+' D '+ci(v['D']/total,'.6f')+' T pp '+ci(100*delta,'+.5f'))
assert min(bounds(delta))>0
for key,e in empirical.items():
    k='fullH' if key=='fine' else key
    G=v[k+'G']; J=v[k+'J']; L=v[k+'L']; U=G-v[key+'loss']
    r=L/G; s=v[k+'add']/G; u=U/G
    assert abs(u[0]-e)<1e-10
    if key=='fine':
        emit('H fine bins 0.01 | u '+ci(u)+' u-a '+ci(u-s,'+.5f')+' u-r '+ci(u-r,'+.5f'));continue
    direction=key[-1]
    if key.startswith('held'):
        emit('held '+direction+' r '+ci(r)+' a '+ci(s)+' u '+ci(u)+' u-a '+ci(u-s,'+.5f')+' u-r '+ci(u-r,'+.5f'));continue
    for lab in 'ABJ':
        x=v[key+lab]/total
        emit(f'{direction} {lab} signed pp '+ci(100*x,'+.5f')+'  share % of T '+ci(100*x/delta,'+.3f'))
    for lab,val in [('G',G),('L',L),('L0',U),('absA',v[key+'absA']),('absB',v[key+'absB'])]:
        emit(f'{direction} {lab} pp '+ci(100*val/total))
    emit(f'{direction} additive mean absolute pp '+ci(100*v[key+'add']/total)+' mean absolute interaction pp '+ci(100*v[key+'inter']/total))
    for lab,val in [('r',r),('a',s),('e',v[key+'inter']/G),('b',J/G),('u',u),('da',u-s),('dr',u-r)]:
        emit(f'{direction} {lab} '+ci(val,'+.5f' if lab in ['da','dr','b'] else '.5f'))
    emit(f'{direction} cancelled % '+ci((1-r)*100,'.2f')+' shuffled cancelled % '+ci(100*(1-u),'.2f'))
    for lab,out in [('expected','expected'),('opp','oppose'),('domA','domA'),('domB','domB'),('half','half'),('pos','Jpos'),('neg','Jneg')]:
        emit(f'{direction} {out} % '+ci(100*v[key+lab]/total,'.2f'))
    assert bounds(v[key+'A']/total)[0]>0 and bounds(v[key+'B']/total)[1]<0
    assert max(bounds(r)[1],bounds(s)[1])<.50
    assert min(bounds(u-r)[0],bounds(u-s)[0])>0
log('Both primary directions pass signs, r and a under 0.50, both shuffle gaps positive. SUPPORTED, excess same-prefix matching.')
# History panel
for group in ['yes','other']:
    nobs=int(v[group+'n'][0]); p=val=float((v[group+'C']/v[group+'n'])[0]);npoems=len(pid[masks[group]].unique())
    emit(f'{group} sites {nobs} poems {npoems} fullC={p:.5f}')
log('Overlap weight',ci(v['w0'],'.2f'))
results={};adjusted={}
for m in modes:
    for direction in 'RKH':
        key=m+direction
        if direction=='H':
            for group in ('all','first','repeat','yes','other'):
                prefix=('' if group=='all' else group)+key
                count=v[group+'n']; mag=v[prefix+'G']
                items=[f'{q}={float((v[prefix+q]*100/count)[0]):{fmt}}' for q,fmt in zip(('A','B','J','G','L'),('+.5f','+.5f','+.5f','.5f','.5f'))]
                line=' '.join(items)+' r='+ci(v[prefix+'L']/mag)+f' a={(v[prefix+"add"]/mag)[0]:.5f} b='+ci(v[prefix+'J']/mag,'+.5f')+f' addbal={((v[prefix+"A"]+v[prefix+"B"])/mag)[0]:+.5f}'
                emit(m+' H '+group+' '+line)
        def split(group):
            suf=group+key
            return t.stack([v[suf+'J']/v[suf+'G'],100*v[suf+'J']/v[group+'n'],(v[suf+'A']+v[suf+'B'])/v[suf+'G']])
        gap,jgap,agap=split('yes')-split('other')
        emit(m+' '+direction+' yes-other b '+ci(gap,'+.5f')+' delta J pp '+ci(jgap,'+.5f')+' delta additive balance '+ci(agap,'+.5f'))
        results[key]=gap
    yh,nh=v[m+'std1'],v[m+'std0']; adjusted[m]=yh-nh
    emit(m+' H overlap-standardized b yes '+ci(yh,'+.5f')+' other '+ci(nh,'+.5f')+' delta '+ci(yh-nh,'+.5f'))
    assert bounds(results[m+'H'])[0]*bounds(results[m+'H'])[1]>0
    assert (results[m+'H'][0]*results[m+'R'][0]>0) and (results[m+'H'][0]*results[m+'K'][0]>0)
for m in modes[1:]:
    gap=results['fullH']-results[m+'H']
    atten=abs(results[m+'H'][0])<results['fullH'][0] and bounds(gap)[0]>0
    emit('H full minus '+m+' change in delta b '+ci(gap,'+.6f')+' attenuation by rule '+str(atten)+' standardized change '+ci(adjusted['full']-adjusted[m],'+.6f'))
    assert atten
# Post hoc locality test. Check full percentages as well as actual current-only effects.
for group in ('all','changed','unchanged'):
    p=group if group!='all' else 'heldH'
    c=v[group+'n'];full=v['fullHopp' if group=='all' else group+'oppFull']
    emit(group+f' sites {int(c[0])}: full opposed % '+ci(100*full/c,'.2f')+' held opposed % '+ci(100*v[p+'opp']/c,'.2f'))
    valsout=[ci(100*v[p+q]/c) for q in ['absA','absB','G','L']]
    emit(group+' held mean absolute pp: n97 '+valsout[0]+' n101 '+valsout[1]+' G '+valsout[2]+' L '+valsout[3])
    emit(group+' held r '+ci(v[p+'L']/v[p+'G'])+' share of held (G-L) % '+ci(100*(v[p+'G']-v[p+'L'])/(v['heldHG']-v['heldHL']),'.2f'))
log('Independent statistical text checks matched',len(matched),'worker output segments; all bootstrap intervals in brief reproduced.')
log('D127-v STATISTICS PASS')
print('Statistical comparison PASS',len(matched),flush=True)
