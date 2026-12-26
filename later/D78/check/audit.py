"""Independent statistical recount. No import from any D78, D31 or D21 script."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re, csv, hashlib, math, time, statistics, os, collections, datetime
import torch as t
R=Path.cwd().resolve(); assert R==Path(__file__).resolve().parent and R.name=='20261225-burn-D78-v'
sys.path.insert(0,str(R.parents[1]))
from tools.common import load, WDIR
D=R.parent/'20261225-burn-D78'; L=D.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
wf=Path(WDIR)/'model.safetensors'; wh=sha(wf)
assert wh=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
now=time.monotonic()
def log(*s):print(*s,flush=True)
log('D78-v saved tensor audit',datetime.datetime.now().astimezone().isoformat(),'verification prereg',sha(R/'PREREG.md'),'weights before',wh)
model=load(threads=1); t.set_grad_enabled(False); F=t.float64
assert t.get_num_threads()==1 and model.W['bias'].device.type=='cpu'
log('CPU one thread, nice',os.nice(0))
text=lambda file:(D/file).read_text()
raw=text('output.txt'); out=raw.splitlines(); brief=text('brief.md'); index=text('index_line.txt')
def match(s):assert s in raw,s
for doc in ['brief.md','index_line.txt']:
    s=text(doc); tokens=sorted(set(re.findall(r'(?:[DLnSWKP]|[+-])?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?(?:/[0-9]+)?%?',s)))
    missing=[x for x in tokens if re.search('(?<![0-9])'+re.escape(x)+'(?![0-9])',raw) is None]
    log(doc,'literal unique numeric tokens',len(tokens),'missing',missing); assert not missing
    log(' '.join(tokens))
assert len(index.splitlines())==1 and brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D78') and all('\n## '+s+'\n' in brief for s in ('Verified','What it means','Open questions'))
for doc in [R/'brief.md',R/'corrected_index_line.txt']:
    tx=doc.read_text(); tokens=sorted(set(re.findall(r'(?:[DLnSWKP]|[+-])?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?(?:/[0-9]+)?%?',tx)))
    missing=[x for x in tokens if re.search('(?<![0-9])'+re.escape(x)+'(?![0-9])',raw) is None]
    log('CORRECTED',doc.name,'literal unique numeric tokens',len(tokens),'missing from original',missing); assert not missing
    log(' '.join(tokens))
    if doc.suffix=='.md':assert '## Verification' in tx
    else:assert len(tx.splitlines())==1
# Design chain and provenance checks
design=text('PREREG.md'); lock=hashlib.sha256(design.split('\n## Deviations')[0].encode()).hexdigest()
reg0=hashlib.sha256((design.split('\n2026-12-25 19:03 EST')[0].rstrip()+'\n').encode()).hexdigest()
log('Preregistration before append',reg0,'now',sha(D/'PREREG.md'),'locked design',lock)
assert reg0 in text('progress.log') and lock in text('progress.log') and lock in text('progress-short.log') and raw.count(lock)==2 and sha(D/'PREREG.md') in raw
assert raw.count(wh)==3 and wh in text('progress.log') and wh in text('progress-short.log')
assert text('progress.log').rstrip().endswith('16/128 swept, 69461 natural firings checked') and '433.2s' in text('progress.log')
for f in ['poems.tsv','scored.tsv','census.tsv','by_char.tsv','directions.tsv','read_controls.tsv']:
    digest=sha(D/f); match(digest); log(f,'sha256',digest)
for f in ['output.txt','analyze.py','report.py','measures.pt','brief.md','index_line.txt']:log('reviewed',f,'sha256',sha(D/f))
for f in ['20261224-wave4-D31/kernel.py','20261224-wave3-D21/sweep.pt','20261224-wave4-D31/own_census.tsv','20261224-wave4-D31/poems.tsv','20261224-wave1-D02/census.tsv']:
    assert sha(L/f) in text('analyze.py')
assert text('scored.tsv').splitlines()==text('poems.tsv').splitlines()[:120]+text('poems.tsv').splitlines()[240:360]
for i in [9,10,11,12,13,15,16,17,19,20,21,23,24,25,26,27,43,44,133,134]:log('D78 receipt',i,out[i-1])
d=t.load(D/'measures.pt',weights_only=True,map_location='cpu'); assert d['design']==lock and d['weights']==wh and d['poemhash']==sha(D/'scored.tsv')
assert all(s in raw for s in d['checks'])
G=lambda seed:t.Generator().manual_seed(seed)
H,V=128,384; names=['inert','single','few','broad']; vocab=d['vocab']; char=lambda i:vocab[int(i)]
struct=t.tensor([a in '。~，？！⏎␣' for a in vocab]); assert int(struct.sum())==7

def table(file):
    with file.open() as f:yield from csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)
census=list(table(D/'census.tsv')); assert len(census)==H and [int(r['neuron']) for r in census]==list(range(H))
old=[r for r in table(L/'20261224-wave1-D02/census.tsv') if r['corpus']=='replication' and r['layer']=='0']
assert [r['class'] for r in old]==d['labels']==[r['D02_read'] for r in census]
B=t.tensor([r['class']=='broad' for r in old]); assert int(B.sum())==114
alln=t.ones_like(B)
# Recompute read categories from between-character SS and integer coverage counts.
def read(a,x,cut=None):
    n=len(x); total=x.bincount(minlength=V); support=int((total!=0).sum()); mx=a.amax(0)
    k=t.zeros(H,V,dtype=t.long); k.scatter_add_(1,x.expand(H,n),(a>(.10*(mx if cut is None else cut))).long().T)
    sums=t.zeros(H,V,dtype=F); sums.scatter_add_(1,x.expand(H,n),a.T); mu=sums/total.clamp_min(1)
    within=a.square().sum(0)-(mu*sums).sum(1); eps=1-(within/(n-support))/a.var(0)
    mxn,top=k.max(1); pref=mu.masked_fill(total[None,:]<5,-1).argmax(1); nfire=k.sum(1)
    k90=((10*k.sort(1,descending=True).values.cumsum(1))<9*nfire[:,None]).sum(1)+(nfire>0)
    cat=[]
    for j in range(H):
        enough=total[top[j]]>=5; one=10*mxn[j]>=9*nfire[j]; hit=10*mxn[j]>=9*total[top[j]]
        if mx[j]==0:lab='silent'
        elif one and hit and enough and pref[j]==top[j]:lab='detector'
        elif one and hit and not enough:lab='undersampled'
        elif eps[j]<.5 or (one and not hit):lab='context'
        elif k90[j]<=10:lab='multi'
        else:lab='broad'
        cat.append(lab)
    return dict(cat=cat,k=k,k90=k90,eps=eps,n=nfire,top=top,pref=pref,mean=mu,total=total)
A=d['act'].reshape(-1,H); chars=d['ids'].reshape(-1); cut=d['maxima']; mid=len(chars)//2
r=read(A,chars); frozen=read(A,chars,cut); a=read(A[:mid],chars[:mid]); b=read(A[mid:],chars[mid:]); assert t.equal(frozen['k'],d['fire'].sum(1))
for label,y in [('read',r),('read_A',a),('read_B',b),('read_frozen',frozen)]:
    assert y['cat']==[row[label] for row in census]; log(label,collections.Counter(y['cat']),'lower median K90',statistics.median_low(y['k90'].tolist()),'eps2',f"{statistics.median_low(y['eps'].tolist()):.4f}")
for lab in ('k90','eps'):
    seq=r[lab].tolist(); log('Median conventions',lab,'lower (=D02 torch.median)',statistics.median_low(seq),'midpoint',statistics.median(seq))
ft=t.tensor([x=='broad' for x in r['cat']]); log('Fresh pooled broad',f'{int(ft.sum())}/{len(ft)} {float(ft.double().mean()):.1%}', 'changed from D02', ['n'+str(i) for i in (ft!=B).nonzero().flatten().tolist()],'multi', [f'n{j}' for j,l in enumerate(r['cat']) if l=='multi'])

def near(actual,expect):
    if expect is None:assert actual=='NA';return
    assert math.isclose(float(actual),float(expect),rel_tol=5.1e-9,abs_tol=2.e-12),(actual,expect)
for j,row in enumerate(census):
    assert row['layer']=='0' and row['top_read']==char(r['top'][j]) and row['max_mean_char']==char(r['pref'][j]); i=r['top'][j]
    for col,v in [('eps2',r['eps'][j]),('fresh_fires',r['n'][j]),('fresh_K90',r['k90'][j]),('own_K90',frozen['k90'][j]),('own_moments',frozen['n'][j]),('top_support',r['total'][i]),('recall',int(r['k'][j,i])/int(r['total'][i])),('top_share',int(r['k'][j,i])/int(r['n'][j])),('act_mean',A[:,j].mean()),('act_max',A[:,j].max()),('D21_max',cut[j])]:near(row[col],v)
g=G(78011); shuffled=read(A,chars[t.randperm(len(chars),generator=g)]); pre=d['pre'].reshape(-1,H); w=model.W['layers.0.first']; u=t.nn.functional.normalize(pre.mean(0),dim=0); comp=(w@u).reshape(-1,1)*u; residual=(w-comp).norm(dim=1,keepdim=True)
readrows=list(table(D/'read_controls.tsv')); assert len(readrows)==9*H; counts=collections.Counter()
for rep in range(9):
    if rep==8:cc=shuffled
    else:
        v=t.randn((H,H),dtype=F,generator=g); v-=t.outer(v@u,u); jitter=comp+t.nn.functional.normalize(v,dim=1)*residual
        assert t.allclose(jitter.norm(dim=1),w.norm(dim=1),atol=1e-12,rtol=0.) and ((jitter-w)@u).abs().max()<1.e-12
        cc=read(t.relu(pre@jitter.T),chars); counts.update(cc['cat'])
    for j,row in enumerate(readrows[rep*H:(rep+1)*H]):
        assert row['draw']==('shuffle' if rep==8 else str(rep)) and row['read']==cc['cat'][j] and int(row['K90'])==cc['k90'][j]
        near(row['eps2'],cc['eps'][j]); near(row['fire_rate'],int(cc['n'][j])/len(A))
log('Random read directions 8 x 128',counts,'broad',f"{counts['broad']/(8*H):.1%}",'shuffle eps2', f"{statistics.median_low(shuffled['eps'].tolist()):.4f}",'midpoint',statistics.median(shuffled['eps'].tolist()))
# Compute W90 by searching for the first 90% crossing, without a tie fudge.
def writes(x):
    p=x.clamp_min(0); M=p.sum(-1); top=p.argmax(-1); share=p.amax(-1)/M.clamp_min(1.e-50)
    sorted_p=p.sort(dim=-1,descending=True).values
    W=t.searchsorted(sorted_p.cumsum(-1),(.90*M).unsqueeze(-1)).squeeze(-1)+1
    C=t.where(M<.001,0,t.where(share>=.5,1,t.where(W<=10,2,3)))
    return dict(m=M,y=top,s=share,w=W,c=C,n=(C==1)|(C==2))
N=d['n']; totals=d['tot']; assert N.min()>0 and t.equal(N,d['fire'].sum(-1))
M=totals.sum(1)/N.sum(1).view(H,1,1); assert M.sum(-1).abs().max()<1.e-12
s= [writes(totals[:,i]/N[:,i,None,None]) for i in (0,1)]; p=writes(M); q=writes(d['qtot']/d['nq'][:,None,None]); minus=writes(-M[:,0]);
# Rebuild exact null by integer polynomial, simulate the exact random assignments and bootstrap indices.
g=G(78051)
def pct(n):return f'{n*100:.1f}%'
def frac(k,m):return f'{k}/{m} ({pct(k/m)})'
def test(x,tag,primary=False):
    n,k=x.shape; obs=int(x[:,0].sum()); ctl=int(x[:,1:].sum()); mean=obs/n-ctl/(n*(k-1)); row=x.long().sum(1)
    choices=t.randint(k,(10000,n),generator=g); sim=x.gather(1,choices.T).sum(0); upper=int((sim>=obs).sum()); mc=(1+upper)/10001
    diffs=x[:,0].long()*k-row
    samples=t.randint(n,(10000,n),generator=g); points=diffs[samples].sum(1).sort().values.tolist()
    def interp(fr):
        ix=fr*(len(points)-1); a=math.floor(ix); return (points[a]+(ix-a)*(points[a+1]-points[a]))/(n*(k-1))
    lo=interp(.025); hi=interp(.975)
    sep=' ' if primary else ': '
    report=f'{tag}{sep}{frac(obs,n)} vs {frac(ctl,n*(k-1))}; gap {100*mean:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}], p={mc:.4f}'
    if primary:
        pmf=[1]
        for h in row.tolist(): pmf=[(k-h)*u+h*v for u,v in zip(pmf+[0],[0]+pmf)]
        assert sum(pmf)==k**n
        tail=sum(pmf[obs:])/(k**n); passed=(obs/n>=.25,mc<.01 and lo>.10); match(report+f'; P1={passed[0]} P2={passed[1]}'); log(report,'exact p',format(tail,'.8g'),'MC >= observed',upper,'gates',passed); return passed
    match(report); return report
results=[]
for tag,vals in zip(('A','B','pooled'),[*s,p]):results.append(test(vals['n'][B,:21],f'D02 broad {tag}: own vs Gaussian',True))
verdict='SUPPORTED' if all(results[0]+results[1]) else 'PARTIALLY SUPPORTED' if any(results[2]) else 'REFUTED'; log('D78 registered verdict:',verdict); match('D78 registered verdict: '+verdict)
for name,group,stats in [('all',alln,p),('D02 broad',B,p),('fresh broad',ft,p),('D02 broad top quarter',B,q),('all top quarter',alln,q)]:
    n=stats['n']; punctuation=struct[stats['y']]
    for k,valid in [('narrow',n),('word',n&~punctuation),('structure',n&punctuation)]:
        for ctrl,sel in [('Gaussian',list(range(21))),('borrowed',[0]+list(range(21,29)))]:
            txt=test(valid[group][:,sel],name+' '+k+' own vs '+ctrl)
            if name in ('D02 broad','D02 broad top quarter') and k=='narrow':log(txt)
    txt=test(n[group,1:21],name+' placebo Gaussian #1 vs others'); log(txt)
log('All fixed-seed paired intervals and label-test p-values matched, including separate pooled and descriptive Monte Carlo draws.')
# All placebo choices without privileging the first one, a power sanity test, not a new gate.
for lab,vals in zip(('A','B','pooled'),[*s,p]):
    x=vals['n'][B,1:21].sum(0); y=vals['n'][B,21:].sum(0)
    log('Exploratory',lab,'Gaussian columns all fail P1?',bool((x<len(B.nonzero())*.25).all()),'range',int(x.min()),int(x.max()),'borrowed shift range',int(y.min()),int(y.max()),'of',int(B.sum()))
# Recount primary axes including tied/near boundaries, old vs new and frozen/fresh strata.
real=p['n'][:,0]; previous=[r for r in table(L/'20261224-wave4-D31/own_census.tsv') if r['layer']=='0']; assert previous==d['oldwrite']
past=t.tensor([r['own_class'] in ('single','few') for r in previous]); py=t.tensor([vocab.index(r['top_char']) for r in previous]); hit=past&real
log('Writes',collections.Counter(names[i] for i in p['c'][:,0].tolist()),'narrow',frac(int(real.sum()),H),'loss',frac(int(minus['n'].sum()),H))
log('Real narrow targets',collections.Counter(char(i) for i in p['y'][real,0])); log('D31 vs D78 same narrow/not',frac(int((real==past).sum()),H),'same top among double narrow',frac(int((p['y'][hit,0]==py[hit]).sum()),int(hit.sum())))
for label in ('multi','broad','context'):
    sel=t.tensor([c==label for c in r['cat']]); log(label,frac(int(real[sel].sum()),int(sel.sum())))
# Resampling count vectors (recompute narrow via the top ten, not sorted cumulative coverage).
g=G(78061); bs=d['blocks'].transpose(0,1); nblock=len(bs); sel=t.randint(nblock,(1000,nblock),generator=g)
assert nblock==24 and t.allclose(bs.sum(0),totals[:,:,0].sum(1))
res=[]
for draw in sel.split(25):
    mult=t.stack([i.bincount(minlength=nblock) for i in draw]).double()
    total=(mult@bs.reshape(nblock,-1)).view(-1,H,V); n=mult@d['bn'].T; assert n.min()>0
    pos=total.relu(); mass=pos.sum(-1); ten=pos.topk(10).values
    res.append((mass>=.001*n)&((ten[:,:,0]>=.5*mass)|(ten.sum(-1)>=.90*mass)))
bsval=t.cat(res).double(); bsr=bsval.mean(0)
for sel in [B,alln]:
    ci=bsval[:,sel].mean(1).quantile(t.tensor([.025,.975],dtype=F)).tolist(); txt=f'block interval [{pct(ci[0])}, {pct(ci[1])}]'; match(txt); log('10-poem block bootstrap 1000 draws',int(sel.sum()),txt)
# Target identity != retained narrow status. Rebuild each orientation independently.
confirmed=s[0]['n']&s[1]['n']&(s[0]['y']==s[1]['y']); rests=[]; kept=[]; remain=[]
for i,label in enumerate(('A→B','B→A')):
    j=1-i; y=s[i]['y']; cue=d['cue'][:,i]; lost=d['fire'][:,j][t.arange(H)[:,None],cue]; remaining=N[:,j,None]-lost; remain.append(remaining)
    assert (remaining>0).all(); rr=writes((totals[:,j]-d['omit'][:,i])/remaining[...,None]); rests.append(rr)
    same=(rr['y']==y)&confirmed; eligible=(remaining>=50)&confirmed; surv=eligible&same&rr['n']; kept.append(surv)
    log(label,'real confirmed',int(confirmed[:,0].sum()),'min remaining',int(remaining[confirmed].min()),'same target alone',frac(int(same[:,0].sum()),int(confirmed[:,0].sum())),'narrow AND same target',frac(int(surv[:,0].sum()),int(confirmed[:,0].sum())))
    for ii in (same[:,0]&~surv[:,0]).nonzero().flatten().tolist():log(label,'same target but no longer narrow',f'n{ii}',char(y[ii,0]),'→',char(rr['y'][ii,0]),names[int(rr['c'][ii,0])],f"S1 {float(rr['s'][ii,0]):.1%} W90 {int(rr['w'][ii,0])}")
    for kind,subset in [('own',slice(0,1)),('Gaussian',slice(1,21)),('borrowed',slice(21,29))]:
        for tag,cond in [('all',t.ones_like(same)),('word',~struct[y]),('structure',struct[y])]:
            def num(m):return int((m&cond)[:,subset].sum())
            disc=num(s[i]['n']); conf=num(confirmed); n=num(eligible); k=num(surv); den=surv[:,subset].numel()
            txt=f'{label} {kind} {tag}: discovered {disc}, confirmed {conf}, low support {conf-n}; transfer {frac(k,n)} eligible; {frac(k,den)} all directions'; match(txt); log(txt)
            if i==0 and kind=='own':
                null=writes(d['null']/remaining[:,0,None,None]); success=null['n']&(null['y']==y[:,0:1]); rates=success.double().mean(1)
                val=float(rates[(eligible&cond)[:,0]].mean()); match(txt+'; random deletion '+pct(val)); log('same-count random retention',tag,pct(val),'100 trials each')
                if tag=='all':allrates=rates
    if i==0:
        for nj in [8,23,56,106,121]:
            x=cue[nj,0]; sy=y[nj,0]; eff=d['test_y'][nj,0]; off=d['baseline_y'][nj,0]; keep=t.arange(V)!=x
            low=float(off[keep].sum()/remaining[nj,0]); high=float((off[keep]+eff[keep]).sum()/remaining[nj,0]); ratio=float(eff[x]/eff.sum()); freq=float(lost[nj,0]/N[nj,1]); ss=float(rr['s'][nj,0]); txt=next(z for z in out if z.startswith(f'n{nj} ') and ' cue ' in z)
            assert all(pct(v) in txt for v in (freq,ratio,ss)); match(f'elsewhere {100*low:.3f}%→{100*high:.3f}%')
            log(f'n{nj} {char(x)}→{char(sy)} B cue fraction {pct(freq)} share {pct(ratio)} removed; remaining S1 {pct(ss)}, off→on {100*low:.3f}%→{100*high:.3f}%')
# Cross-validation of recorded row-level artifacts; TSV numbers are printed to nine significant figures.
for j,row in enumerate(census):
    assert row['write']==names[int(p['c'][j,0])] and row['top_write']==char(p['y'][j,0])
    assert row['loss_class']==names[int(minus['c'][j])] and row['loss_top']==char(minus['y'][j])
    for field,value in [('M',p['m'][j,0]),('S1',p['s'][j,0]),('W90',p['w'][j,0]),('loss_S1',minus['s'][j]),('loss_W90',minus['w'][j]),('gaussian_narrow_of_20',p['n'][j,1:21].sum()),('borrowed_narrow_of_8',p['n'][j,21:].sum()),('block_narrow_rate',bsr[j]),('transfer_AB',kept[0][j,0]),('transfer_BA',kept[1][j,0]),('B_random_deletion_rate',allrates[j]),('confirmed',confirmed[j,0])]:near(row[field],value)
for i,row in enumerate(table(D/'directions.tsv')):
    j,k=divmod(i,29); assert j==int(row['neuron']) and k==int(row['dir_id']) and int(row['confirmed'])==confirmed[j,k]
    assert row['source']==('own' if k==0 else 'Gaussian' if k<=20 else 'borrowed')
    assert row['donor']==(str(int(d['donors'][j,k-21])) if k>20 else '-')
    assert row['write']==names[int(p['c'][j,k])] and row['top']==char(p['y'][j,k]) and row['strongest_quarter_write']==names[int(q['c'][j,k])]
    for field,stat in [('M','m'),('S1','s'),('W90','w')]:near(row[field],p[stat][j,k])
    for h,pref in enumerate(['AB_','BA_']):
        assert row[pref+'target']==char(s[h]['y'][j,k]) and row[pref+'cue']==char(d['cue'][j,h,k]) and row[pref+'discovery_class']==names[int(s[h]['c'][j,k])]
        assert int(row[pref+'transfers'])==kept[h][j,k] and int(row[pref+'test_remaining'])==remain[h][j,k]
        assert row[pref+'rest_top']==char(rests[h]['y'][j,k]) and row[pref+'rest_class']==names[int(rests[h]['c'][j,k])]
        for field,stat in [('rest_M','m'),('rest_S1','s'),('rest_W90','w')]:near(row[pref+field],rests[h][stat][j,k])
assert i+1==3712
# Vectorize the comparison with by_char.tsv to separate negligible printed noise from column misalignment.
rawrows=list(table(D/'by_char.tsv')); assert len(rawrows)==H*V and all((int(row['neuron']),int(row['vocab_id']),row['char'])==(ii//V,ii%V,vocab[ii%V]) for ii,row in enumerate(rawrows))
def compare(field,expect):
    printed=t.tensor([float(row[field]) if row[field]!='NA' else t.nan for row in rawrows],dtype=F).view(H,V)
    t.testing.assert_close(printed,expect.double().expand(H,V),equal_nan=True,rtol=5.2e-9,atol=1.e-12)
off=d['off'].sum(1)/N.sum(1)[:,None]; d0=M[:,0]; fires=d['fire'].sum(1); z=r['total']==0
compare('input_count',r['total']);compare('input_mean_act',r['mean'].masked_fill(z,t.nan));compare('fresh_fires',r['k']);compare('frozen_fires',fires);compare('frozen_share',fires/N.sum(1)[:,None]);compare('frozen_recall',fires/r['total']);compare('output_Poff',off);compare('output_Pon',off+d0);compare('output_delta',d0);compare('output_added_share',d0.relu()/p['m'][:,0,None]);compare('n_A',d['fire'][:,0]);compare('n_B',d['fire'][:,1]);compare('B_sum_off_on_target_A_by_input',d['baseline_y'][:,0])
for h,l in enumerate('AB'):
    assert all(row['target_'+l]==char(s[h]['y'][i//V,0]) for i,row in enumerate(rawrows)); compare(l+'_sum_delta_on_target_'+l+'_by_input',d['cue_y'][:,h]);compare('BA'[h]+'_sum_delta_on_target_'+l+'_by_input',d['test_y'][:,h]); assert t.equal(d['cue_y'][:,h].argmax(-1),d['cue'][:,h,0])
log('Tables verified: census.tsv 128, by_char.tsv 49152, directions.tsv 3712, read_controls.tsv 1152. Frozen vs fresh and direction axes cross-checked.')
assert sha(wf)==wh; log('weights after',sha(wf),'verification design',sha(R/'PREREG.md'));log('RECOUNT PASS; duration',round(time.monotonic()-now,2))
