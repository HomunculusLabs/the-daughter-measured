"""D129-v. Independent statistics, receipt and decision checks after the full model replay."""
import sys
sys.dont_write_bytecode=True
from verify import HERE, ORIG, LOG, WP, sha, fetch, seals, record, t, re, json, math, time, Counter
from statistics import NormalDist
receipt=LOG.splitlines()
labels=('108->110','110->108'); groups=('all','unseen','seen'); names=('cross/stock','cross/same','cross/unrelated','same/stock','unrelated/stock')
# Map to the *relevant* D129 output line(s) for each source line rather than to an arbitrary occurrence.
addresses={
 'brief.md':{2:[1],4:[1],12:[7,8,9,27,281],16:[100,101],20:[282,291,294],21:[286,292,295],23:[44,101,115,136,75,273,275],25:[282,286,153,154,174,175],27:[282,283,284,286,287,288],31:[281,297,237,243,301],33:[231,255,302,307],35:[28,61],39:[44,45],43:[8,282,286]},
 'index_line.txt':{1:[1,281,282,286,291,292,297,243]},
 'followups.json':{3:[8,283,284,287,288],4:[1,7,8,9,282,283,284,286,287,288]}}
number=re.compile(r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?%?')
def numeric():
    brief=(ORIG/'brief.md').read_text(); idx=(ORIG/'index_line.txt').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D129')
    assert re.findall('^## .*',brief,flags=re.M)==['## Verified','## What it means','## Open questions'] and len(idx.splitlines())==1
    proposals=json.loads((ORIG/'followups.json').read_text()); assert len(proposals)==1 and set(proposals[0])=={'title','goal'}
    assert 'held-out diagonal' in proposals[0]['goal'] and 'off-diagonal' in proposals[0]['goal']
    total=0
    for f,line_map in addresses.items():
        rows=(ORIG/f).read_text().splitlines(); count=0
        for line,text in enumerate(rows,1):
            tokens=number.findall(text)
            if not tokens: continue
            links=line_map[line]; details=[]
            for tok in tokens:
                proof=next((k for k in links if re.search(r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)',receipt[k-1])),None)
                assert proof,(f,line,tok,links)
                details.append(f'{tok}@{proof}'); count+=1
            record(f'{f}:{line} ' + ' '.join(details))
        record(f'{f} numeric occurrences {count}/{count} (token@D129-output-line)'); total+=count
    record('All numeric citations linked to contextual receipts:',total)

def gen(s): return t.Generator().manual_seed(s)
def boot(x,g,size=3000):
    # Directly index units, not a vector of frequency weights. Row zero is the full estimate.
    assert t.isfinite(x).all() and size%100==0
    n=x.size(0); y=t.empty((size+1,)+x.shape[1:]); y[0]=x.mean(dim=0)
    for k in range(1,size,100):
        ind=t.randint(0,n,(100,n),generator=g)
        y[k:k+100]=x[ind].mean(dim=1)
    return y

def ci(z):
    s=t.sort(z[1:],dim=0).values
    def pct(p):
        k=p*(len(s)-1); i=int(k); return s[i]+(k-i)*(s[i+1]-s[i])
    return t.stack([z[0],*[pct(p) for p in (.025,.975,.005,.995)]]).exp()

def fmt(z,wide=False):
    point,l,h,l99,h99=ci(z).tolist(); extra=f' 99% [{l99:.7f}, {h99:.7f}]' if wide else ''
    return f'{point:.7f} [{l:.7f}, {h:.7f}]'+extra

def assertline(s):
    assert s in receipt, s
    record('recomputed',s)

def log_effects(d):
    # Computes paired changes from cross-products of masses. Cases with empty support are filtered separately.
    A=d[..., [1,1,1,2,3],:]; B=d[..., [0,2,3,0,0],:]
    return t.log(A[...,0]*B[...,1]/(A[...,1]*B[...,0]))

def compare(prefix,z,control=False):
    assertline(prefix+' '+' '.join(k+'='+fmt(z[:,j],j==0) for j,k in enumerate(names[:3])))
    if control:assertline(prefix+' '+' '.join(names[j]+'='+fmt(z[:,j]) for j in [3,4]))

def power(y,g,title):
    n=len(y); sums=[]
    for k in range(10):
        flips=t.randint(0,2,(100,n),generator=g).mul_(2).sub_(1)
        sums.extend((flips.to(y.dtype)@y).tolist())
    # Reconstruct SE separately from invariant second moment and the flipped means.
    mu=t.tensor(sums)/n; err=((y.square().sum()-n*mu.square())/(n-1)/n).sqrt(); q=mu-1.96*err
    null=int((q>0).sum()); hit=int((q+math.log(1.01)>0).sum())
    sd=float(y.std()); se=sd/math.sqrt(n); G=NormalDist(); mde=math.exp(se*(G.inv_cdf(.995)+G.inv_cdf(.8)))
    assertline(f'CAL {title} n={n} sd_log={sd:.7f} se_log={se:.7f} approx_80pct_99ci={mde:.7f} null_above_1.96SE={null}/1000 power_plant_1.01={hit}/1000')

def primary(data,counts,ways):
    g=gen(12903); cal=gen(12906); primary=[]; allclaims=[]
    for j,tier in enumerate(groups):
        boot_by=[]
        for w,fam in enumerate(labels):
            rows=ways==w; ok=(counts[rows,j]>0).all(-1); d=data[rows,0,j]
            assert t.equal((d>0).all((1,2)),ok)
            name=f'END {fam} {tier} n={int(ok.sum())}'
            x=log_effects(d[ok]); b=boot(x,g); boot_by.append(b)
            compare(name,b,True)
            if j<2:
                power(x[:,0],cal,name); primary.append(ci(b[:,:3])); assert ok.all()
            p=float(b[0,0].exp()); display=f'{tier} {fam} n={len(x):,} odds={p:.7f}x = {(p-1)*100:+.2f}%'; assert display in LOG
            record(display)
            # Verify the exact mean masses, over all poems, including one-sided support.
            avg=d.sum(0)/len(d); pooled=float(log_effects(avg)[0].exp()); assert f'{fam} {tier} pooled cross/stock={pooled:.7f} ' in LOG
            record('with one-sided pages:',fam,tier,'pooled odds gain',f'{pooled:.7f}', 'both',len(x),'of',f'{len(d):,}')
            for a,arm in enumerate(['stock','opposite','same','unrelated']):
                d0,o0=avg[a]; dd,do=avg[a]-avg[0]; line=f'  {arm} D={d0:.9f} O={o0:.9f} deltaD={dd:+.9f} deltaO={do:+.9f}'
                assert line in receipt
            if j==0:
                assert (avg[1,0]>avg[0,0]) and (avg[1,1]<avg[0,1])
                changes=abs(avg[1]-avg[0]); assert changes[1-w]>changes[w]
                for k,tag in enumerate(['donor','original']):
                    line=f'{tag} mean mass % {avg[0,k]*100:.4f}% to {avg[1,k]*100:.4f}%, change {(avg[1,k]-avg[0,k])*100:+.4f} pp'; assert line in LOG; record(fam,line)
            for read,label in enumerate(['vocab','sample085','dropTwo'],1):
                y=data[rows,read,j]; y=y[(y>0).all((1,2))]; stats=log_effects(y)[:,0]
                assert f'CHECK {label} {tier} {fam} n={len(y)} {stats.mean().exp():.7f}' in LOG
            allclaims.append((fam,tier))
        balanced=t.stack(boot_by).mean(0); compare(f'END balanced {tier}',balanced,True)
    A=t.stack(primary); flags=A[:,1,:]>1; supported=bool(flags.all())
    record('Reciprocal decision:',int(flags.sum()),'of',flags.numel(),'positive lower 95% bounds across 2 directions x 2 endpoints x 3 controls;', 'SUPPORTED' if supported else 'not supported')
    floor=A[:,3,0].min(); high=A[:,4,0].max(); record('Minimum cross/stock lower 99%',f'{floor:.7f}', 'maximum upper',f'{high:.7f}', 'prediction under 1.01 fails in all',len(A),'cells:',bool(floor>1.01))
    assert supported and floor>1.01 and 'verdict=SUPPORTED' in LOG
    return supported

def match(data,ways,pairs,slots,supported):
    g=gen(12905); first,second,same=t.tensor(pairs).T; x=log_effects(data[:,0]); ids=ways[first]
    ends=x[first]; ins=x[second]; z=t.cat([ends[:,:,:1],ins[:,:,:1],ends-ins],dim=-1)
    counts=[]; signs=[]; pooledtest=[]
    for strict,tag in [(False,'matched'),(True,'prevExact')]:
        for j,sub in enumerate(groups):
            two=[]
            for w,label in enumerate(labels):
                ix=t.isfinite(z[:,j]).all(1)&(ids==w)
                if strict: ix=ix&same.bool()
                y=z[ix,j]; b=boot(y,g); two.append(b)
                name=f'{tag} {label} {sub} n={len(y)}'
                assertline(f'{name} end={fmt(b[:,0])} inside={fmt(b[:,1])}')
                compare(f'{name} premium',b[:,2:])
                if not strict and j<2:
                    counts.append(len(y)); signs.append(float(b[0,2]))
            both=sum(two)*.5; name=f'{tag} balanced {sub}'
            assertline(f'{name} end={fmt(both[:,0])} inside={fmt(both[:,1])}')
            compare(f'{name} premium',both[:,2:])
            if not strict and j<2:
                pooledtest.append(ci(both[:,2:5])); record('Pooled raw gains over stock',sub,f'end={(both[0,0].exp()-1)*100:+.2f}% inside={(both[0,1].exp()-1)*100:+.2f}%')
    Z=t.stack(pooledtest); low=Z[:,1]; fails=(low<=1).nonzero().tolist()
    passed=supported and min(counts)>=300 and min(signs)>0 and (low>1).all().item()
    assert not passed and fails==[[1,2]] and 'ending enhancement=NOT ESTABLISHED' in LOG
    record('Line-end enhancement NOT ESTABLISHED: matched direction sizes',counts,'all raw signs positive',min(signs)>0,'pooled tests missed',[(groups[i],names[j]) for i,j in fails],'of',low.numel())
    record('Pooled raw cross/stock premium excludes 1.01 at 95%:',bool((Z[:,2,0]<1.01).all()),'at 99%:',bool((Z[:,4,0]<1.01).all()),'negative at 95%:',bool((Z[:,2,0]<1).any()))
    assert t.isfinite(z[:,:2]).all()
    def split(y,seed,draws,good):
        g=gen(seed)
        return (boot(y[good&(ids==0)],g,draws)+boot(y[good&(ids==1)],g,draws))*.5
    eligible=t.ones(len(z),dtype=t.bool); keep=t.tensor([len(slots[i]['han'])>1 for i in first.tolist()])
    assert int(keep.sum())==1952 and int(same.sum())==936
    alt=split(z[:,1,4],12910,30000,eligible)
    nonopen=split(z[:,0,2],12911,3000,keep)
    for title,res,k in [('post hoc 30000 redraws unseen vs unrelated',alt,301),('post hoc 1952 non-openings',nonopen,307)]:
        val,lo,hi,*_=ci(res); f=f'{val:.7f}x = {(val-1)*100:+.2f}% [{lo:.7f}, {hi:.7f}]'
        assert f in receipt[k-1]; record(title,f)
    # Different seed, independent of tests above. Preserve the same pair, direction and slot for each arm.
    vals=z[:,:2,2:5]; repeated=split(vals,5012912,10000,eligible)
    record('Verifier sensitivity, 10000 fresh paired draws; not a new vote')
    for j in (0,1):
        for k in range(3):
            value=vals[:,j,k]; v=repeated[:,j,k]; residual=v[1:]-v[0]
            se=.5*math.sqrt(sum(float(value[ids==w].var())/int((ids==w).sum()) for w in (0,1)))
            critical=1.96*se; planted=float((residual+math.log(1.01)>critical).double().mean())
            record(groups[j],names[k],fmt(v),'analytic log SE',f'{se:.7f}', 'centered +1% detection at 1.96SE',f'{planted:.4f}')

def coherent(obs,ways):
    y=t.tensor(obs['panel']); w=ways[obs['picks']]
    for j,sub in enumerate(groups[:2]):
        assert (y[:,j]>0).all(); assert t.bincount(w).tolist()==[384,384]
        odds=y[:,j,:,0]/y[:,j,:,1]; score=(odds[:,1:]/odds[:,:1]).log().mean(0)
        max_null=score[1:].abs().max(); beaten=int((score[1:].abs()>=abs(score[0])).sum())
        assertline(f'{sub} n=[384, 384] actual={score[0].exp():.7f} actual_log={score[0]:+.7f} absolute_rank={beaten+1}/40 matched_or_beaten={beaten}/39 max_abs_unrelated_log={max_null:.7f}')
        assert all(f'{axis}:{v.exp():.7f}' in receipt[273+2*j] for v,axis in zip(score[1:],obs['axis_chars']))
        record('Coherent controls',sub, 'all fixed axes checked',len(score)-1,'over',len(odds),'pages')

def describe_cues(books,slots,d,n):
    words=[books[p['poem']][p['cue']] for p in slots[:n]]; by=Counter(words); allx=log_effects(d[:n,0,:2])
    for word,num in by.items():
        pooled=allx[t.tensor([w==word for w in words]),:,0].mean(0).exp()
        assert f'{word} n={num} all={pooled[0]:.7f} unseen={pooled[1]:.7f}' in LOG
    record('Cue-specific gains checked',len(by),'cue types. Recomputed example raw gain',f'{float(allx[0,0,0].exp()):.7f}')
    assert f'{float(allx[0,0,0].exp()):.7f}x' in receipt[284]

def main():
    init=seals(); record('D129-v, independent scalar and resampling checks',time.strftime('%F %T %Z'))
    numeric(); books,obs=fetch(); n=obs['n']; slots=obs['slots']; ways=t.tensor([p['way'] for p in slots]); d=t.tensor(obs['data']); c=t.tensor(obs['counts'])
    assert all(j['slot']==j['han'][-1] for j in slots[:n]); assert len(set(p['poem'] for p in slots[:n]))==n
    assert (d>=0).all() and (d<=1).all() and (d[:,:,0]-d[:,:,1]-d[:,:,2]).abs().max()<1e-13
    assert t.equal((d[:,0]>0).all(2),c>0)
    supported=primary(d[:n],c[:n],ways[:n]); match(d,ways,obs['matches'],slots,supported)
    coherent(obs,ways); describe_cues(books,slots,d,n)
    assert seals()==init
    record('Time',time.strftime('%F %T %Z'),'weight SHA256',sha(WP),'D129 PREREG',sha(ORIG/'PREREG.md'),'verifier PREREG',sha(HERE/'PREREG.md'))
    record('STATISTICS AND RECEIPTS PASS')
if __name__=='__main__':main()
