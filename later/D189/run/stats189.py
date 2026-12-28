"""D189 stats from two margins of raw sums. Means divide by valid cases, including x=0.
The resampling unit for the CI is a page pair. The reference null swaps output
labels, one sign per fixed candidate pair. No score or selection changes on a swap.
"""
import torch as t

def gen(seed): return t.Generator().manual_seed(seed)
def signs(n,k,seed): return t.randint(2,(n,k),generator=gen(seed)).double()*2-1

def report(c,v,names):
    n=len(c['slots']); k=len(names); assert n==1536 and k==56
    print('Interior = nonlast Han including openers in completed lines; strict also drops openers. t=12..79 predicts t+1, history through t, older lag >=4.')
    print('Coverage interior slots',int(c['slots'].sum()),'covered',int(c['covered'].sum()),'strict slots',int(c['strict_slots'].sum()))
    print('Mean matched mass among all common unseen Han before balancing %.5f%%'%(100*c['support'].sum()/c['slots'].sum()))
    for route in ('qk','pos'):
        print('Older attention on interior slots',route,'%.6f'%(c['mass.'+route].sum()/c['slots'].sum()))
    print('all = full panel; twins = exact tags; strict = full panel excluding openers')
    for panel in ('all','twins','strict'):
        key=panel+'.n'; active=panel+'.active'
        print(panel,'valid dyad-slots',int(c[key].sum()),'nonzero x',int(c[active].sum()),'dyads',int((v[key]>0).sum()),'informative',int((v[active]>0).sum()),'page pairs',int((c[key]>0).sum()))
    print('95% paired percentile CIs over 4000 poem-pair bootstraps seed 1892702. LABEL: 19999 vocabulary-pair sign draws (seed 1892703) + observed; null mean 0; p+ upper, pAbs two-sided. Positive test CI lower >0 AND p+ <=0.05.')
    print('x = own-minus-other older final presence for a minus that for b; d = change in a:b log odds before temperature. Units: signed x*d in millinats (1000 millinats per nat); pp measures x*(sigmoid(d)-0.5) in percentage points.')
    print('qk = stock; pos = only position.1 routes L0H1; red = stock near weights, stock older mass distributed by position. _keep = older write with input 96..127 omitted vs older cut; _loss = intact minus that no-sound state.')
    print('total=all terms, final=output finals, rest=other output sound, resid=total-final; residPP=pp recomputed on resid. nat=actual pair probability change in points; natFixed holds baseline and drops final only in d, natEdit removes final from BOTH logits before differencing pair probabilities.')
    draws=t.randint(n,(4000,n),generator=gen(1892702))
    freq=t.zeros(4000,n).scatter_add_(1,draws,t.ones_like(draws,dtype=t.float64)); del draws
    bank=signs(19999,k,1892703); keys=list(c)
    table=t.stack(list(c.values()),1); agg=t.cat((table.sum(0,keepdim=True),freq@table),0)
    assert t.isfinite(agg).all(); del freq
    S=dict(zip(keys,agg.T)); metrics={}; byv={}; results={}; quant=t.tensor([.025,.975])
    def bounds(z):
        assert t.isfinite(z).all()
        lo,hi=z[1:].quantile(quant).tolist(); return float(z[0]),lo,hi
    def ratio(key,num,den):
        if not (den>0).all():
            print('RATIO',key,'undefined (nonpositive denominator(s))'); return None
        z=num/den; est,lo,hi=bounds(z)
        print('RATIO %-34s %+.5f [%+.5f, %+.5f]'%(key,est,lo,hi)); return (est,lo,hi)
    def add(key,w,y,show=True):
        # w = observed and resampled means; y = contributions per vocabulary pair (sum to observed).
        est,lo,hi=bounds(w); assert abs(float(y.sum())-est)<1e-9,(key,y.sum(),est)
        null=bank@y; tol=1e-11
        p=(1+int((null>=est-tol).sum()))/20000
        pa=(1+int((null.abs()>=abs(est)-tol).sum()))/20000
        q025,q95,q975=null.quantile(t.tensor([.025,.95,.975])).tolist()
        metrics[key]=w; byv[key]=y; results[key]=(est,lo,hi,p,pa,q025,q95,q975)
        if show: print('%-34s %+.5f [%+.5f, %+.5f] p+=%.5f pAbs=%.5f null95=%+.5f null2.5..97.5=[%+.5f, %+.5f]'% (key,est,lo,hi,p,pa,q95,q025,q975))
    def ok(key):
        e,lo,hi,p,*_=results[key]; return lo>0 and p<=.05
    def subtract(name,a,b): add(name,metrics[a]-metrics[b],byv[a]-byv[b])
    def robustness(key,panel):
        num=v[key]; den=v[panel+'.n']; support=den>0
        loo=(num.sum()-num[support])/(den.sum()-den[support]); q=t.where(support)[0]
        h1,h2=c[key].chunk(2); d1,d2=c[panel+'.n'].chunk(2)
        print('ROBUST %-26s LOO [%+.5f (%s), %+.5f (%s)] positive %d/%d informative; seed halves %+.5f %+.5f'%(key,loo.min(),names[int(q[loo.argmin()])],loo.max(),names[int(q[loo.argmax()])],int((num>0).sum()),int((v[panel+'.active']>0).sum()),h1.sum()/d1.sum(),h2.sum()/d2.sum()))
    def calibration(panel):
        print('Label sensitivity: shuffled cases 500 seed 1892704; planted x-proportional d normalized to 1 or 4 millinats of signed score. Counts with one-sided p <=0.05.')
        target=signs(500,k,1892704); x2=v[panel+'.xx']; unit=x2/x2.sum()
        assert abs(float(unit.sum())-1)<1e-12
        # A plant lambda*x in d adds exactly lambda*sum(x^2)/N to mean x*d.
        # For a background with reassigned signs, align each plant with the reassigned x.
        control=bank@unit; assert 1+int((control>=1-1e-11).sum())<=1000
        for metric in ('total','final','resid'):
            key=panel+'.qk.'+metric; rows=target*byv[key]
            plant=rows+unit; assert (plant.sum(1)-rows.sum(1)-1).abs().max()<1e-10
            ns=[0,0,0]
            for batch in rows.split(50):
                diff=bank@batch.T-batch.sum(1)
                for j,level in enumerate((0,1,4)):
                    ranks=(diff+level*(control[:,None]-1)>=-1e-11).sum(0)+1
                    ns[j]+=int((ranks<=1000).sum())
            print('CAL %-21s at 0,1,4:'%key,*[str(count)+'/500' for count in ns])
    verdicts=[]
    for panel in ('all','twins','strict'):
        den=S[panel+'.n']; assert (den>0).all(); print('\nPANEL',panel)
        for route in ('qk','pos','red','qk_keep','qk_loss','pos_keep','pos_loss'):
            if panel=='strict' and '_' in route: continue
            root=panel+'.'+route+'.'
            for m in ('total','word','tags','final','rest','resid','pp','residPP','nat','natFixed','natEdit'):
                key=root+m
                if key not in S: continue
                add(key,S[key]/den,v[key]/den[0])
            diff=metrics[root+'total']-sum(metrics[root+k] for k in ('word','tags','final','rest'))
            assert diff.abs().max()<1e-9
            if panel=='twins': assert metrics[root+'tags'].count_nonzero()==0
            if route in ('qk','pos','red'):
                for m in ('word','tags','rest'): subtract(root+'without_'+m,root+'total',root+m)
                for m in ('total','final','resid','pp','residPP'): robustness(root+m,panel)
        base=panel+'.qk.'; pos=panel+'.pos.'; red=panel+'.red.'
        for key in ('total','final','resid','word','tags','rest','pp','residPP'):
            for l,a,b in [('qk-pos',base,pos),('qk-red',base,red),('red-pos',red,pos)]:
                subtract(panel+'.'+l+'.'+key,a+key,b+key)
        print('SUBTRACTION and ROUTING',panel)
        for route in ('qk','pos','red'):
            root=panel+'.'+route+'.'
            r=ratio(root+'resid/total',metrics[root+'resid'],metrics[root+'total'])
            rp=ratio(root+'residPP/pp',metrics[root+'residPP'],metrics[root+'pp'])
            ratio(root+'final/total',metrics[root+'final'],metrics[root+'total'])
            A=ok(root+'total') and ok(root+'pp'); B=ok(root+'final')
            C=A and B and all(z is not None and z[1]>-.2 and z[2]<.2 for z in (r,rp))
            clear=A and any(z is not None and (z[1]>.2 or z[2]<-.2) for z in (r,rp))
            print('TEST',panel,route,'A',A,'B',B,'C',C,'clear_non_erasure',clear,'residual+',ok(root+'resid'),'positive_pp_residual',ok(root+'residPP'))
            if route=='qk' and panel!='strict': verdicts.append((A,B,C,clear))
            if route!='qk':
                rr=ratio(root+'total/qk.total',metrics[root+'total'],metrics[base+'total'])
                print('ROUTE',panel,route,'retains_half',rr is not None and rr[1]>.5,'positive_stock_increment',ok(panel+'.qk-'+route+'.total'))
            if panel!='strict' and route!='red':
                keep=panel+'.'+route+'_keep.'; loss=panel+'.'+route+'_loss.'
                for metric in ('total','word','tags','final','rest','resid'):
                    assert (metrics[root+metric]-metrics[keep+metric]-metrics[loss+metric]).abs().max()<1e-9
                for metric in ('total','final'):
                    ratio(root+'keep/base.'+metric,metrics[keep+metric],metrics[root+metric])
                    print('INPUT',panel,route,metric,'retained+',ok(keep+metric),'loss+',ok(loss+metric))
        if panel!='strict': calibration(panel)
    with open('summary.tsv','w') as fp:
        print('label','obs','lo','hi','p_upper','p_abs','null025','null950','null975',sep='\t',file=fp)
        for key,row in results.items(): print(key,*row,sep='\t',file=fp)
    print('A = both total and pp +; B = final +; C = A & B & both residual fraction intervals inside [-0.20,+0.20]. Clear non-erasure requires A and at least one interval outside that band.')
    if all(z[2] for z in verdicts): verdict='SUPPORTED'
    elif all(z[3] for z in verdicts): verdict='REFUTED'
    elif not any(z[0] for z in verdicts): verdict='NO REPLICATION'
    else: verdict='PARTIAL/UNRESOLVED'
    print('VERDICT D189 output-final erasure',verdict)
