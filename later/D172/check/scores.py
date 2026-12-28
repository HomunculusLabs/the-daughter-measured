"""Full matched re-analysis of worker TSV, with no worker code or serialized resamples. dpy scores.py"""
import sys
sys.dont_write_bytecode=True
from core import *
from math import floor

ledger={r:i for i,r in enumerate(rows,1)}; checked=set()
def match(line,show=False):
    assert line in ledger,line
    checked.add(line)
    if show: print('matched L%d'%ledger[line],line)
def pct(x):return f'{float(x):.3%}'
def pp(x):return f'{100*float(x):+.3f}'
def row(x,fn=pp):return ' '.join(map(fn,x))
def ci(a):return f'{pp(a[0])} [{pp(a[1])}, {pp(a[2])}]'
def equiv(a):return bool(a[...,1:].abs().max()<.03)
def select(bits,names=V):return ''.join(name for name,on in zip(names,bits) if on) or 'none'
qnames=[a[1:] for a in labels[7:]]

def make_weights():
    # Independently build multiplicities rather than the worker scatter_add. Reuse draw order.
    rng=t.Generator().manual_seed(17227)
    ids=t.randint(0,192,(5000,384),generator=rng);ids+=t.arange(5000)[:,None]*384+(t.arange(384)//192*192)[None,:]
    weights=t.bincount(ids.flatten(),minlength=5000*384).view(5000,384)
    assert (weights.reshape(5000,2,192).sum(2)==192).all()
    print('paired bootstrap, torch seed 17227; 5000 resamples each preserving both strata of 192 whole X, marginal 99% intervals')
    return weights.to(dt)
def summary(a):
    assert a.size(0)==384
    m=(weights@a.reshape(384,-1)/384).sort(dim=0).values
    def interp(q):
        pos=q*(len(m)-1); lo=floor(pos);return m[lo]+(pos-lo)*(m[lo+1]-m[lo])
    return t.stack([a.mean(0),interp(.005).reshape(a.shape[1:]),interp(.995).reshape(a.shape[1:])],-1)

def calc(z):
    e=z[...,1:2]; v=z[...,:1]; q=z[...,7:]; j=e*q
    han=q[...,[qnames.index(x) for x in ('T','時候','L','noun4','O')]]/q[...,2:5].sum(-1,keepdim=True)
    assert (han[...,[0,2,4]].sum(-1)-1).abs().max()<1e-12
    return dict(v=v,e=e,ve=e*v,q=q,j=j,full=v*j,pre=z[...,2:7],han=han)
def group(a,g):return {k:v[:,:,G[g]].mean(2) for k,v in a.items()}

def direct_parts(a,ref):
    # Work explicitly over all Cartesian insert pairs at constant X, S, V.
    def paired(key):return a[key][:,:,G['N'],None],a[key][:,:,None,G[ref]]
    e1,e0=paired('e');q1,q0=paired('q')
    entry=(e1-e0)*(q1+q0)/2;follow=(e1+e0)*(q1-q0)/2
    assert (entry+follow-e1*q1+e0*q0).abs().max()<1e-14
    return entry.mean((1,2,3)),follow.mean((1,2,3))

def winners(e,j,part):
    # All margins are paired; comparing unpaired bounding boxes is not the registered rule.
    margins=t.stack([j[:,:,[i]]-j[:,:,[k for k in range(5) if k!=i]] for i in range(5)],2)
    third=summary(j-e/3); route=summary(part-j/2);lead=summary(margins); ec=summary(e[...,0]);
    above=(third[...,1]>0)&(lead[...,1].min(-1).values>0)&(ec[:,1:2]>0)
    return ec,third,route,above,lead

def controlled():
    for et,qt,passL,passEq in [(.04,0.,False,True),(.09,0.,True,True),(.04,.05,False,False)]:
        lo=t.full((384,1,1),.04,dtype=dt);base=t.tensor([.1,.05,.15,.55,.15],dtype=dt).expand(384,1,5)
        et=t.full_like(lo,et);q=base.clone();q[...,0]+=qt;q[...,3]-=qt
        e=et-lo;j=et*q-lo*base;part=(et-lo)*(q+base)/2
        a,b,c,d,_=winners(e,j,part);res=bool(d[0,3] and c[0,3,1]>0);eq=equiv(summary(q-base))
        assert res==passL and eq==passEq
        print('constructed Δe',pp(e.mean()),'ΔqH',pp(qt),'L destination',res,'equivalence',eq)

def trios(z):
    controls=list(it.combinations(range(4,16),3));yes=t.ones(len(controls),dtype=t.bool)
    for idx in (0,1):
        h=z[idx,:,:,:,0,1].mean(1)
        d=t.stack([h[:,list(t3)].mean(1)-h[:,[c for c in G['C'] if c not in t3]].mean(1) for t3 in controls],-1)
        scores=summary(d);sel=scores[:,1]>.02;yes&=sel
        match(f'control-only trios {modes[idx]} vs residual C lower>.02 {int(sel.sum())} of {len(controls)} largest '+ci(scores[scores[:,0].argmax()]),True)
    match('unrelated trios clearing entry on both '+f'{int(yes.sum())}/{len(controls)} '+' '.join(''.join(M[k] for k in triplet) for triplet,ok in zip(controls,yes) if ok),True)
    assert int(yes.sum())==21 and len(controls)==220
    # Stronger specificity question: does any control-only triple also reverse on all verbs?
    # Point signs only; remove the triple's members from each comparator. This is NOT a p-value.
    passed=t.ones(len(controls),2,2,9,dtype=t.bool)
    for mi in range(2):
        q=z[mi,...,labels.index('qH')];j=(q*z[mi,...,1]).mean((0,1)); q=q.mean((0,1))
        for ri,g in enumerate(['C','B']):
            for idx,trial in enumerate(controls):
                rr=[k for k in G[g] if k not in trial];tt=list(trial)
                passed[idx,mi,ri]=(j[tt].mean(0)>j[rr].mean(0)) & (q[tt].mean(0)<q[rr].mean(0))
    robust=passed.all(1).all(1); allverbs=robust.all(1)
    print('Verifier exploratory, not a new gate. Control trios with reversal by point signs vs both residual lists on both readouts: 想',int(robust[:,0].sum()),'of',len(controls),'all verbs',int(allverbs.sum()),'of',len(controls),[''.join(M[i] for i in k) for k,b in zip(controls,allverbs) if b])

def arms(mode,groups):
    for g,h in groups.items():
        u={k:v.mean((0,1)) for k,v in h.items()}
        for i,v in enumerate(V):
            scores=t.cat([u[k][i] for k in ['v','e','ve']]);tag=mode+' '+v+' '+g
            match('arm '+tag+' '+' | '.join(row(a,pct) for a in [scores,u['j'][i,:5],u['q'][i,:5],u['pre'][i]]))
            if g in ('N','C','B','blank',*N):
                for name in ('j','q'):match('extra '+tag+' '+name+' '+row(u[name][i,5:],pct))
                match('attained '+tag+' J/e '+row(u['j'][i,:5]/u['e'][i],pct)+' P(V的k|XSm) '+row(u['full'][i,:5],pct))
                for s,subj in enumerate(S):
                    match(f'subj {mode} {subj} {v} {g} e J Q '+row(t.cat([h[k][:,s,i,:5].mean(0) for k in ('e','j','q')]),pct))
                if i==0 and mode=='stock':
                    ans=' | '.join(pct(x) for x in [u['e'][i,0],u['j'][i,0],u['j'][i,qnames.index('時候')],u['j'][i,3],u['q'][i,0]])
                    line='| '+{'N':'Trio','blank':'Blank'}.get(g,g)+' | '+ans+' |'
                    assert line in brief; print('PASS table',line)

def compare(mode,a,groups,ref):
    n=groups['N'];c=groups[ref];d={k:(n[k]-c[k]).mean(1) for k in n}
    d['entryPart'],d['followPart']=direct_parts(a,ref)
    assert (d['entryPart']+d['followPart']-d['j']).abs().max()<1e-12 and (d['j'][...,:5].sum(-1,keepdim=True)-d['e']).abs().max()<1e-12
    ec,third,route,lead,pairs=winners(d['e'],d['j'][...,:5],d['entryPart'][...,:5]); more=route[...,1]>0
    qc,jc,pc,hc=[summary(d[k][...,:5]) for k in ['q','j','pre','han']]
    dest=bool(lead[0,3] and more[0,3]);eq=equiv(qc[0]);match(f'G2-G3 local {mode} {ref} L_destination_with_entry {dest} Q all within ±.03 {eq}')
    rr=n['e'].mean((0,1))/c['e'].mean((0,1)); z={k:v.mean(0) for k,v in d.items()}
    for i,v in enumerate(V):
        tag=f'{mode} {v} {ref}';main=v=='想' and mode!='cool'
        dests=','.join(k for k,p in zip(K,lead[i]) if p) or 'none';eps=','.join(k for k,p in zip(K,more[i]) if p) or 'none'
        match(f'Δe {tag} {ci(ec[i])} ratio={float(rr[i]):.4f} Qwithin {equiv(qc[i])} preWithin {equiv(pc[i])} destinations {dests} entry-over-half {eps}',main or (mode=='stock' and ref=='C'))
        for key,matrix in [('J',jc),('Q',qc),('pre',pc)]:
            match('Δ'+key+' '+tag+' '+' '.join(k+'='+ci(b) for k,b in zip(K,matrix[i])),main and key!='pre')
        match(f'parts {tag} entry '+row(z['entryPart'][i,:5])+' follow '+row(z['followPart'][i,:5])+' Δfull '+row(z['full'][i,:5]),main)
        match(f'decision margins {tag} L−Δe/3 {ci(third[i,3])} entryL−ΔjL/2 {ci(route[i,3])}',main and ref=='C')
        if ec[i,1]>.005:match('gain fractions '+tag+' '+' '.join(c1+'='+pct(q/z['e'][i,0]) for c1,q in zip(K,z['j'][i,:5])),main and ref=='C')
        for j in 'jq':match(f'Δextra {tag} {j} '+row(z[j][i,5:]))
        match(f'Han Δ {mode} {ref} {v} pp '+' '.join(c1+'='+ci(b) for c1,b in zip(['T','時候','L','noun4','O'],hc[i])),main)
        for marker in N:
            g=groups[marker];out=t.cat([(g[k]-c[k])[:,:,i,:5].mean((0,1)) for k in ['e','j','q']]);match(f'individual {mode} {v} {marker} vs {ref} e J Q '+row(out),main and marker=='沒' and ref=='B')
    for key in ['j','q','entryPart','followPart','full']:
        stats=summary(d[key][:,0]); match(f'details {mode} 想 {ref} {key} '+' '.join(c1+'='+ci(b) for c1,b in zip(qnames,stats)))
        if mode=='stock' and key in ['q','j','full']:
            print('Exact extensions',mode,ref,key,' '.join(q+'='+ci(stats[qnames.index(q)]) for q in ['時候','noun4','L-no名聲','HP','H+particleH']))
    # isolation and relative checks
    diff=t.stack([d['e'][...,0],d['j'][...,3]],-1);ix=summary(diff[:,0:1]-t.cat((diff[:,1:],diff[:,1:].mean(1,keepdim=True)),1))
    for name,(r1,r2) in zip([*V[1:],'other8'],ix):match(f'interaction {mode} {ref} 想 minus {name} entry {ci(r1)} J_L {ci(r2)}')
    jup=jc[:,0,1]>0; qdn=qc[:,0,2]<0; rev=jup&qdn;sg=(jc[:,0,0]>0)&(qc[:,0,0]<0)
    match(f'joint up and supplied down, stops {mode} {ref} with both 99% marginal intervals on those sides {int(rev.sum())}/9',True)
    print('Reversal point signs',select(sg),'both intervals',select(rev),'least positive lower ΔjH',pp(jc[:,0,1].min()),'largest upper ΔqH',pp(qc[:,0,2].max()))
    if mode!='cool':assert int(rev.sum())==int(sg.sum())==(2 if ref=='blank' else 9)
    if ref=='C' and mode!='cool':
        print('Δj_k minus Δe/3 for 想 (paired)',*[k+':'+ci(s1) for k,s1 in zip(K,third[0])]); print('L residual upper endpoints by verb (pp)',row(third[:,3,2]))
        print('precision at 想: Δe width (pp)',pp(ec[0,2]-ec[0,1]),'ΔqH width',pp(qc[0,0,2]-qc[0,0,1]),'ΔjL width',pp(jc[0,3,2]-jc[0,3,1]))
        print('Diagnostic: qH direction exceptions among individual markers vs C',[(k,select((groups[k]['q']-c['q'])[...,0].mean((0,1))>=0)) for k in N])
    return dict(entry=ec[:,1],dest=dest,eq=eq,lead=lead,more=more,iso=bool((ix[:-1,:,1]>.005).all()),margin=third,pairs=pairs)

def verdict(z):
    results={}
    for i,mode in enumerate(modes):
        a=calc(z[i]);groups={g:group(a,g) for g in G}; arms(mode,groups)
        for ref in ('C','B','blank'):results[mode,ref]=compare(mode,a,groups,ref)
    transfer={}
    for ref in ('C','B','blank'):
        r=results['stock',ref];s=results['off',ref]; each=(r['entry']>.005)&(s['entry']>.005); ne=int(each[1:].sum())
        match(f'both {ref} entry>.005 {ne}/8 '+select(each[1:],V[1:]),True)
        for i,k in enumerate(K):
            yes=each & r['lead'][:,i]&s['lead'][:,i];win=yes&r['more'][:,i]&s['more'][:,i];a,b=int(yes[1:].sum()),int(win[1:].sum())
            match(f'both {ref} {k} plurality and >third {a}/8 '+select(yes[1:],V[1:])+f' including entry part >half {b}/8 '+select(win[1:],V[1:]),True)
            if k=='L':
                transfer[ref]=b;match('strict isolation '+ref+' '+str(r['iso'] and s['iso'] and not b),True)
        if ref=='C':
            # Even at favorable bounds, how many verbs could meet all tests?
            possible=t.ones(9,dtype=t.bool)
            for run in [r,s]: possible&=(run['margin'][:,3,2]>0)&(run['pairs'][:,3,:,2].min(-1).values>0)
            print('Other L transfers not excluded by any single third or margin interval',select(possible[1:],V[1:]))
    lead=all(results[k,'C']['entry'][0]>.02 for k in modes[:2])
    tv=[origline('TV stock '+r+' 想 ') for r in 'CB']
    assert '的 rank 1 term=+0.012349 largest 的:' in tv[0] and '的 rank 4' in tv[1] and [x.split(':')[0] for x in tv[1].split('largest ')[1].split()[:4]]==['你','起','。','的']
    votes=[lead,all(results[k,'C']['dest'] for k in modes[:2]),all(results[k,r]['eq'] for k in modes[:2] for r in 'CB'),transfer['C']>=5]
    assert votes==[True,False,False,False];print('G1 registered point ranks as in replay.py plus Δe bar; G2 L; G3 ±3 pp; G4 ≥5/8')
    match(f'D172 REGISTERED {votes} {sum(votes)}/4 PARTIALLY SUPPORTED',True)
    # Additional falsification of an over-broad interpretation, not new tests or votes.
    print('Exploratory verifier sensitivity, no changes to rules. Does the average imply individual negative reversals?')
    for mi in [0,1]:
        a=calc(z[mi]); j=a['j'][...,0].mean((0,1));q=a['q'][...,0].mean((0,1));
        for ref in 'CB':
            def rev(js,qs):return (js>j[G[ref]].mean(0))&(qs<q[G[ref]].mean(0))
            print(modes[mi],ref,'reversal count per marker',[(k,int(rev(j[M.index(k)],q[M.index(k)]).sum())) for k in N])
            print('leave-one-out negatives',[(k,int(rev(j[[M.index(x) for x in N if x!=k]].mean(0),q[[M.index(x) for x in N if x!=k]].mean(0)).sum())) for k in N])
    print('Exact lines reconstructed from worker evidence in this stage',len(checked))
    print('Table, scorecard and index claims from matched output; C and B are fixed sets, not population estimates.')

if __name__=='__main__':
    start('scores.py');weights=make_weights();controlled(); z=cells();trios(z); verdict(z);finish()
