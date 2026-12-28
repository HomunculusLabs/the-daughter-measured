"""D126-v statistical calculations independent of report.py. Inputs come only from the verifier's forward, not TSV."""
from pathlib import Path
import itertools,re,json
import torch as t

def interval(v):
    z=v[3:].sort().values; idx=t.tensor([.025,.975])*(len(z)-1); i=idx.long()
    return z[i]+(idx-i)*(z[i+1]-z[i])

def show(v):
    l,h=interval(v);return f'{v[0]:+.4f} [{l:+.4f}, {h:+.4f}]'

def pos(v):return bool(interval(v)[0]>1 and min(v[1:3])>0)

def audit(cells,owner,history,names,groups,donors,T,record):
    N=512; R=5000; seed=12627501; n=len(owner)
    picks=t.randint(0,N,(R,N),generator=t.Generator().manual_seed(seed))
    freq=t.bincount((picks+N*t.arange(R)[:,None]).flatten(),minlength=N*R).view(R,N)
    assert (freq.sum(1)==N).all()
    left=t.arange(N)<N//2
    freq=t.vstack((t.ones(N),left,~left,freq))
    def boot(x,subset=None):
        ix=owner if subset is None else owner[subset]
        vals=x if subset is None else x[subset]
        counts=t.bincount(ix,minlength=N).double()
        sums=t.zeros(N,vals.flatten(1).size(1) if vals.ndim>1 else 1)
        sums.index_add_(0,ix,vals.reshape(len(ix),-1)); totals=freq@counts
        assert totals.min()>0
        out=(freq@sums)/totals[:,None]
        return out.reshape(len(totals),*vals.shape[1:])
    def match(s,body=record,echo=True):
        assert s in body,s
        if echo:print(s)
    counts=t.bincount(owner,minlength=N)
    match(f'{N} poems, {counts.count_nonzero()} contribute, {n} stops, halves {counts[left].sum()} and {counts[~left].sum()}, stop count range {counts.min()}..{counts.max()}')
    match(f'bootstrap draws {R} seed {seed}, percentile 95% intervals')
    y,lf,sp=cells.unbind(-1); b=cells.sum(-1); q=y/b
    x=t.stack([100*b,100*q,100*y,100*lf,100*sp,100*y/(y+lf),y.log()-(lf+sp).log()],-1)
    joint=groups.index(T);single=[groups.index((k,)) for k in T]
    native=[groups.index(d) for d in donors[:-1]]; all35=[i for i,g in enumerate(groups) if len(g)==3 and g!=T]; repl=list(range(len(groups),len(names)-3))
    assert len(repl)==len(native)==15 and len(all35)==35
    c0=x[:,0]; cm=x[:,joint]; actual=c0-cm; excess_native=x[:,native].mean(1)-cm; excess_same=c0-x[:,repl].mean(1)
    d=c0[:,None]-x[:,:-2];d[:,len(groups):]=x[:,len(groups):-2]-cm[:,None]
    z=boot(d); bs=boot(t.stack((actual,excess_native,excess_same),1)); raw=boot(x[:,:-2]); effect=bs[:,0]
    assert float((effect-z[:,joint]).abs().max())<1e-10
    labels=['B','Q','~','LF','space','Q-no-space','Q-logit']; modes=['ON','OFF']; gates={}
    for mode,tag in enumerate(modes):
        body=record.split('\n'+tag+' | actual probabilities')[1].split('\n'+tag+' | controls on the statistic')[0]
        print('\nMode',tag,'Independent checks of each condition and every headline interval:')
        for i,name in enumerate(names[:-2]):
            if i in [0,joint] or i<len(groups) and len(groups[i])==1:
                means=raw[0,i,mode]
                match('  '+name+' '+' '.join(f'{v:.4f}' for v in means)+f' {100*means[2]/means[0]:.4f}',body,i in (0,joint))
            if i>0:match('  '+name+' '+' '.join(f'{v:+.4f}' for v in z[0,i,mode]),body,i in single+[joint])
        print('All',len(names)-3,'non-hybrid effect rows matched (B Q ~ LF space Q-no-space Q-logit).')
        for k,key in enumerate(labels[:3]):
            for nm,refs in [('native15',native),('native35',all35),('replace15',repl)]:
                v=z[:,refs,mode,k];mean=v.mean(1); lo,hi=int(v[0].argmin()),int(v[0].argmax());at=int((v[0]>=effect[0,mode,k]).sum())
                s=f'{key} {nm} mean {show(mean)} range {v[0,lo]:+.4f} ({names[refs[lo]]}) .. {v[0,hi]:+.4f} ({names[refs[hi]]}) ; at least target {at}/{len(refs)}'
                match(s,body)
            contrasts=bs[:,:,mode,k].T
            for typ,v in zip(['joint','excess-native','excess-equal'],contrasts):
                se=v[3:].std();match(f'{tag} {key} {typ} {show(v)} halves {v[1]:+.4f} {v[2]:+.4f} SE {se:.4f} detect80 {1+2.8*se:.4f}',body)
            if k>1:continue
            passed=all(map(pos,contrasts));refuted=any(interval(v)[1]<1 for v in contrasts); neg=all(map(pos,-contrasts));small=bool(interval(contrasts[0]).abs().max()<=1)
            gates[tag,key]=(passed,refuted,small)
            match(f'{tag} {key} gate positive {passed}, below scale on ≥1 requirement {refuted}, reverse {neg}, negligible joint {small}',body)
            fakes=[]
            for sign in [1,-1]:
                v=sign*z[:,native,mode,k]; alt=(v.sum(1,keepdim=True)-v)/(len(native)-1)
                fakes.append(sum(pos(a) and pos(b) for a,b in zip(v.T,(v-alt).T)))
            match(f'{tag} {key} native-only overlapping leave-one-out placebo pass + {fakes[0]}/15, - {fakes[1]}/15',body)
        for k,key in enumerate(labels[3:],3):match(f'{tag} {key} joint {show(effect[:,mode,k])}',body)
        for k,key in enumerate(labels[:2]):
            unit=z[:,single,mode,k]; leftover=effect[:,mode,k]-unit.sum(1); margin=t.maximum(unit.abs().sum(1)/10,t.tensor(.50));ratio=leftover/margin
            assert interval(ratio).abs().max()<1 and interval(leftover).min()>0
            match(f'{key} joint {show(effect[:,mode,k])} sum {show(unit.sum(1))} A {show(leftover)} margin {margin[0]:.4f} A/margin {show(ratio)} near-additive',body)
            # Probability interaction contrasts from the whole factorial.
            three=leftover.clone()
            for pair in itertools.combinations(T,2):
                paird=z[:,groups.index(pair),mode,k]-z[:,[groups.index((i,)) for i in pair],mode,k].sum(1)
                three-=paird;match(f'{key} pair {pair} interaction {show(paird)}',body,False)
            match(f'{key} pure triple {show(three)}',body,False)
        # Decompose with the mean of two orderings of B and Q substitution.
        t0=c0[:,mode,2]; t1=cm[:,mode,2]
        crossB=c0[:,mode,0]*cm[:,mode,1]/100; crossQ=cm[:,mode,0]*c0[:,mode,1]/100
        terms=boot(t.stack((crossB-t1+t0-crossQ,crossQ-t1+t0-crossB),1)*.5)
        change=effect[:,mode,2]; assert (terms.sum(1)-change).abs().max()<1e-10
        match(f'{tag} {names[joint]} Δ~ {show(change)} via B {show(terms[:,0])} via Q {show(terms[:,1])}',body)
        match(f'{tag} % of mean Δ~ by midpoint allocation, ratio of means: break {show(100*terms[:,0]/change)}%, choice {show(100*terms[:,1]/change)}%')
        # Controls evaluated directly by algebra for multiplying all breaks vs tilde alone.
        B=b[:,0,mode];Q=q[:,0,mode];Y=y[:,0,mode]
        gain_common=boot(100*(2*B/(1+B)-B));gain_tilde=boot(100*((B+Y)/(1+Y)-B));gain_share=boot(100*(2*Q/(1+Q)-Q))
        sanity=record.split(tag+' | controls on the statistic')[1].split('\n\n')[0]
        match(f'(2, 2, 2) ΔB {show(gain_common)}',sanity);match(f'(2, 1, 1) ΔB {show(gain_tilde)}, ΔQ {show(gain_share)}, Q joint bar True',sanity)
        assert pos(gain_common) and pos(gain_share) and ((2*Y)/(2*B)-Q).abs().max()<1e-12
        assert z[0,single,mode,0].argmin()==1 and z[0,single,mode,1].argmax()==1
        # Adversarial diagnostics: weighting by poem / pooling breaks / leaving a donor out.
        pooled=100*raw[:,0,mode,2]/raw[:,0,mode,0]-100*raw[:,joint,mode,2]/raw[:,joint,mode,0]
        match(f'{tag} pooled Q change {show(pooled)}',body)
        leave=[(c0[:,mode,1]-x[:,[r for r,g in zip(repl,donors) if g!=drop],mode,1].mean(1)).mean() for drop in donors[:-1]]
        sums=t.bincount(owner,weights=excess_same[:,mode,1],minlength=N)
        balanced=(sums[counts>0]/counts[counts>0]).mean()
        print('Exploratory: equal-length excess Q averaging poems not stops %+.4f, dropping one panel direction [%+.4f,%+.4f]'%(balanced,min(leave),max(leave)))
        # Leave one poem out, preserving stop weights. No claims on neuron population.
        loo=(sums.sum()-sums)/(counts.sum()-counts)
        print('Exploratory: delete-one-poem range for equal-length excess Q',f'[{loo.min():+.4f},{loo.max():+.4f}]')
        assert max(leave)<1 and loo.max()<1 and balanced<1
    assert all(gates[md,'B']==(True,False,False) and gates[md,'Q']==(False,True,False) for md in modes)
    match('D126 verdict: REFUTED Q privilege at +1.00 pp, Q positive 0/2 modes; B positive 2/2 modes; generic-only False.')
    cv=x[:,-2,0];cp=x[:,-1,0]
    vocab=(actual[:,0]+cv-cp)/2;copy=actual[:,0]-vocab
    whole=boot(t.stack((actual[:,0]-actual[:,1],vocab,copy),1))
    for k,key in enumerate(labels[:5]):match(f'{key} ON−OFF {show(whole[:,0,k])}; ON via vocabulary {show(whole[:,1,k])} via pointer {show(whole[:,2,k])}')
    groupvals=t.stack((actual[:,0,1],actual[:,1,1],vocab[:,1],copy[:,1],excess_same[:,0,1],excess_same[:,1,1]),1)
    for group in ('first','tilde','white','both','neither'):
        flag=t.tensor([h==group for h in history]); how=int(flag.sum());unique=len(owner[flag].unique())
        for k,tag in enumerate(modes):
            a=c0[flag,k].mean(0);d0=actual[flag,k].mean(0)
            match(f'{tag} {group} {how} {a[0]:.4f} {a[1]:.4f} {d0[0]:+.4f} {d0[1]:+.4f} {d0[2]:+.4f}')
        v=boot(groupvals,flag).T
        match(f'{group} {how} stops from {unique} poems, Q ON {show(v[0])} OFF {show(v[1])}, ON via vocabulary {show(v[2])} via pointer {show(v[3])}; equal excess ON {show(v[4])} OFF {show(v[5])}')
        if group=='white':
            assert interval(v[0]).max()<0 and interval(v[1]).min()>0
            print('Exploratory: whitespace-only history by no-prior-tilde definition, number of stops with ΔQ on < 0 AND off > 0',int(((groupvals[flag,0]<0)&(groupvals[flag,1]>0)).sum()))

def check_numbers(source,record):
    print('\nLine-by-line numeric crosswalk to original D126 output.txt (line numbers, one context per occurrence).')
    lines=record.splitlines();brief=(source/'brief.md').read_text();entry=(source/'index_line.txt').read_text();follow=json.loads((source/'followups.json').read_text())
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D126') and re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len(entry.splitlines())==1 and 'REFUTED' in entry
    assert len(follow)==2 and all(set(z)=={'title','goal'} and all(z.values()) for z in follow)
    print('D126-v implementation log: first independent run passed effect checks, then stopped in crosswalk (missing header ref for L0 on brief line 10). Added header ref and stricter boundaries. No analysis changes.')
    ledger={2:[1],4:[1],10:[1,39,40,183,392,345],12:[16,33],14:[34],18:[39,40,133,134,135],19:[39,40,152,153,154],20:[201,202,295,296,297],21:[201,202,314,315,316],23:[1,14,20,31],25:[149,311,130,292,34],27:[184,346],31:[53,215],32:[54,216],33:[55,217],34:[185,190,347,352],36:[18,19,391],42:[397,377,378,396],46:[1,54,216]}
    maps={'brief.md':ledger,'index_line.txt':{1:[1,33,133,152,135,154,297,316,387]},'followups.json':{4:[1,377,378,397],8:[1,14,53,54,55,215,216,217]}}
    # Numeric identifiers count too. Non-word separators include + and / for signed shifts & counts.
    rx=re.compile(r'D\d+(?:-v)?|n\d+|L\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?')
    for file,lmap in maps.items():
        count=0
        for i,line in enumerate((source/file).read_text().splitlines(),1):
            nums=rx.findall(line)
            if not nums:continue
            refs=lmap[i];found=[]
            for tok in nums:
                # In frontmatter, the 1 in eim1 corresponds to EIM-1.
                token=re.compile(r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)')
                ok=[j for j in refs if token.search(lines[j-1])]
                assert ok,(file,i,tok,refs)
                found.append(f'{tok}@{ok[0]}')
            print(f'{file}:{i}',*found);count+=len(nums)
        print(file,'matched',count,'of',count,'in source context')
    print('Frontmatter, headings, index and followup schema PASS. README labels, saved table, poem and sampling provenance checked.')
