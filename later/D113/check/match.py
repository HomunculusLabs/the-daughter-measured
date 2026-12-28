"""Derive all D113 matched sets from stock weight features and the discovery table."""
import math,csv
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
from fractions import Fraction
import torch as t
study=Path('../20261227-burn-D113')
source=Path('../20261225-burn-D37-repl/fresh-pairs.tsv')
def tab(path):
    with path.open() as fp:return list(csv.DictReader(fp,delimiter='\t'))
def recover(m):
    old=tab(source);rows=[v['pair'] for v in old];orig=rows+['歲月']
    assert all(float(v['full'])>=.1 and int(v['reads'])>=200 for v in old)
    assert len(rows)==len(set(q[1] for q in rows))==48 and '月' not in {q[1] for q in rows}
    assert ' '.join(rows) in (study/'PREREG.md').read_text()
    print('D37-repl (S7) order and full selection n>=200 p>=0.10 intact; all',len(rows),'targets distinct,',len(set(q[0] for q in rows)),'cues; repeats',sum(a==b for a,b in rows))
    w=m.W
    # Recover each projection as a difference and take scalar Euclidean lengths.
    inp=w['input.word'].T;out=w['output.word'].T
    freq=(w['bias'][0]-w['bias'][0].min()).exp().round().int().tolist();assert sum(x-1 for x in freq)==57330
    feats={}
    for i,c in enumerate(m.vocab):
        if '\u4e00'<=c<='\u9fff':feats[c]=(freq[i],*(math.hypot(*x[i].tolist()) for x in (m.embed-inp,inp,m.unembed-out,out)))
    features=tab(study/'features.tsv');assert [r['char'] for r in features]==list(feats)
    for r in features:
        assert int(r['id'])==m.id[r['char']]
        assert max(abs(a-float(b)) for a,b in zip(feats[r['char']],list(r.values())[2:]))<1e-12
    limits=(1.50,1.25,1.25,1.25,1.25)
    allrows={};options={};primary={};rep={}
    forbidden={q[1] for q in orig}
    for i,(a,b) in enumerate(rows):
        if a!=b and (a not in rep or float(old[i]['full'])>float(old[rep[a]]['full'])):rep[a]=i
        for c,f in feats.items():
            if c==a or a+c in orig:continue
            ratios=[y/x for x,y in zip(feats[b],f)]
            tight=all(max(q,1/q)<=limit+1e-13 for q,limit in zip(ratios,limits))
            score=math.fsum(math.log(q,limit)**2 for q,limit in zip(ratios,limits))
            allrows[i,c]=(score,tight,ratios)
        options[i]=sorted([c for c in feats if (i,c) in allrows],key=lambda c:(allrows[i,c][0],m.id[c]))
    eligible={i:[c for c in cs if allrows[i,c][1]] for i,cs in options.items()}
    pool={i:[c for c in eligible[i] if c not in forbidden] for i in rep.values()}
    order=sorted(rep.values(),key=lambda i:(len(pool[i]),i));unused=set(feats)-forbidden
    for _ in range(4):
        for i in order:
            valid=[c for c in pool[i] if c in unused]
            if valid:
                primary.setdefault(i,[]).append(valid[0]);unused.remove(valid[0])
    panes={'primary':primary,'caliper':{i:x[:4] for i,x in eligible.items() if x},'nearest':{i:x[:4] for i,x in options.items()}}
    sets={};names=orig[:];edges=tab(study/'matches.tsv');e=0
    print('Nonself candidates',len(rep),'primary matched',len(primary),'unique alternatives',sum(map(len,primary.values())),'distribution',sorted(Counter(map(len,primary.values())).items()))
    print('Frequency factor 1.50 and component factors 1.25; order constrained-first as registered')
    for label,mp in panes.items():
        sets[label]={};maxima=[];support=0
        for i,targets in sorted(mp.items()):
            sets[label][i]=[];a,b=rows[i]
            for c in targets:
                q=a+c
                if q not in names:names.append(q)
                sets[label][i].append(names.index(q))
                r=edges[e];e+=1
                assert (r['panel'],int(r['row']),r['original'],r['control'])==(label,i,a+b,q)
                assert tuple(int(r[f]) for f in ('cueID','targetID','altID'))==(m.id[a],m.id[b],m.id[c])
                dist,inside,rat=allrows[i,c];support+=inside
                assert str(inside)==r['within'] and abs(float(r['distance2'])-dist)<1e-11
                assert all(abs(float(v)-x)<1e-12 for v,x in zip(list(r.values())[9:],rat))
                maxima.append([max(v,1/v) for v in rat])
        print(label,'sets',len(mp),'within calipers',f'{support}/{len(maxima)}','max factors',*[f'{max(x):.4f}' for x in zip(*maxima)])
    assert e==len(edges)
    frozen=tab(study/'frozen.tsv');assert [r['pair'] for r in frozen]==names
    for i,r in enumerate(frozen):
        a,b=names[i];assert int(r['row'])==i and [int(r['cueID']),int(r['targetID'])]==m.encode(names[i])
        assert r['role']==('original' if i<48 else 'anchor' if i==48 else 'alternative')
        assert r['self']==str(a==b) and r['primary_panel']==str(i in primary)
        for field in ('reads','full'):assert r['old_'+field]==(old[i][field] if i<48 else '')
    print('Reconstructed features.tsv',len(feats),'matches.tsv',e,'frozen.tsv',len(names),'including IDs, flags, old values and order')
    return names,sets

def exact(wins,k):
    # Unnormalized integer path counts. Assign one label at random to every
    # row; each possible assignment is equally likely even with unequal sizes.
    counts=Counter({0:1})
    for yes,size in wins:
        prev=counts;counts=Counter()
        for j,x in prev.items():
            counts[j]+=x*(size-yes);counts[j+1]+=x*yes
    assert sum(counts.values())==math.prod(n for a,n in wins)
    return Fraction(sum(x for j,x in counts.items() if j>=k),sum(counts.values()))

def simulate(sets,success,rng,label,raw):
    # Integer label-assignment tails with an exact <= cutoff; separately
    # evaluate the study's floating-point convolution to detect boundary ties.
    sizes=t.tensor(list(map(len,sets.values())),dtype=t.long);n=len(sizes);draws=4000
    rate=(success+1)/(int(sizes.sum())+2)
    print(label,'power simulation RNG 113114, smoothed baseline',f'{rate:.4f}','sets',n)
    for delta in (0,.2,.35):
        focal=(t.rand(draws,n,generator=rng,dtype=t.float64)<min(1,rate+delta)).long()
        ctrl=(t.rand(draws,n,4,generator=rng,dtype=t.float64)<rate)&(t.arange(4)<sizes[:,None])
        hits=ctrl.sum(-1);z=focal+hits;expected=focal.sum(-1)
        # Backward recurrence on the required successes, int64 path counts.
        lim=math.prod(k+1 for k in sizes.tolist());assert 40*lim<2**63
        arr=t.zeros(draws,n+1,dtype=t.long);arr[:,0]=1;flt=arr.double()
        for i,num in enumerate(sizes.tolist()):
            a=z[:,i:i+1];b=1+num-a;pr=a.double()/(num+1)
            arr=arr*b+t.roll(arr,1,1)*a;flt=flt*(1-pr)+t.roll(flt,1,1)*pr
        include=t.arange(n+1)>=expected[:,None]
        good=(focal.double().mean(-1)>(hits.double()/sizes).mean(-1))&(n>=20)
        passed=((arr*include).sum(1)*40<=lim)&good
        passed_fp=((flt*include).sum(1)<=.025)&good
        k=int(passed_fp.sum());sig=f'SIMULATED {label} absolute excess {delta:+.2f} rejections {k}/4000 {k/draws:.2%}'
        print(sig,'exact-integer check',int(passed.sum()),'boundary disagreements',int((passed!=passed_fp).sum()))
        assert sig in raw
        kexact=int(passed.sum())
        print(f'EXACT SIMULATED {label} absolute excess {delta:+.2f} rejections {kexact}/4000 {kexact/draws:.2%}')
        # Check the equality cases by a second method: explicitly enumerate which
        # member was called focal, removing deterministic sets before enumerating.
        from itertools import product
        for ix in (passed!=passed_fp).nonzero().flatten().tolist():
            pairs=list(zip(z[ix].tolist(),(sizes+1).tolist()))
            threshold=int(expected[ix]);pv=exact(pairs,threshold)
            active=[tuple(int(j<a) for j in range(b)) for a,b in pairs if 0<a<b]
            need=threshold-sum(a==b for a,b in pairs)
            den=math.prod(map(len,active));num=sum(sum(perm)>=need for perm in product(*active))
            assert pv==Fraction(num,den)==Fraction(1,40) and bool(passed[ix]) and not bool(passed_fp[ix])
            print(f'Boundary {label} {delta:+.2f} zero-based panel {ix} explicit assignments={num}/{den} exact={pv} fp={float((flt[ix]*include[ix]).sum()):.18g} focal_hits={threshold}')

def reference(sets,data,states,raw):
    rng=t.Generator().manual_seed(113114)
    chk=tab(study/'reference.tsv');count=0
    for read in ['bare','full']:
        for margin in (0,.1,.25):
            allowed,flips=states[read,margin]
            for panel,group in sets.items():
                for base in (['all','eligible'] if margin else ['all']):
                    use={}
                    for i,alts in group.items():
                        if base=='eligible':
                            if not allowed[i]:continue
                            alts=[q for q in alts if allowed[q]]
                        if alts:use[i]=alts
                    assert use
                    wins=sum(flips[i] for i in use);results=[(sum(flips[q] for q in alts),len(alts)) for alts in use.values()]
                    total=sum(a for a,b in results);num=sum(b for a,b in results)
                    paired=mean(Fraction(a,b) for a,b in results);rate=Fraction(wins,len(use))
                    r=chk[count];count+=1
                    assert (r['readout'],float(r['margin']),r['panel'],r['base'])==(read,margin,panel,base)
                    for f,x in zip(['sets','orig_n','orig_rate','paired_control_rate','alt_n','alt_total','delta'],[len(use),wins,rate,paired,total,num,rate-paired]):
                        assert abs(float(r[f])-float(x))<1e-12
                    if panel!='primary':
                        assert r['ref_p']=='';continue
                    p=exact([(a+int(flips[i]),b+1) for i,(a,b) in zip(use,results)],wins)
                    assert abs(float(p)-float(r['ref_p']))<1e-13
                    line=f'REF {read} margin={margin:.2f} primary {base} original {wins}/{len(use)} {float(rate):.2%} control paired {float(paired):.2%} pooled {total}/{num} diff={float(rate-paired)*100:+.2f}pp p={float(p):.6f}'
                    print(line,'exact',p);assert line in raw
                    if margin==.1 and base=='all':
                        print('Registered 0.025 cutoff and minimum 20 sets, positive paired excess:',len(use)>=20 and p<=Fraction(1,40) and rate>paired)
                        intact=data['bintact' if read=='bare' else 'fintact'].tolist()
                        a=mean(intact[i] for i in use);b=mean(mean(intact[j] for j in jj) for jj in use.values())
                        note=f'Mean conditional probability original vs paired alternatives {read} {a:.4%} {b:.4%}'
                        print(note);assert note in raw
                        simulate(use,total,rng,read,raw)
    assert count==len(chk);print('All reference.tsv rows and exact matching confirmed',count)
