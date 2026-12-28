"""Independent artifact, stock witness and statistical checks. Read-only on the worker tree."""
import sys
sys.dont_write_bytecode=True
from replay import t, src, old, pre, raw, sizes, log, guards, setup, sha, policy
import math, json, re, csv, ast
from pathlib import Path
from bisect import bisect_left

brief=(src/'brief.md').read_text(); index=(src/'index_line.txt').read_text()
search=json.loads((src/'search.json').read_text())

def source_audit():
    assert sha(src/'output.txt')=='13d54c167a1e7814d81bfde78246be8ce9a6182bf999a9ba1df03a0585d8d7d0'
    assert sha(src/'brief.md')=='9d954e8955be66a509381bf8a82098408f4baf2ed495ebbf5cd851d076ee62d0'
    assert sha(src/'index_line.txt')=='384f1a4d48f99cbd6856b99aa7232d6e8930902bc26956d5b508fad0a29f2f9c'
    fs=['analyze.py','reader.py','optimize.py','sampling.py','summary.py','display.py','poem.txt','witness.tsv','incidental-7.tsv','incidental-8.tsv']+[f'arm{i}.pt' for i in range(1,9)]
    for f in [src/n for n in fs]+[old/'output.txt',old/'fresh_trace.pt']:
        assert sha(f) in raw, f
    log('source and archived digest checks',len(fs)+2,'PASS')
    for f in ['brief.md','index_line.txt','output.txt','RUN.md','support.tsv','prior.json','search.json','followups.json']:
        log('D159',f,'sha256',sha(src/f))
    assert raw.count(pre)==9
    dates=['PREREG.md','analyze.py','prior.json','optimize.py','search.json','arm1.pt','arm2.pt','arm3.pt','arm4.pt','arm5.pt','arm6.pt','arm7.pt','arm8.pt','poem.txt','output.txt','brief.md']
    stamps=[(src/p).stat().st_mtime_ns for p in dates]
    assert stamps==sorted(stamps)
    log('registration mtime precedes analysis, premise, search record and all traces; same hash',raw.count(pre),'times. Chronology consistent; filesystem is not proof of history.')
    assert all(a in brief for a in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions']) and len(index.splitlines())==1
    # Do not split thousands and exponents into easier substrings. Section-level
    # association with output is supplemented below with model-derived values.
    for label,txt in [('brief.md',brief),('index_line.txt',index)]:
        nums=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?',txt)
        lines={v:next((i for i,line in enumerate(raw.splitlines(),1) if v in line),None) for v in nums}
        missing={s for s in nums if not lines[s]}
        log(label,'numeric occurrences',len(nums),'unique',len(lines),'missing',sorted(missing),'values',', '.join(lines))
        assert not missing
        for seq in re.findall(r'`(~[^`\n]*貓)`',txt): assert seq in raw
    assert search['pre']==pre and search['text'] in brief and search['parts']==[0,0,0,search['exact']]
    follow=json.loads((src/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'title','goal'} and 'top-139' in follow[0]['goal']
    assert search['text'].count('曾')>=2 and search['text'].count('穿')>=2
    log('followups.json',len(follow),'question; repeated 曾 and 穿 in path; fixed-prefix copy cannot improve the rank of a token absent from copy support (common denominator).')
    states=1+200+200**2+(79-2)*48*32; edits=24*512
    log('registered search capacities: tree+beam',states,'extra 的',states-48*32,'refinement',edits,'candidates, 400000 scored-prefix tokens; D159 reports',304529)
    assert all(s in raw for s in [f'states {states} trial 的 states {states-48*32}', f'refinement rounds 24 candidates {edits} token cost 304529'])

def rows(f):
    with (src/f).open() as h: return list(csv.DictReader(h,delimiter='\t'))

def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=2.e-11,abs_tol=0.),(x,y)

def score(m,seq):
    # Python sorting with exact tie rule, no kthvalue/top-k cutoff; stable path
    # products use per-draw conditional probability under the unmodified shortlist.
    assert seq[0]=='~' and seq[-1]=='貓' and '貓' not in seq[:-1] and '＊' not in seq and 1<len(seq)<=81
    ids=[m.id[c] for c in seq]; info=[]
    for j,w in enumerate(ids[1:],1):
        scores=m.forward(t.tensor([ids[:j]]))[0,-1].tolist(); target=scores[w]
        legal=sorted(scores[:1]+scores[2:]); rank=len(legal)-bisect_left(legal,target)
        info.append((rank,legal.count(target),target,legal))
    ranks=[a[0] for a in info]; k=max(ranks)
    def probabilities(size):
        result=[]
        for r,_,x,a in info:
            if r>size: result.append(0.); continue
            end=a[-size-1]; result.append(1/math.fsum(math.exp((u-x)/.85) for u in a[-size:] if u>end))
        return result
    probs={size:probabilities(size) for size in {k,k-1,200}}
    fails=[i for i,p in enumerate(probs[k-1],1) if p==0]
    assert fails==[j for j,r in enumerate(ranks,1) if r==k]
    return ranks,k,probs,info,fails

def record(m,seq,label):
    r,k,p,data,fails=score(m,seq)
    log('stock',label,repr(seq),'draws',len(r),'ranks',r,'ancestor max',max(r[:-1]),'k',k,'k-1',k-1,'fails at',fails,'P(k)',f'{math.prod(p[k]):.12g}','P(200)',f'{math.prod(p[200]):.12g}','max ties',max(z[1] for z in data))
    return r,k,p,data

def old_cases(m):
    trace=t.load(old/'fresh_trace.pt',weights_only=True,map_location='cpu'); assert trace['tokens']=='貓幸'
    prev=(old/'output.txt').read_text(); ids=trace['ids'].long()
    eligible=ids[:,:-1].ne(m.id['貓']).int().cumprod(1).bool()
    assert t.equal(eligible,trace['at_risk'][:,:,0]); loc=t.nonzero(eligible & (trace['allowed_rank'][:,:,0]<=200))
    ks=[]
    for i,j in loc.tolist():
        seed=trace['first_seed']+i; s=m.generate('~',n=80,seed=seed,temperature=.85)
        assert m.decode(ids[i].tolist())==s and s[j+1]!='貓'
        seq=s[:j+1]+'貓'; r,k,p,data=record(m,seq,f'D52-repl.cut1 {seed} wrote {s[j+1]}')
        assert f'seed {seed} path worst {k} before final {max(r[:-1])} ranks {r}' in prev
        assert f'seed {seed} draw {j+1} prefix {s[:j+1]!r}' in prev and f'prior-{seed} {seq!r} draws {j+1} ranks {r}' in raw
        ks.append(k)
    assert len(ks)==5 and min(ks)==191 and json.loads((src/'prior.json').read_text())=={'pre':pre,'ks':ks}
    log('D52-repl.cut1 at risk',int(eligible.sum()),'archived positives and stock replay 5/5; worst ranks',ks,'best',min(ks),'actual cats there 0')
    assert m.generate('~',n=80,temperature=.85,seed=20261227)+'\n'==(src/'poem.txt').read_text()
    log('poem.txt 20261227 stock exact')

def witness(m):
    for label in ['short-tree','beam','final-search']:
        seq,ranks=re.search('STOCK prefix-by-prefix '+label+r" '([^']+)' draws \d+ ranks (\[[^\]]+\])",raw).groups()
        r,k,p,data=record(m,seq,label); assert r==ast.literal_eval(ranks)
        if label=='beam': assert seq in brief and str(r) in brief
        for width in {k,200}:
            assert f'path {label} top {width} product {math.prod(p[width]):.12g}' in raw
        if label!='final-search': continue
        assert (seq,k,r)==(search['text'],search['k'],search['ranks'])
        for width in [k,200]: close(math.prod(p[width]),search['prob'][str(width)])
        table=rows('witness.tsv'); assert len(r)==len(table)==43; prod=1.
        for i,row in enumerate(table):
            z=data[i]; prod*=p[k][i]
            assert int(row['draw'])==i+1 and ast.literal_eval(row['prefix'])==seq[:i+1] and ast.literal_eval(row['next'])==seq[i+1]
            assert int(row['rank_ge'])==r[i] and int(row['ties_including_this'])==z[1]
            close(row['q_at_k'],p[k][i]);close(row['q_at_200'],p[200][i]);close(row['prob_path_to_here_at_k'],prod);close(row['log_gap_to_kplus1'],z[2]-z[3][-k-1])
        log('witness.tsv all fields',len(table),'of',len(table),'verified. k',k,'final gap',data[-1][2]-data[-1][3][-k-1],'P',f'{prod:.6g}','S <=160',k<=160,'<=40',k<=40)

def support(m,fresh):
    for num in [7,8]:
        a=t.load(src/f'arm{num}.pt',weights_only=True,map_location='cpu'); ids=a['ids']; trace=fresh[num]
        def keys(mode):
            plain=(a['rank']<191) if mode=='incidental' else trace['q']>0
            result=[(i,j,False) for i,j in plain.nonzero().tolist()]
            if num==8:
                possible=(a['brank']<191) if mode=='incidental' else trace['qd']>0
                result.extend((i,j,True) for i,j in (possible & (trace['pd']>0)).nonzero().tolist())
            return result
        def seq_at(i,j,br): return m.decode(ids[i,:j+1].tolist())+('的' if br else '')+'貓'
        for row,(i,j,br) in zip(rows(f'incidental-{num}.tsv'),keys('incidental'),strict=True):
            seq=seq_at(i,j,br); r,k,p,data=record(m,seq,f'incidental-{num} row {i} branch {br}')
            assert (int(row['row0']),ast.literal_eval(row['branch']),ast.literal_eval(row['text']))==(i,br,seq)
            assert [int(row[c]) for c in ('ancestral_max','cat_rank','whole_k')]==[max(r[:-1]),r[-1],k]
            assert ast.literal_eval(row['stock_ranks_in_order'])==r
            if num==8 and not br: assert seq in brief and str(r) in brief
        if num!=8: continue
        supp=keys('support'); seen=set()
        for row,(i,j,br) in zip(rows('support.tsv'),supp,strict=True):
            seq=seq_at(i,j,br); r,k,p,data,_=score(m,seq); seen.add((i,seq))
            assert k<=200 and int(row['whole_k'])==k and int(row['cat_rank'])==r[-1]
            assert (int(row['row0']),int(row['draw1']),row['kind'],ast.literal_eval(row['stock_path']))==(i,j+1+br,'的-lookahead' if br else 'plain',seq)
            close(row['qcat'],p[200][-1]); close(row['qcat'],trace['qd' if br else 'q'][i,j])
            if br: close(row['qde_if_branch'],p[200][-2]); close(row['qde_if_branch'],trace['pd'][i,j])
            else: assert row['qde_if_branch']=='-'
        log('support.tsv fully checked',len(supp),'entries',len(seen),'distinct row-path pairs. Plain opportunities counted again as branches in ledger only.')

def se(x): return float(x.std()/len(x)**.5)
def summary(fresh):
    # Independent summation by landing position: for every j with prefix ending
    # in 的, first remove that draw's observed term; plug the priced branch into
    # its landing column instead. The fixed constant covers through 3 + 的→4.
    a=fresh[8]; q=a['q']; fixed=fresh['early']; ids=t.load(src/'arm8.pt',weights_only=True)['ids']
    s=(-q).log1p().cumsum(1).exp(); s=t.nn.functional.pad(s[:,:-1],(1,0),value=1.)
    assert float((1-(s*q).sum(1)-(1-q).prod(1)).abs().max())<1e-12
    de=(ids[:,:-1]==DE); other=(q*s).masked_fill(de,0.); other[:,:3]=0
    by_pos=other.clone(); by_pos[:,3]+=fixed
    by_pos[:,4:]+=s[:,3:-1]*a['pd'][:,3:]*a['qd'][:,3:]
    main=by_pos.sum(1); tail=main-fixed
    log('top-200 貓 positive histories plain',int(a['total'].count_nonzero()),'visits',int(q.count_nonzero()),'after 的',int(q[de].count_nonzero()),'beyond exact',int(tail.count_nonzero()),'largest MC share',f'{tail.max()/tail.sum():.1%}','including exact in denominator',f'{tail.max()/main.sum():.4%}','mass ESS',f'{tail.sum()**2/tail.square().sum():.2f}')
    log('plain SE / integrated SE',f"{se(a['total'])/se(main):.5g}",'first 20 draws share',f'{by_pos[:,:20].sum()/main.sum():.1%}','non-的 contributors',int(other.any(1).sum()),'one-sided 95% proposal frequency upper',f'{-math.expm1(math.log(.05)/len(main)):.9g}')
    assert int(other.count_nonzero())==0 and int(tail.count_nonzero())==39
    X={i:fresh[i]['total'] for i in range(1,9)}; X[9]=main
    def control(i):
        weighted=X[i]; hit=X[i+2]; bad=fresh[i]['q'].sum(1)
        def comp(x):
            err=math.hypot(se(x),se(hit)); return err,abs(float(x.mean()-hit.mean()))/err
        err,z=comp(weighted); _,zb=comp(bad)
        log('月',('full' if i==1 else 'top-200'),'weighted',f'{weighted.mean():.2%}','direct',f'{hit.mean():.2%}','N',len(hit),'omit survival',f'{bad.mean():.2%}','SE',f'{err:.6f}','abs z',f'{z:.3f}','planted error z',f'{zb:.3f}')
        return err<=.02 and z<=3 and zb>5
    assert control(1) and control(2)
    quant=lambda x:t.quantile(x,t.tensor([.025,.975],dtype=t.double)).tolist()
    gen=t.Generator().manual_seed(1592999); B={}
    log('whole-trajectory 2000 bootstrap resamples, 95% intervals seed 1592999')
    for num in range(1,9):
        x=X[num]; indices=[num,9] if num==8 else [num]
        for j in indices: B[j]=[]
        for _ in range(20):
            sel=t.randint(high=len(x),size=(100,len(x)),generator=gen)
            for j in indices: B[j].append(X[j][sel].mean(1))
        for j in indices:
            B[j]=t.cat(B[j]); lo,hi=quant(B[j]); u=X[j]
            log('arm',j if j!=9 else '8 integrated','N',len(x),'mean',f'{u.mean():.10g}','SE',f'{se(u):.6g}','95%',f'[{lo:.6g}, {hi:.6g}]')
            assert f'mean {u.mean():.10g} SE {se(u):.6g} 95% [{lo:.6g}, {hi:.6g}]' in raw
            if j>=5:
                digits=0 if j<8 else 1
                point,low,high=[f'{v*1e9:,.{digits}f}' for v in [float(u.mean()),lo,hi]]
                disp=f'{point} [{low}, {high}]'
                log('per billion arm',j,disp)
                # In the plain-estimator sentence the units are inline (not in the header).
                printed=f'{point} per billion [{low}, {high}]' if j==8 else disp
                assert printed in brief and disp in raw, (j,printed)
    ratios={}; means={}
    for i,j,places,name in [(6,5,2,'幸'),(9,7,4,'貓')]:
        means[i]=float(X[i].mean()/X[j].mean()); ratios[i]=B[i]/B[j]
        a,b,c=[f'{v:.{places}%}' for v in [means[i],*quant(ratios[i])]]; text=f'{a} [{b}, {c}]'
        log(name,'retained',text); assert text in brief and text in raw and a in index
    d=ratios[6]-ratios[9]; v=means[6]-means[9]; lo,hi=quant(100*d)
    delta=f'{100*v:.6g} percentage points [{lo:.6g}, {hi:.6g}]'
    log('幸 minus 貓 retention',delta); assert delta in brief
    assert quant(ratios[9])[1]<.01 and lo>0
    log('both R tests SUPPORTED by registered rule: 貓 under 1%, 幸 larger. The empirical bootstrap is not a bound on missing routes.')

@t.inference_mode()
def main():
    global DE
    log('Audit 2026-12-27: initial verifier line-match stopped at the plain 16.9 per billion [0.0, 37.4] sentence (inline units). Formatting check corrected, no statistic or rule changed; complete checks follow.')
    m=setup(); DE=m.id['的']; source_audit(); old_cases(m); witness(m)
    assert sha('replay.pt') in Path('output.txt').read_text()
    fresh=t.load('replay.pt',weights_only=True,map_location='cpu'); support(m,fresh); summary(fresh)
    guards('D159-v audit end'); log('independent audit checks completed')

if __name__=='__main__': main()
