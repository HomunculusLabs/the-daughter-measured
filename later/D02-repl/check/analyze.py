"""D02-repl-v. Stock batched causal replay, bespoke branch-mask forward, independent counts.
Run from this directory with the campaign's dpy analyze.py. No worker code imports.
"""
import sys
sys.dont_write_bytecode = True
import csv, hashlib, json, os, re, traceback, time
from datetime import datetime
from pathlib import Path
from collections import Counter
from itertools import groupby
from operator import itemgetter

here = Path.cwd()
assert here == Path(__file__).resolve().parent and here.name == '20261225-burn-D02-repl-v' and __debug__
src = here.with_name('20261225-burn-D02-repl')
old = here.with_name('20261224-wave1-D02')
root = Path('~/Projects/daughter-eim1')
w = root/'weights/daughter-eim1'
weight = w/'model.safetensors'
text = (src/'output.txt').read_text()
lines = text.splitlines()
started = time.monotonic()
log = (here/'output.txt').open('w', encoding='utf8')

def say(*args):
    print(*args, file=log, flush=True)
    print(*args, flush=True)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_table(p):
    with p.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def expect(phrase):
    assert phrase in text, repr(phrase)

def snapshot():
    return {p:digest(p) for p in [weight,w/'config.json',root/'daughter.py',here/'PREREG.md',here/'analyze.py',old/'census.tsv',old/'output.txt',old/'analyze.py',old/'PREREG.md',*sorted(p for p in src.iterdir() if p.is_file())]}

def trace_receipts():
    say('D02-repl-v audit of', src.name, 'at', datetime.now().astimezone().isoformat())
    pins={here/'PREREG.md':'a046fcf9a5ec51fdc80b529137de645d67369dc287863aa2510da5b1c0132dc1',
          weight:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
          src/'PREREG.md':'a53e3e7e71fa6d86b7bc840e3bb16b100c0ae5b816a0139db9d6aa7fdc54a71a',
          src/'brief.md':'8ce6857b7908be9c1d917228d1ac425154ef79fac849c38809a692da52597ee1',
          src/'output.txt':'e27c4c3e72522be7cfe5c796428fe65b22ea88f8719fb06cf40a0c425c861ef5',
          src/'index_line.txt':'4457811c008e9818325027d810574d53e37032042a15c9643ebfaf6ae459364c'}
    for p,h in pins.items(): assert before[p]==h, p
    for p in [here/'PREREG.md',here/'analyze.py',weight,src/'PREREG.md',src/'stream.py',src/'measure.py',src/'analyze.py',src/'output.txt',src/'brief.md',src/'index_line.txt',old/'census.tsv',root/'daughter.py',w/'config.json',src/'poem.txt']:
        say('PRE',p.parent.name+'/'+p.name,datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),before[p])
    for p in [weight,src/'PREREG.md']:
        assert before[p] in text and text.count(before[p])==2
        for mark in ['PRE','POST']:
            assert any(a.startswith(mark+' ') and before[p] in a for a in lines)
    for p in [old/'census.tsv',root/'daughter.py',w/'config.json',src/'poem.txt',src/'stream.py',src/'analyze.py',src/'measure.py']:
        assert text.count(before[p])==1
    assert all((src/'PREREG.md').stat().st_mtime < (src/p).stat().st_mtime < (src/'output.txt').stat().st_mtime for p in ['analyze.py','stream.py','measure.py'])
    assert (src/'output.txt').stat().st_mtime < (src/'brief.md').stat().st_mtime
    assert lines[-1]=='D02-repl VERDICT REPLICATED'
    expect('PHASE 1 ANCHOR PASS exact checks=9/9 failed=[]')
    expect('CALIBRATION PASS boundary C crossC=[True, True, True]')
    assert text.index('PHASE 1 ANCHOR PASS')<text.index('PHASE 2')<text.index('Generate A')
    assert re.findall('^## (.*)$',(src/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
    assert (src/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    # Link claims locally rather than grepping miscellaneous numbers in a file hash.
    refs={2:[1],4:[1],8:[1,55,70,98,114,144],10:[10],12:[10,14,15,18,19,29,32,43,45,46,48],
          14:[52,53,67,68,95,96,144],18:[52,55,57],19:[67,70,72],20:[95,98,100],
          22:[10,101,102],24:[10,110,111,112,113,114],26:[82,84,94,118,120,130,132],
          28:[116,117,139,140,141,142],34:[1,10],38:[80,108]}
    number=re.compile(r'\d+(?:\.\d+)?(?:/\d+)?%?')
    for name,links in [('brief.md',refs),('index_line.txt',{1:[1,45,55,70,98,114,136,140,142,144]})]:
        paragraphs=(src/name).read_text().splitlines()
        if name=='index_line.txt': assert len(paragraphs)==1
        n=0
        for i,row in enumerate(paragraphs,1):
            nums=number.findall(row)
            if not nums: continue
            citations=links[i]
            evidence=' '.join(lines[k-1] for k in citations)
            missing=[token for token in nums if token not in evidence]
            say(f'{name}:{i} => source output lines {citations}:', ' '.join(nums), 'missing=',missing)
            assert not missing
            n+=len(nums)
        say(f'{name} scoped numeric tokens {n}/{n}')
    say('D02 sources checked: original output lines 10-19, 31-37, 70-71, 78-85, 100-108, 131, 229-247; original analyze.py 116-169, 353-380, 535-573.')
    say('Registration -> replica source: fixed measure.py 26-79; gates/anchor analyze.py 37-138,221-258; generation and grids stream.py 108-185; threshold and transfer measure.py 145-222; controls and verdict analyze.py 141-218.')
    say('Firing >0.10 sample peak; n>=5; precision and recall >=90% and mean favourite. Loose: one eligible recall >=90%, <=5% other positions. Current inputs, not next-token predictions.')

def char(i):
    v=model.vocab[int(i)]
    return {'\n':'⏎',' ':'␣'}.get(v,v)

def neuron(j):
    return 'L%d n%d'%divmod(j,128)

def norm(x):
    return x / (x.square().mean(-1,keepdim=True)+1e-6).sqrt()

def stock(ids):
    cache={}
    lp=model.forward(ids,cache)
    a=T.cat([cache['layers.0.mlp'],cache['layers.1.mlp']],-1)
    return lp,a,cache

def mlp_inputs(ids,cache):
    # Recover normalized inputs from stock attention maps. Combine V/O matrices first.
    resid=model.embed[ids]
    for level in range(2):
        base=f'layers.{level}.'
        pre=norm(resid)
        for head in range(2):
            tag=base+f'heads.{head}'
            vo=W[tag+'.o']@W[tag+'.v']
            resid=resid+cache[tag]@(pre@vo.T)
        h=norm(resid)
        ref=cache[base+'mlp']
        assert float(((h@W[base+'first'].T).relu()-ref).abs().max()) < 1e-9
        yield h
        resid=resid+ref@W[base+'second'].T

def shortcut(name,ids,acts,cache,rngseed):
    # Sort all positions, with positivity checked explicitly. Same draws as D02.
    def count(x):
        order=x.argsort(dim=1,descending=True,stable=True)[:,:3,:]
        chars=ids[T.arange(len(ids))[:,None,None],order]
        return int(((chars==chars[:,:1,:]).all(1)&(x.gather(1,order)>0).all(1)).sum())
    gen=T.Generator().manual_seed(rngseed)
    actual=[]; null=[]
    for layer,h in enumerate(mlp_inputs(ids,cache)):
        actual.append(count(acts[:,:,128*layer:128*(layer+1)]))
        gaussian=T.randn(1024,128,dtype=T.float64,generator=gen)
        null.append(count(h@gaussian.T))
    rn,gn=len(ids)*256,len(ids)*2048
    result=f'{name} top-3 poems={len(ids)} inputs={ids.shape[1]} real L0/L1={actual} {sum(actual)}/{rn} ({sum(actual)/rn:.1%}); Gaussian L0/L1={null} {sum(null)}/{gn} ({sum(null)/gn:.1%}) rng={rngseed}'
    say(result); expect(result)
    if name=='evening': assert actual==[43,27] and null==[301,297]

seen=set()
def replay(name,first,total):
    rows=[json.loads(row) for row in (src/f'poems-{name}.jsonl').read_text().splitlines()]
    seeds=[r['seed'] for r in rows]
    assert seeds==list(range(first,first+total)) and not seen.intersection(seeds)
    seen.update(seeds)
    draws=110 if name=='evening' else 80
    inputs=draws+int(name=='evening')
    assert all(len(r['text'])==draws+1 and r['text'][0]=='~' for r in rows)
    ids=T.tensor([[model.id[c] for c in r['text']] for r in rows])
    assert not (ids==1).any()
    selected=sorted({first,first+total-1}|({2,3} if name=='primary' else set()))
    for s in selected:
        assert model.generate('~',draws,temperature=0.85,seed=s)==rows[s-first]['text']
    # Causality: if at every step a fresh stock categorical draw given the stored prefix
    # reproduces its next id, induction from ~ reproduces the entire sequence.
    aa=[]; correct=0
    for start in range(0,total,24):
        origin=ids[start:start+24]
        page=origin[:,:inputs]
        lp,a,cache=stock(page)
        if name in ['evening','A']: shortcut(name,page,a,cache,20261224 if name=='evening' else 183759000)
        lp[:,:,1]=-T.inf
        prob=(lp[:,:draws]/0.85).softmax(-1)
        for k,p in enumerate(prob):
            g=T.Generator().manual_seed(first+start+k)
            sampled=T.stack([T.multinomial(row,1,generator=g) for row in p]).flatten()
            assert T.equal(sampled,origin[k,1:]),(name,start+k)
            correct+=int(sampled.numel())
        aa.append(a)
    say(f'{name} seeds={first}..{first+total-1} poems={total} draws={draws} stock replay={correct}/{draws*total} stock.generate={selected} prompt=~ temperature=0.85 scored inputs/poem={inputs}')
    expect(f'Generate {name} seeds={first}..{first+total-1} poems={total} draws={draws} prompt=~ temperature=0.85')
    gate=next(x for x in lines if x.startswith(name+' gate PASS'))
    for k in ['ReLU','logp']:
        assert float(re.search(k+r'=([0-9.e+-]+)',gate)[1])<1e-9
    assert ('readout=incremental' if name in ('A','B','C') else 'readout=stock cache') in gate
    return ids[:,:inputs],T.cat(aa)

def branching(prefix):
    # One complete forward, no incremental state: the last 384 rows are siblings.
    # Siblings see the whole prefix and themselves, but cannot see one another.
    length=prefix.numel()
    pos=T.arange(length+384).clamp_max(length)
    pred=(pos-1).clamp_min(0)
    visibility=(pos[:,None]>pos[None,:]) | T.eye(len(pos),dtype=T.bool)
    x=T.cat((model.embed[prefix],model.embed))
    layers=[]
    for layer in range(2):
        base=f'layers.{layer}.'
        u=norm(x)
        for head in range(2):
            stem=base+f'heads.{head}.'
            q=u@W[stem+'q'].T
            k=u@W[stem+'k'].T
            k[:,:64]=k[pred,:64]
            k[0,:64]=0
            score=(q@k.T)/(128**0.5)+W[f'position.{head}'][pos[:,None],pos[None,:]]
            attention=score.masked_fill(~visibility,-T.inf).softmax(1)
            x=x+((attention@u)@W[stem+'v'].T)@W[stem+'o'].T
        a=(norm(x)@W[base+'first'].T).relu()
        layers.append(a[length:])
        if not layer: x=x+a@W[base+'second'].T
    return T.cat(layers,1)

def grid(tag,ids,acts):
    data=T.empty((158,384,256),dtype=T.float64)
    maxdiff=0.; stockdiff=0.; carriers=[]; rows=0
    for i in range(len(data)):
        l=1+i%79
        prefix=ids[i,:l]
        carriers.append(tuple(prefix.tolist()))
        data[i]=branching(prefix)
        maxdiff=max(maxdiff,float((data[i,ids[i,l]]-acts[i,l]).abs().max()))
        # Independent forced spot-check at every prefix; rotate vocabulary selections.
        probes=T.tensor([1,(i*17+7)%384,(i*17+135)%384,(i*17+263)%384])
        cards=T.cat([prefix.repeat(len(probes),1),probes[:,None]],1)
        reference=stock(cards)[1][:,-1]
        stockdiff=max(stockdiff,float((data[i,probes]-reference).abs().max()))
        rows+=len(probes)
    say(f'{tag} prefixes={len(carriers)} distinct strings={len(set(carriers))} lengths 1..79 twice, appended ids=384 including ＊. stock unmodified diagonal error={maxdiff:.4g}, substitutions={rows} max_abs={stockdiff:.4g}')
    assert max(maxdiff,stockdiff)<1e-9
    return T.arange(384).repeat(158),data.flatten(0,1)

def per_unit(x,col,support,fraction=0.10):
    N=len(x)
    counts=T.bincount(x[col>col.max()*fraction],minlength=384)
    means=T.bincount(x,weights=col,minlength=384)/support.clamp(min=1)
    fav=int(means.masked_fill(support<5,-1).argmax())
    leader=int(counts.argmax()); total=int(counts.sum()); hits=int(counts[leader]); n=int(support[leader])
    precision=hits/max(1,total); recall=hits/max(1,n)
    strict=total>0 and precision>=0.9 and recall>=0.9 and n>=5 and fav==leader
    return counts,means,fav,leader,total,hits,n,precision,recall,strict

def sweep_one(x,col,support):
    # Increment a Python histogram at the distinct positive response levels. Compare
    # rational scores by cross multiplication. A target whose count did not rise
    # cannot improve its score (or win the fewest-fires tiebreak).
    val,order=T.sort(col,descending=True)
    take=int((val>0).sum())
    best_h,best_d,best_id,best_f=0,1,999,10**9
    hist=[0]*384; f=0
    for _,grp in groupby(zip(val[:take].tolist(),x[order[:take]].tolist()),key=itemgetter(0)):
        changed=set()
        for height,c in grp:
            f+=1; hist[c]+=1; changed.add(c)
        for c in changed:
            if support[c]<5: continue
            h=hist[c]; d=max(support[c],f)
            diff=h*best_d-best_h*d
            if diff>0 or (diff==0 and (f,c)<(best_f,best_id)):
                best_h,best_d,best_id,best_f=h,d,c,f
    assert best_h>0
    lower=float(val[best_f]) if best_f<len(val) else 0.
    upper=float(val[best_f-1]); mid=(lower+upper)/2
    cut=mid if mid>lower else upper
    return best_id,cut,best_h,best_f,support[best_id]

def near(u,v): return abs(float(u)-float(v))<1e-9

def census(tag,x,z):
    assert x.shape==(len(z),) and z.shape[1]==256 and T.isfinite(z).all() and z.min()>=0
    n=T.bincount(x,minlength=384); N=len(x); alln=n.tolist()
    have=int((n>0).sum()); enough=int((n>=5).sum())
    cs=read_table(src/f'census-{tag}.tsv'); cuts=read_table(src/f'cuts-{tag}.tsv')
    assert len(cs)==len(cuts)==256
    classes=[]; loose=[]; peaks=[]; winners={}; matched=0; trials=0; max_epsdiff=0.; largest_sweep=0.
    for j,col in enumerate(z.T.contiguous()):
        cnt,mu,fav,c,F,h,s,P,R,strict=per_unit(x,col,n)
        assert F and s
        k=int(T.searchsorted(cnt.sort(descending=True).values.cumsum(0),(F*9+9)//10))+1
        eps=1-float(((col-mu[x])**2).sum()/((N-have)*col.var()))
        if strict: kind='detector'
        elif min(P,R)>=0.9 and s<5: kind='undersampled'
        elif eps<.5 or (P>=.9 and R<.9): kind='context'
        else: kind='multi' if k<=10 else 'broad'
        classes.append(kind)
        high=T.where((n>=5)&(cnt.double()/n.clamp_min(1)>=.90))[0].tolist()
        lc='-'
        if len(high)==1 and (F-int(cnt[high[0]]))/(N-int(n[high[0]]))<=.05:
            lc=char(high[0]); loose.append(neuron(j)+':'+lc)
        scores=T.minimum(cnt.double()/F,cnt.double()/n.clamp_min(1)); scores[n<5]=-1
        best=int(scores.argmax()); peaks.append(float(scores[best]))
        row=cs[j]
        exact=dict(layer=j//128,neuron=j%128,modal_id=c,top_char=char(c),n_top=s,hits=h,K90=k,pref_char=char(fav),fires=F,best_joint_char=char(best),loose_char=lc)
        exact['class']=kind
        floats=dict(peak=col.max(),eps2=eps,precision=P,recall=R,fp_rate=(F-h)/(N-s),best_min_PR=peaks[-1])
        max_epsdiff=max(max_epsdiff,abs(eps-float(row['eps2'])))
        assert set(row)==set(exact)|set(floats)
        for key,v in exact.items(): assert row[key]==str(v),(tag,j,key,row[key],v)
        for key,v in floats.items(): assert near(row[key],v),(tag,j,key,row[key],v)
        if tag in ('primary','replication'):
            ref=keyfile[(tag,j)]
            assert (kind,k,f'{eps:.3f}',f'{F/N:.4f}')==(ref['class'],int(ref['K90']),ref['eps2'],ref['fires'])
            matched+=1
        if j in (126,95):
            target='見' if j==126 else '還'; tid=model.id[target]; hits=int(cnt[tid]); supp=alln[tid]
            body=f'{tag} {neuron(j)}:{target} n={supp} hits={hits} fires={F} P={hits/F:.6f} R={hits/supp:.6f}'
            say(body,f'share={hits/F:.2%} mean_favourite={char(fav)}'); expect(body)
            assert any(a.startswith(body) and f'share={hits/F:.2%}' in a and f'mean_favourite={char(fav)}' in a for a in lines)
            if tag in ('primary','replication'): assert hits==supp
            if tag=='primary': assert f'{hits/F:.2f}'==('0.06' if j==126 else '0.04')
            if tag=='C': assert tid==fav
        tid,t,hits,fires,supp=sweep_one(x,col,alln)
        ok=hits/fires>=.9 and hits/supp>=.9
        if ok: winners[j]=(tid,t,hits,fires,supp)
        largest_sweep=max(largest_sweep,min(hits/fires,hits/supp))
        r=cuts[j]
        check=dict(layer=j//128,neuron=j%128,target=char(tid),id=tid,hits=hits,fires=fires,support=supp,passes=int(ok))
        fcheck=dict(threshold_ge=t,P=hits/fires,R=hits/supp,FPR=(fires-hits)/(N-supp))
        assert set(r)==set(check)|set(fcheck)
        for key,v in check.items(): assert r[key]==str(v),(tag,j,key,r[key],v)
        for key,v in fcheck.items(): assert near(r[key],v),(tag,j,key,r[key],v)
        if j==128+97 and tag in ('B','C'):
            say(f'{tag} L1 n97 best={char(tid)} threshold={t:.15f}, h/f/n={hits}/{fires}/{supp} P={hits/fires:.6f} R={hits/supp:.6f} pass={ok}')
        trials+=1
    C=['silent','detector','undersampled','context','multi','broad']
    a,b,allclasses=([part.count(c) for c in C] for part in [classes[:128],classes[128:],classes])
    stats=f'{tag} positions={N} observed={have} eligible={enough}/384 ineligible={384-enough} unseen={int((n==0).sum())} strict={classes.count("detector")}/256 loose={len(loose)}/256'
    layer=f'{tag} classes {" ".join(C)} | L0={a} L1={b} all={allclasses}'
    maximum=f'{tag} max min(P,R)={max(peaks):.6f} {neuron(peaks.index(max(peaks)))}'
    winnerline=f'{tag} any-cut in-sample={len(winners)}/256 '+(', '.join(neuron(j)+':'+char(v[0]) for j,v in winners.items()) or 'none')
    for s0 in [stats,layer,maximum,winnerline]: say(s0); expect(s0)
    expect(f'{tag} loose winners: '+(', '.join(loose) or 'none'))
    say(f'{tag} census all columns + cuts all columns agreed {trials}/256; worst eps2 error={max_epsdiff:.3g}, oracle max min(P,R)={largest_sweep:.6f}')
    assert not classes.count('detector')
    return classes,winners,matched

def transfers(tag,winners,x,z):
    passed=adj=0
    for j,(c,t,h0,f0,n0) in winners.items():
        pos=(x==c); high=z[:,j]>=t
        h=int((pos&high).sum()); f=int(high.sum()); n=int(pos.sum()); neg=len(pos)-n
        p=h/f; r=h/n; fpr=(f-h)/neg
        # Direct reweighting to prevalence 1/384, preserve within-negative mix.
        adjp=h*neg/(h*neg+(f-h)*n*383)
        passed+=int(min(p,r)>=.9); adj+=int(min(adjp,r)>=.9)
        part=f'B->{tag} {neuron(j)}:{char(c)} cut>={t:.9f} fit={h0}/{f0}/{n0} test hits={h} fires={f} n={n} P={p:.6f} R={r:.6f} FPR={fpr:.8f} P_at_1/384={adjp:.6f}'
        say(part); expect(part)
        if tag=='C':
            counts=T.stack([a.reshape(-1,80).sum(1) for a in (pos&high,high,pos)],1).double()
            # Post-hoc caution only: cluster bootstrap over complete C poems,
            # keeping the B cut and neuron fixed. No resampling of units or B.
            gen=T.Generator().manual_seed(875901)
            b=T.cat([counts[T.randint(len(counts),(200,len(counts)),generator=gen)].sum(1) for _ in range(20)])
            strength=b[:,0]/b[:,1:].amax(1)
            q=T.quantile(strength,T.tensor([.025,.975],dtype=T.float64))
            say(f'POST HOC {neuron(j)} C poem-bootstrap (4000, seed 875901) min(P,R) central 95% [{q[0]:.6f},{q[1]:.6f}], both bars in {int((strength>=.9).sum())}/4000 resamples; descriptive, fixed B selection.')
    summary=f'B->{tag} frozen transfer={passed}/{len(winners)} candidates ({passed}/256 units)'
    say(summary,f'prior-only={adj}/{len(winners)}'); expect(summary)
    assert any(l.startswith(summary) and f'prior-only={adj}/{len(winners)}' in l for l in lines)
    assert len(winners)==4 and passed==(4 if tag=='C' else 0) and not adj

def power(tag,x,z):
    n=T.bincount(x,minlength=384); eligible=int((n>=5).sum())
    rows=read_table(src/f'power-{tag}.tsv'); assert len(rows)==768
    if tag=='crossC':
        gen=T.Generator().manual_seed(183759001)
        shuffled=T.stack([T.randperm(384,generator=gen) for i in range(158)])
        assert T.equal(shuffled.sort(1).values,x.view(158,-1))
        shuffled=shuffled.flatten()
        raw=sum(per_unit(shuffled,v,n)[-1] for v in z.T)
        say('crossC independent within-prefix shuffle seed=183759001 real strict=%d/256'%raw)
        assert not raw; expect(f'crossC within-prefix label shuffle seed=183759001 real strict={raw}/256')
    for ix,r in enumerate([.08,.20]):
        recovered=wrong=half=shifted=0
        for j in range(384):
            base=z[:,j%256]
            a=T.where(x==j,1.,r*(base/base.max()))
            counts,_,_,label,f,_,_,_,_,det=per_unit(x,a,n)
            hlabel=per_unit(x,a,n,.5)
            isright=int(det and label==j); iswrong=int(det and label!=j)
            ishalf=int(hlabel[-1] and hlabel[3]==j)
            assert ishalf==int(n[j]>=5) and not (hlabel[-1] and hlabel[3]!=j)
            if r==.08: assert isright==ishalf
            if tag=='crossC' and r==.08: shifted+=int(per_unit(shuffled,a,n)[-1])
            values=[f'{r:.2f}',j,int(n[j]),int(counts[j]),f,isright,iswrong,ishalf]
            assert list(rows[ix*384+j].values())==list(map(str,values)),(tag,j,values,rows[ix*384+j])
            recovered+=isright; wrong+=iswrong; half+=ishalf
        phrase=f'{tag} plant r={r:.2f} eligible={eligible}/384 strict={recovered}/{eligible}'; expect(phrase)
        say(phrase,f'wrong={wrong} half-cut={half}/{eligible}')
        assert not wrong and half==eligible
        assert any(l.startswith(phrase) and f'wrong={wrong} half-cut={half}/{eligible}' in l for l in lines)
        if tag=='crossC' and r==.08:
            phrase=f'crossC within-prefix label shuffle plant r=0.08 strict={shifted}/384'
            say(phrase); expect(phrase); assert shifted==0
    say(tag,'sensor ledger all columns 768/768')

def agree(a,b,summary):
    n=sum(x==y for x,y in zip(summary[a],summary[b],strict=True))
    result=f'{a}/{b} class agreement={n}/256'; say(result); expect(result)
    return n

def boundaries():
    ids=T.arange(2).repeat_interleave(10); n=T.bincount(ids,minlength=384)
    toy=T.zeros(20,dtype=T.float64); toy[:9]=1; toy[10]=1; toy[11]=.1
    assert per_unit(ids,toy,n)[-1]
    toy[11]=.100001; assert not per_unit(ids,toy,n)[-1]
    toy[11]=0; toy[8]=0; assert not per_unit(ids,toy,n)[-1]
    # Independent brute force verification of the sweep, including unequal supports.
    ids=T.arange(5).repeat_interleave(T.tensor([2,5,11,21,30])); supp=T.bincount(ids).tolist()
    gen=T.Generator().manual_seed(7503)
    for i in range(100):
        col=T.randint(0,8,(len(ids),),generator=gen).double()
        a,cut,h,f,n=sweep_one(ids,col,supp)
        opts=[]
        for height in range(1,8):
            count=T.bincount(ids[col>=height],minlength=5).tolist(); F=sum(count)
            for c,s in enumerate(supp):
                if s>=5: opts.append((min(count[c]/max(1,F),count[c]/s),-F,-c))
        assert max(opts)==(min(h/f,h/n),-f,-a) and int((col>=cut).sum())==f
    say('Strict boundaries and independent tied mixed-support search vs brute force 100/100 passed.')

def run():
    assert model.embed.dtype==T.float64 and model.embed.device.type=='cpu' and len(model.vocab)==384
    assert T.get_num_threads()==1 and os.nice(0)>=15
    say('torch',T.__version__,model.embed.dtype,'CPU threads',T.get_num_threads(),'nice',os.nice(0))
    boundaries()
    summary={}; chosen={}; matched=0
    for name,first,size in [('primary',1,24),('replication',101,240)]:
        ids,acts=replay(name,first,size)
        summary[name],chosen[name],k=census(name,ids.flatten(),acts.flatten(0,1)); matched+=k
    assert matched==512 and len(keyfile)==512 and agree('primary','replication',summary)==235
    say(f'20261224-wave1-D02 key: class AND K90, printed eps2 and fires exact {matched}/512')
    replay('evening',99,1)
    say('ANCHOR verified; advancing to fresh seeds.')
    count=total=0
    for name,first,size in [('A',183752000,24),('B',183752100,240),('C',183758000,480)]:
        ids,acts=replay(name,first,size); count+=len(ids); total+=ids.numel()
        x=ids.flatten(); z=acts.flatten(0,1)
        summary[name],chosen[name],_=census(name,x,z)
        if name=='C':
            transfers(name,chosen['B'],x,z); power(name,x,z)
        if name in ('B','C'):
            key='cross'+name
            gx,gz=grid(key,ids,acts)
            summary[key],chosen[key],_=census(key,gx,gz)
            assert not chosen[key]
            if name=='C':
                transfers(key,chosen['B'],gx,gz); power(key,gx,gz)
                expect('crossB->crossC frozen transfer=0/0 candidates')
                say('crossB->crossC: no training candidates, not a transfer rate.')
            del gx,gz
    for pair in [('A','B'),('B','C'),('crossB','crossC')]: agree(*pair,summary)
    phrase=f'fresh natural poems={count} positions={total}'; expect(phrase); say(phrase)
    assert len(seen)==count+24+240+1 and not (seen&{20261225})
    say('Stock seeded poems verified',len(seen),'disjoint seeds; table rows checked: census',sum(map(len,summary.values())),'cuts',sum(map(len,summary.values())))
    assert model.generate('~',80,temperature=.85,seed=20261225)==(src/'poem.txt').read_text()
    say('Ritual poem verified against stock seed 20261225, excluded.')
    say('Decision by registered criteria: REPLICATED (fixed rule only); no gate or control failure.')

before=snapshot()
try:
    trace_receipts()
    sys.path.insert(0,str(here.parents[1]/'tools'))
    try:
        import torch as T
        from common import load
        model=load(threads=1)
    except Exception as exc:
        say('blocked:',exc)
        raise
    W=model.W
    keyfile={(r['corpus'],int(r['layer'])*128+int(r['neuron'])):r for r in read_table(old/'census.tsv')}
    with T.inference_mode(): run()
except Exception:
    say('AUDIT STOP',traceback.format_exc())
    raise
finally:
    after=snapshot()
    say('POST weights sha256',after[weight]); say('POST target registration sha256',after[src/'PREREG.md']); say('POST audit registration sha256',after[here/'PREREG.md'])
    assert before==after,'source contents changed during audit'
    say('Digest snapshot matched before/after:',len(after),'files; elapsed seconds',round(time.monotonic()-started,2))
say('INDEPENDENT COMPUTATION AND RECEIPTS PASS')
log.close()
