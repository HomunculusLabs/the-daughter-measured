"""Compare independent prefix evaluation to individual D99 rows, summary lines and cited numbers."""
import sys
sys.dont_write_bytecode=True
import replica as r
import re, csv, math, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import torch
from statistics import mean, median
from copy import copy
src=r.OTHER
log=(src/'output.txt').read_text()
lines=log.splitlines()
post=(src/'POSTHOC.md').read_text()
code=(src/'analyze.py').read_text()
reg=(src/'PREREG.md').read_text()

def digest(text): return hashlib.sha256(text.encode()).hexdigest()
def confirm(line,*fields):
    assert all(s in lines[line-1] for s in fields),(line,lines[line-1],fields)

def provenance():
    print('D99-v independent audit of D99 | 2026-12-25 | stock, one thread, no training')
    for f in sorted(src.iterdir()):
        t=datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat()
        print('worker',f.name,'modified',t,'sha256',r.sha(f))
    for f in ('placement.tsv','crossed.tsv','PREREG.md','analyze.py','poem.txt'):
        assert r.sha(src/f) in log
    for f in ('placement.tsv','crossed.tsv'):
        assert r.sha(src/f) in post
    assert (src/'PREREG.md').stat().st_mtime < (src/'POSTHOC.md').stat().st_mtime < (src/'analyze.py').stat().st_mtime < (src/'output.txt').stat().st_mtime < (src/'brief.md').stat().st_mtime
    assert log.count(r.pin)==2 and log.count(r.origreg)==2
    oldcode,oldlog,*tables=re.findall('[a-f0-9]{64}',post)
    # Remove the named addition and its single call, compare the prior digest, never execute.
    without=code[:code.index('def diagnostics(')] + code[code.index('@torch.inference_mode()'):].replace('    diagnostics(aa,bb)\n','')
    print('Remove diagnostics() and call, prior code hash check:',digest(without),digest(without)==oldcode)
    pretext=log[:log.index('\nEXPLORATORY |')].replace(r.sha(src/'analyze.py'),oldcode)+log[log.index('Ritual only,'):]
    print('Omit extra output section and use prior script hash, prior log hash check:',digest(pretext),digest(pretext)==oldlog)
    assert digest(without)==oldcode and digest(pretext)==oldlog
    assert tables==[r.sha(src/name) for name in ('placement.tsv','crossed.tsv')]
    print('Both TSV hashes in dated posthoc record and output. Original raw first files not independently timestamped.')
    print('D99-v first.txt initial diagnostic: half-tie products were printed for the all-tie unigram matched-both column. Corrected in this audit to require two strict wins; no primary results affected.')
    print('Control sensitivity prereg:',reg.split('Semantic compatibility')[1].split('No new characters')[0].strip())
    print('D99-v code sha256 replica.py',r.sha('replica.py'),'audit.py',r.sha(__file__))


def check_tables(A,B):
    fields={'full':'stock','vocab':'vocab','unigram':'uni','last1':'last1','last2':'last2'}
    R={}
    for name,table in [('placement.tsv',A),('crossed.tsv',B)]:
        raw=list(csv.DictReader((src/name).open(),delimiter='\t'))
        obs={}
        for row in raw:
            key=(row['row'],row['block'],row['variant'])
            assert key not in obs
            obs[key]=row
        assert len(obs)==len(table)
        errs=defaultdict(list)
        for (cat,k,s),d in table.items():
            words=d['strings']
            assert all(len(w)==len(set(w)) and 1 not in r.m.encode(w) for w in words)
            if cat in ('VO','BA','ORDER-2'):
                block=('寄信','買花','留酒','帶水','念詩','寫字','唱曲','點燈')[k-1]
                var=s+('你' if s in '我她' else '我')
            elif cat in ('LE','MA','PARTICLE-Q'): block,var=r.verbs[k-1],s
            elif cat=='DE': block,var=words[0][3:-1],s
            elif cat=='NUM': block,var=words[0][-3:-1],s
            else: block,var=r.units[k-1][:3]+'/'+r.units[k-1][3:],s
            z=obs.pop((cat,block,var))
            R[cat,k,s]={key:float(z[key]) for key in fields}
            exp={q:d[m] for q,m in fields.items()}
            if table is A:
                assert words==(z['g'],z['f'])
                exp.update(swap_index=d['swap'],g_lp=d['stock_scores'][0],f_lp=d['stock_scores'][1],first=d['first'],second=d['second'],tail=d['tail'],mark=d['diff'][-1],through_swap=d['through'],no_mark=d['nopunct'])
                assert set(exp)==set(z)-{'row','block','variant','g','f'}
            else:
                assert words==tuple(z[n] for n in ('g1','f1','g2','f2'))
                u,v,w,x=d['stock_scores']
                shortvals=[r.score('~'+t[1:][-4:],'stock') for t in words]
                last3=math.fsum(p*q for p,q in zip((1,-1,1,-1),shortvals))
                exp.update(g1_lp=u,f1_lp=v,g2_lp=w,f2_lp=x,d1=u-v,d2=w-x,last3=last3)
                if cat=='PARTICLE-Q': assert last3==0
                assert set(exp)==set(z)-{'row','block','variant','g1','f1','g2','f2'}
            for f,num in exp.items():
                error=abs(float(z[f])-num)
                errs[f].append(error)
                assert error<1e-10,(cat,k,s,f,z[f],num)
                assert r.win(float(z[f]))==r.win(num)
        assert not obs
        print(name,'all keys, words and signs MATCH; numeric cells',sum(len(v) for v in errs.values()),'rows',len(table),'max abs error',max(max(v) for v in errs.values()))
        print('per-column maximum absolute deviations', ' '.join(f'{f}={max(v):.4g}' for f,v in sorted(errs.items())))
    return R

def contexts(A,B):
    # Verify the precise reported error tolerance: same batch sizes but independent enumeration and masks.
    target={t[:k] for d in A.values() for t in d['strings'] for k in range(1,len(t))}
    target.update(t[:-1] for d in B.values() for t in d['strings'])
    cs=target.copy()
    for c in target:
        for n in (1,2,3): cs.add('~'+c[max(1,len(c)-n):])
    m=r.m
    no=copy(m)
    def mask(x,name,index):
        if name!='pointer': return m._scores(x,name,index)
        return x.new_full((x.size(0),x.size(1),x.size(1)),float('-inf'))
    no._scores=mask
    emax=0.; norm=0.; mix=0.; seen=0
    exact={}
    for length in sorted(set(map(len,cs))):
        words=sorted(c for c in cs if len(c)==length)
        for start in range(0,len(words),96):
            batch=words[start:start+96]
            ids=torch.tensor([[m.id[c] for c in text] for text in batch])
            cache={}
            full=m.forward(ids,cache)[:,-1]
            bare=no.forward(ids)[:,-1]
            budget=cache['copy'][:,-1]
            recon=(bare.exp()*(1-budget.sum(1,keepdim=True))).scatter_add(1,ids,budget)
            norm=max(norm,(full.exp().sum(1)-1).abs().max().item(),(bare.exp().sum(1)-1).abs().max().item())
            mix=max(mix,(recon-full.exp()).abs().max().item())
            delta=(full-torch.stack([r.call(c)[0] for c in batch])).abs().max().item()
            emax=max(emax,delta)
            for i,c in enumerate(batch): exact[c]=(full[i].clone(),bare[i].clone())
            seen+=len(batch)
    assert seen==len(cs)==len(exact) and emax<1e-10 and max(norm,mix)<1e-12
    print(f'Whole stock distribution check {seen}/{len(cs)} contexts x {len(m.vocab)} outputs; max_single_error={emax:.3e} max_norm_error={norm:.3e} max_mix_error={mix:.3e}')
    confirm(19,f'{seen}/{len(cs)}',f'{emax:.3e}',f'{norm:.3e}',f'{mix:.3e}')
    diffs=[]
    for (cat,k,s),d in B.items():
        if cat!='PARTICLE-Q':continue
        x=[]
        for arm in range(2):
            u,v,w,t=[exact[a[:-1]][arm][m.id[a[-1]]].item() for a in d['strings']]
            x.append((u-v)+(w-t))
        diffs.append(abs(x[0]-x[1]))
    print(f'Batch-matched maximum absolute PARTICLE-Q copy difference: {max(diffs):.3e}; mathematical cancellation for absent targets in each fixed prefix.')
    confirm(104,f'full-vocab={max(diffs):.3e}')
    print('in-vocabulary follow-up wording:',[(w,m.encode(w)) for w in ('今天','哪天','今年','哪年','昨天')]); assert 1 not in m.encode('今天哪天今年哪年昨天')


def pos(xs):return sum(v>r.tol for v in xs)
def pc(x):return f'{x*100:.2f}%'
def summarise(A,B,R):
    print('Trace of worker claims and controls, linked to original output line numbers')
    aa=[w for d in A.values() for w in d['strings']]; bb=[w for d in B.values() for w in d['strings']]
    confirm(4,f'placement={len(A)}',f'{len(set(aa))} distinct arms',f'crossed={len(B)}',f'{len(set(bb))} distinct target strings across {len(bb)}')
    confirm(5,f'used={len(set("".join(aa+bb)))}',f'longest_string={max(map(len,aa+bb))}')
    confirm(6,''.join(sorted(set(''.join(aa+bb)))))
    print('L4–6:',len(aa),'placement arms and',len(bb),'crossed arms; exact alphabet, no repeats or unknowns; matches.')
    print('Rules PREREG A: 8 blocks x 4, 75.00%, >=7/8 majorities. B: >=7/8 positive, median >=0.10, fraction <=',f'{.05/3:.6f}')
    confirm(9,'50.00%','1e-9','256','8 whole blocks')
    confirm(10,'75.00%','>=7/8','0.10',f'{.05/3:.6f}')
    for ln,p in enumerate((.5,.7,.8,.9),11):
        v=8*p**7*(1-p)+p**8
        confirm(ln,f'={p}',f'{v:.6f}',pc(v))
        print(f'L{ln} sign-only power if independent reliability {p}: {pc(v)}')
    title=['VO','BA','LE','MA','DE','NUM']
    gates=[]
    akeys=('stock','last1','last2','vocab','uni','nopunct','through')
    worker=('full','last1','last2','vocab','unigram','no_mark','through_swap')
    scores=defaultdict(dict)
    for j,n in enumerate(title):
        ln=25+6*j
        q=[d for (z,k,s),d in A.items() if n==z]
        acc=r.means(A,n,'stock',r.win)
        means=r.means(A,n,'stock')
        gates.append(r.abar(acc))
        confirm(ln,f'{pos(d["stock"] for d in q)}/32 wins',f'majority={sum(v>.5 for v in acc)}/8',f'pass={r.abar(acc)}',f'block_margin_flip={r.exact(means)/256:.6f}',f'chance_of_A_bar={r.placement_null(acc)/256:.6f}')
        for mode,w in zip(akeys,worker):
            a=mean(r.win(d[mode]) for d in q)
            scores[mode][n]=a
            confirm(ln+1,f'{w}={pc(a)}')
            if mode!='uni':confirm(ln+2,f'{w}={pos(d[mode] for d in q)}/32')
        count=Counter((d['stock']>r.tol,d['last1']>r.tol) for d in q)
        confirm(ln+3,f'both={count[True,True]}/32',f'first_only={count[True,False]} ',f'second_only={count[False,True]} ')
        print(f'L{ln} {n}: full {32*scores["stock"][n]:g}/32, last1 {32*scores["last1"][n]:g}/32, full+local disagree on {count[True,False]+count[False,True]}, swapped portion {32*scores["through"][n]:g}/32, blocks {sum(v>.5 for v in acc)}/8')
    for j,(mode,w) in enumerate(zip(akeys,worker)):
        wins=pos(d[mode] for d in A.values())
        macro=pc(r.macro(scores[mode]))
        confirm(64+j,f'A-MACRO {w} equal_domains={macro}',f'{wins}/192 wins')
        print(f'L{64+j} {w}: {wins}/192 wins; equal-domain {macro}')
    print('L68 ties:',sum(r.win(d['uni'])==.5 for d in A.values()),'placement; B unigram ties',sum(r.win(d['uni'])==.5 for d in B.values()))
    both=sum(d['stock']>r.tol and A['BA',k,s]['stock']>r.tol for (n,k,s),d in A.items() if n=='VO')
    confirm(72,f'both={both}/32');print('L72 VO and BA both',f'{both}/32')
    for n in ('VO','BA','LE','NUM'):
        d=A[n,1,'一' if n=='NUM' else '我']
        confirm(30+6*title.index(n),*d['strings'],f'delta={d["stock"]:+.4f}')
        print('example',*d['strings'],f'{d["stock"]:+.4f}')
    misses=[d['strings'][0] for (n,k,s),d in A.items() if n=='NUM' and d['stock']<=r.tol]
    assert all('滴水' in w for w in misses); print('L59 numeral misses',misses)
    for n,ln in (('VO',164),('BA',165)):
        dropped=sum(d['stock']<-r.tol and d['through']>r.tol for (z,k,s),d in A.items() if z==n)
        print(f'L{ln} {n} prior wins reversed after continuation {dropped}')
        confirm(ln,f'first_only={dropped} ')
    for mode,w in zip(akeys,worker):
        if mode not in ('uni','vocab'):
            count=pos(d[mode] for (n,k,s),d in A.items() if n in title[2:5])
            print(f'L163 particles {w}={count}/96');confirm(163,f'{w}={count}/96')
    for key in ('first','second','tail'):
        v=mean(d[key] for (n,k,s),d in B.items() if n=='ORDER-2')
        print('L77 order quartet',key,f'{v:+.4f}');confirm(77,f'{key}={v:+.4f}')
    passed=[]
    for n,ln in (('ORDER-2',88),('PARTICLE-Q',101),('MEASURE-GAP',114),('MEASURE-NEAR',136)):
        ms=r.means(B,n,'stock')
        loo=[mean(ms[:i]+ms[i+1:]) for i in range(8)]
        facts=[f'{pos(ms)}/8 wins',f'mean={mean(ms):+.4f}',f'median={median(ms):+.4f}',f'flip={r.exact(ms)/256:.6f}',f'bar={r.testbar(ms)}',f'leave_one=[{min(loo):+.4f},{max(loo):+.4f}]',f'chance_of_B_bar={r.interaction_null(ms)/256:.6f}']
        confirm(ln,*facts)
        qs=[d for (z,k,s),d in B.items() if n==z]
        variants=pos(d['stock'] for d in qs)
        both=sum(min(d['stock_arms'])>r.tol for d in qs)
        confirm(ln+1,f'{variants}/32 wins',f'both={both}/32')
        print(f'L{ln} {n}:',*facts,f'variants {variants}/32 both={both}/32')
        confirm(ln+4,*[f'={v:+.4f}' for v in ms])
        if n!='MEASURE-NEAR':passed.append(r.testbar(ms))
        if 'MEASURE' in n:
            print('local-last1 blocks',f'{pos(r.means(B,n,"last1"))}/8')
            d=B[n,1,'~一']
            print('flower vs wine',*d['strings'],r.fmt(d['stock_arms']))
            confirm(ln+5,*d['strings'],*[f'{v:+.4f}' for v in d['stock_arms']])
            labels=sorted(set(''.join(a[0]+a[3] for a in r.units)))
            for j,l in enumerate(labels):
                subset=[x for u,x in zip(r.units,ms) if l not in (u[0],u[3])]
                confirm(ln+14+j,f'omit {l} {mean(subset):+.4f} {pos(subset)}/{len(subset)} {median(subset):+.4f}')
            if n=='MEASURE-GAP':
                print('negative blocks',[t for t,v in zip(r.units,ms) if v<0],'registered sensitivity omitting 片 confirmed L132:',lines[131].strip())
    dom=r.domains(dict(zip(title,gates)))
    verdict=('NOT SUPPORTED','PARTIAL','PARTIAL','SUPPORTED')[sum(dom)]
    claims=(f'placement={verdict}',f'domains={sum(dom)}/3',f'rows={sum(gates)}/6',f'beyond-adjacency={sum(passed)}/3')
    confirm(159,*claims);print('L159',*claims)
    maxgap=max(abs(d['full']-d['vocab']) for (n,k,s),d in R.items() if n=='PARTICLE-Q')
    print('Saved rows max copy diff',f'{maxgap:.3e}');confirm(104,f'{maxgap:.3e}')
    print('Exploratory d99 control from direct log odds, not from stored margins')
    diffs=defaultdict(list)
    for v in r.verbs:
        def F(s):
            lp,_=r.call('~'+s+'在'+v)
            return float(lp[r.m.id['呢']]-lp[r.m.id['嗎']])
        a=F('誰'); u=mean(map(F,'你妳')); t=mean(map(F,'她他'))
        for label,x in [('w-u',a-u),('w-t',a-t),('t-u',t-u)]:diffs[label].append(x)
    for ln,(label,x) in enumerate(diffs.items(),184):
        text=f'{label} positive={pos(x)}/8 mean={mean(x):+.4f} median={median(x):+.4f} flip={r.exact(x)/256:.6f} same_numerical_bar={r.testbar(x)}'
        print(f'L{ln}',text);confirm(ln,text)
    print('POSTHOC labeled and separate; earlier subject cue, not identified question type.')


def literals():
    # Map each occurrence, not just a bag of tokens, to the substantive receipt line.
    evidence={
        'brief.md':{2:[1],4:[1],8:[159,159,64,65,64,65,66,68],10:[9,87,10,10],14:[25,27],15:[31,33],16:[37,39],17:[43,45],18:[49,51],19:[55,57],21:[72,27,164,163],25:[10,10,10,159],27:[101,101,101,101,102,104,102],28:[88,88,88,77],29:[114,114,114,115,138],33:[184,186,186,185,185],35:[19],41:[13,13]},
        'index_line.txt': {1:[1,163,55,72,64,65,9,159,186]}}
    rex=re.compile(r'D99|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?')
    for path,allocation in evidence.items():
        body=(src/path).read_text(); n=0
        if path.startswith('brief'):
            assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D99')
            assert all('## '+h in body for h in ('Verified','What it means','Open questions'))
        else:assert len(body.strip().splitlines())==1
        print('Every literal -> worker output.txt receipt L; eim1 digit is identifier only.')
        for j,text in enumerate(body.splitlines(),1):
            toks=rex.findall(text)
            if not toks:continue
            targets=allocation[j]
            assert len(targets)==len(toks),(j,toks,targets)
            for t,h in zip(toks,targets):confirm(h,t)
            print(f'{path}:{j}', ' '.join(f'{t}->L{h}' for t,h in zip(toks,targets)))
            n+=len(toks)
        print(path,n,'numeric occurrences matched.')

if __name__=='__main__':
    with torch.inference_mode():
        provenance()
        A,B=r.run()
        R=check_tables(A,B)
        contexts(A,B)
        summarise(A,B,R)
        literals()
        r.guard('audit end')
        print('ALL REPRODUCTION AND NUMBER CHECKS PASS')
