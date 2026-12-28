"""Verify D120 numeric provenance and independently compute inference from verifier sums."""
import sys
sys.dont_write_bytecode=True
import csv, datetime, hashlib, json, math, re, statistics
from pathlib import Path
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64);t.set_grad_enabled(False)
R=Path('../20261227-burn-D120');P=Path('../20261225-burn-D73');D=Path('../20261224-wave2-D15')
O=(R/'output.txt').read_text(); lines=O.splitlines(); B=(R/'brief.md').read_text(); I=(R/'index_line.txt').read_text(); PR=(R/'PREREG.md').read_text()
with open('model.txt') as f:model=f.read()
assert model.endswith('MODEL CHECK PASS\n')
f=open('output.txt','w',buffering=1); f.write(model)
def say(*aa):print(*aa,file=f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(s):assert s in O,s
assert sha(Path('PREREG.md')) in model
# Run pins, source files, chronology, original design stage
assert B.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D120') and re.findall(r'^## (.*)$',B,re.M)==['Verified','What it means','Open questions']
assert len(I.splitlines())==1
follow=json.loads((R/'followups.json').read_text()); assert 1<=len(follow)<=2 and all(set(q)=={'title','goal'} and q['goal'] and q['title'] for q in follow)
assert not (P.with_name(P.name+'-v')/'brief.md').exists() and json.loads((P.with_name(P.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
for loc in (R,P,D):
    files={R:'PREREG.md design.py replay.py stats120.py analyze.py controls.tsv matches.tsv fresh.txt poem.txt page_pairs.tsv vocab_pairs.tsv',P:'confirm-stock.txt pairs.tsv core.py',D:'sheet.tsv'}[loc]
    for name in files.split():
        h=sha(loc/name);need(h);say('Execution pin OK',loc/name,h)
assert O.count(sha(R/'PREREG.md'))==2 and O.count('7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90')==2
for p in sorted(R.iterdir()):
    if p.is_file():say('File',p.name,datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),sha(p))
assert (R/'design.py').stat().st_mtime < (R/'PREREG.md').stat().st_mtime < (R/'replay.py').stat().st_mtime < (R/'analyze.py').stat().st_mtime < (R/'stats120.py').stat().st_mtime < (R/'controls.tsv').stat().st_mtime < (R/'fresh.txt').stat().st_mtime < (R/'page_pairs.tsv').stat().st_mtime < (R/'brief.md').stat().st_mtime
first=re.search(r'Initial digest ([a-f0-9]{64})',PR)[1];body=PR.split('## 2026-12-27')[0].rstrip()
lens=[len((body+'\n'*i).encode()) for i in range(3) if hashlib.sha256((body+'\n'*i).encode()).hexdigest()==first]
say('D120 initial PREREG prefix lengths matching documented hash',first,lens,'bytes; design hash in registration',sha(R/'design.py') in PR)
assert lens and sha(R/'design.py') in PR
say('Header, sections, one-line index and followup schema OK. Followup:',follow[0]['title'])
# Match quantitative tokens to relevant original output lines, not just a text-wide hit.
link={8:[339],12:[4,53],14:[13,54,68,71,70,337,72,55],18:[344],20:[7,8,9,65],22:[4],28:[129,176],29:[130,177],30:[131,178],31:[132,179],32:[135,182],33:[136,183],35:[129,223,8,151,264],37:[131,337,137,139,138,142],41:[16,54,53,58,60],42:[64,336,334],43:[38],49:[120,126,58]}
ixlinks={1:[339,70,54,129,176,131,137]}
number=r'(?<![A-Za-z0-9])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:[/:]\d+)?%?'
for name,text,mapping in [('brief.md',B,link),('index_line.txt',I,ixlinks)]:
    count=0
    for n,line in enumerate(text.splitlines(),1):
        nums=re.findall(number,line.replace('..',' to '));found=[]
        overrides={(12,2):53,(14,2):54,(32,3):182,(33,0):4} if name=='brief.md' else {}
        for i,s in enumerate(nums):
            pool=[overrides[n,i]] if (n,i) in overrides else mapping[n]
            candidates=[j for j in pool if re.search(r'(?<![\d.])'+re.escape(s)+r'(?!\d|\.\d)',lines[j-1].replace('..',' to '))]
            assert candidates,(name,n,s,line)
            found.append(s+'=>L'+str(candidates[0]));count+=1
        if found:say(name,'L'+str(n),*found)
    say('Verified numeric tokens',name,count,'missing 0; identifiers D120, D73, L0H1 checked separately')
# Explicit table order assures the two strata and intervention labels were not transposed.
for i,arm in enumerate(['off','old','sound','final','tags','mean24'],28):
    tmp=[s.strip() for s in B.splitlines()[i-1].strip('|').split('|')]
    for group,at in [('interior',1),('end',3)]:
        tok=next(s for s in lines if s.startswith(group+'.bal.'+arm+' ')).split()
        assert tok[1]==tmp[at] and tok[4]=='p='+tmp[at+1]
# Read the recomputed values, not the worker's ledgers.
def get(name):
    with open('check_'+name+'_pairs.tsv') as fi:
        rr=csv.reader(fi,delimiter='\t'); names=next(rr); data=t.tensor([list(map(float,row)) for row in rr])
    return dict(zip(names,data.T))
p=get('page');v=get('vocab'); n=p['all.n'].numel(); d=v['all.valid'].numel()
assert (n,d)==(768,56)
for key in v:assert abs(p[key].sum()-v[key].sum()) < 1e-8
say('Page and vocabulary totals reconcile',len(v),'shared columns.')
def rng(seed):return t.Generator().manual_seed(seed)
# Common bootstrap drawn by integer index; frequency via bincount not worker scatter.
indices=t.randint(n,(2000,n),generator=rng(1202704));weights=t.stack([t.bincount(row,minlength=n) for row in indices]).double()
boots=weights@t.stack(list(p.values()),-1);series={k:t.cat([val.sum().view(1),br]) for (k,val),br in zip(p.items(),boots.T)}
# Label bank represented as membership in the subset with reversed signs. An upper-tail
# draw is one in which the reversed subset's total contribution is nonpositive.
rev=(1-t.randint(2,(9999,d),generator=rng(1202703))).double()
strata=['all','interior','end','strict']; denoms={'D73':'n','bal':'valid','twins':'exact','nat':'valid'}
controls=[f'tag{k:02d}' for k in range(24)]; outcomes=['off','old','sound','final','rest','han','tags','mean24']
results={}; pvals={}; intervals={};beats={}
def interval(label,z,contrib=None):
    results[label]=z
    r=z[1:].sort().values;lo=float(r[49]*.025+r[50]*.975);hi=float(r[1949]*.975+r[1950]*.025)
    intervals[label]=(lo,hi)
    fmt=f'{float(z[0]):+.5f} [{lo:+.5f}, {hi:+.5f}]'
    if contrib is not None:
        assert math.isclose(float(contrib.sum()),float(z[0]),abs_tol=1e-9)
        flipped=rev@contrib; prob=(int((flipped<=5e-13).sum())+1)/10000; pvals[label]=prob
        critical=float((contrib.sum()-2*flipped).quantile(.95)); fmt+=f' p={prob:.4f} null95={critical:+.5f}'
    original=next(s for s in lines if s.startswith(label+' '))
    assert original.split(maxsplit=1)[1]==fmt,(label,fmt,original)
    say(label,fmt)
for group in strata:
    stem=group+'.';total=series[stem+'n'];pct=float(100*series[stem+'support'][0]/total[0]);c=[int(series[stem+k][0]) for k in ('n','slots_any','valid','active','exact','exactactive')]
    text=f'COVERAGE {group} slots {c[0]} with dyads {c[1]} dyad-slots {c[2]} nonzero x {c[3]} identical-tag dyad-slots {c[4]} nonzero x twins {c[5]} mean unseen mass retained {pct:.5f}%'
    need(text);say(text)
    for k in ('stock','exclusive'):interval(stem+k,100*series[stem+k]/total)
    for typ,den in denoms.items():
        prefix=stem+typ+'.';div=series[stem+den]; sub=t.stack([100*series[prefix+s]/div for s in controls])
        for lab in outcomes:
            key=prefix+lab;z=sub.mean(0) if lab=='mean24' else 100*series[key]/div
            contrast=None
            if typ!='D73':
                raw=t.stack([v[prefix+s] for s in controls]).mean(0) if lab=='mean24' else v[key];contrast=raw*100/div[0]
            interval(key,z,contrast)
            if lab=='off' and typ=='D73':interval(stem+'headless',results[stem+'stock']-z)
        vals=sub[:,0].tolist();wins=sum(s<float(results[prefix+'sound'][0]) for s in vals);beats[prefix]=wins
        text=f'TAG RANGE {group} {typ} min={min(vals):+.5f} median={statistics.median(vals):+.5f} max={max(vals):+.5f} sound greater {wins}/24';need(text);say(text)
        for ctl in ('tags','mean24'):interval(prefix+'sound-'+ctl,results[prefix+'sound']-results[prefix+ctl])
        if group=='interior':
            for key,value in zip(controls,vals):assert f'{typ}={value:+.5f}' in next(l for l in lines if l.startswith(key+' '))
    for lab in outcomes[:4]:
        key=stem+'bal.'+lab;num=v[key];den=v[stem+'valid'];loo=100*(num.sum()-num)/(den.sum()-den)
        text=f'LOO {key} range [{loo.min():+.5f}, {loo.max():+.5f}] positive dyads {int((num>0).sum())}/{int((den>0).sum())}';need(text);say(text)
for typ in denoms:
    for label in outcomes:
        k=typ+'.'+label;interval('interior-end.'+k,results['interior.'+k]-results['end.'+k])
mass=100*p['mass'].sum()/p['all.n'].sum();text=f'Stock mixed mass still eligible {mass:.5f}%';need(text);say(text)
for k in ['all.D73.off']+['interior.bal.'+k for k in outcomes[:4]]:
    count=int((p[k]>0).sum()); text=f'positive page pairs {count}/{n}';need(text);say(k,text,f'({100*count/n:.2f}%)')
# Injection: test paired nulls independently of the effect estimators. For near-signal
# sensitivity, also scale the pure balanced-score vector down to the observed mean
# and add to the null targets. This extra diagnostic is not a registered claim.
scale=100/series['interior.valid'][0];pure=scale*v['interior.injected'];signal=scale*v['interior.bal.sound']
interval('interior.injected',100*series['interior.injected']/series['interior.valid'],pure)
orient=t.randint(2,(500,d),generator=rng(1202705)).bool()
null=t.where(orient,signal,-signal); alt=scale*t.where(orient,v['interior.plus'],v['interior.minus'])
def nfire(samples):return int((((rev@samples.T<=5e-13).sum(0)+1)<=500).sum())
false_alarm=nfire(null); detected=nfire(alt); expected=signal.sum()/pure.sum();diag=nfire(null+pure*expected)
text=f'Calibration 500 independent sign targets seed 1202705: p<=0.05 under shuffled sound {false_alarm}/500 with injected +0.02*x log odds {detected}/500';need(text);say(text)
say(f'Verifier-only sensitivity, additive score injection at measured mean {signal.sum():+.5f} pp: {diag}/500. Not exact log-odds injection, not a criterion or evidence for a true effect.')
# Gate tests do not borrow positive results from other cohorts or endpoints.
def passes(key):return intervals[key][0]>0 and pvals[key]<=.05
A=results['all.D73.off'][0]>=.24 and intervals['all.D73.off'][0]>0
Bok=all(passes('interior.bal.'+k) for k in ['off','old'])
Cparts=[intervals['interior.D73.sound'][0]>0,passes('interior.bal.sound'),passes('interior.bal.final'),intervals['interior.bal.sound-tags'][0]>0,intervals['interior.bal.sound-mean24'][0]>0,beats['interior.bal.']>=23]
C=all(Cparts); assert (A,Bok,C)==(True,True,False);say('C raw, sound p+CI, final p+CI, tags, mean, >=23/24:',Cparts)
say('Rechecked',len(intervals),'printed estimates + 95% intervals (2000 draws);',len(pvals),'one-sided p values and null95 cutoffs (9999 draws); shared seeds 1202704 and 1202703.')
verdict=f'VERDICT D120 PARTIAL {sum([A,Bok,C])}/3';need(verdict);say('A',A,'B',Bok,'C',C,verdict)
for line in lines:
    if line.startswith(('equal query norm after OV','GATES max absolute','D120 file checks PASS','D120 fresh counts:','Full sound','weights read-only')):say('Source:',line)
say('Original output SHA256',sha(R/'output.txt'),'verifier PREREG SHA256',sha(Path('PREREG.md')))
# Followup scope: verify the algebraic premise against numeric columns, not just active bits.
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
weights=Path(WDIR)/'model.safetensors'; before=sha(weights);assert before in model
m=load(threads=1); proj=m.W['output.meaning'];desc=m.W['descriptors'];pairs=list(csv.DictReader((R/'matches.tsv').read_text().splitlines(),delimiter='\t'))
terms=[m.W['output.word']]+[proj[:,j:k]@desc[j:k] for j,k in ((0,96),(96,115),(115,128))]
resid=float((sum(terms)-m.unembed.T).abs().max());assert resid<1e-9
identical=0
for pair in pairs:
    a,b=[m.id[pair[k]] for k in ('a','b')]
    if pair['extra_bit']=='-':
        assert t.equal(desc[:96,a],desc[:96,b]) and t.equal(terms[1][:,a],terms[1][:,b]);identical+=1
say('Followup premise: tag projection exactly equal for all',identical,'exact-bit dyads. Output reassembly max error',resid)
assert sha(weights)==before;say('Final weight digest',before)
for half,sl in [('first',slice(None,n//2)),('second',slice(n//2,None))]:
    y=p['interior.bal.sound'][sl];den=p['interior.valid'][sl]
    say('Verifier-only check of across-page wording:',half,'half mean sound effect',f'{100*y.sum()/den.sum():+.5f}','pp; positive pairs',int((y>0).sum()),'of',len(y))
say('D120-v independent ledger and receipt checks PASS')
f.close()
print('D120-v audit complete;',verdict,'; verifier-only observed-scale label test',diag,'/500')
