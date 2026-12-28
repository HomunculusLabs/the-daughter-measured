"""D146-v phase B: independent interval and text audit. Run with campaign dpy after replay.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from statistics import NormalDist
import re,json,hashlib,csv,math,os,ast
from datetime import datetime
import torch as t
here=Path.cwd(); assert here==Path(__file__).resolve().parent
src=here.with_name('20261227-burn-D146'); t.set_num_threads(1)
replay=Path('replay.log').read_text(); assert 'REPLAY COMPLETE' in replay
O=(src/'output.txt').read_text(); br=(src/'brief.md').read_text(); ln=(src/'index_line.txt').read_text(); fu=(src/'followups.json').read_text()
lines=O.splitlines(); brief=br.splitlines()
assert len(ln.splitlines())==1 and len(json.loads(fu))==2 and all(set(u)=={'title','goal'} for u in json.loads(fu))
assert br.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D146') and all('\n## '+h+'\n' in br for h in ['Verified','What it means','Open questions'])
assert 'ALL GATES PASS' in O and O.index('BEFORE ABLATION P')<O.index('STOCK GATES PASSED')<O.index('center perturbation')
for f in [*src.iterdir(),Path('PREREG.md'),Path('replay.py')]:
    assert hashlib.sha256(f.read_bytes()).hexdigest() in replay,f
assert (here/'PREREG.md').stat().st_mtime<(here/'replay.py').stat().st_mtime
entries=[]
def record(*args): entries.append(' '.join(str(a) for a in args))
record('D146-v | paired interval and source-text audit',datetime.now().astimezone().isoformat(),'nice',os.nice(0),'threads',t.get_num_threads())
chron=['size.py','PREREG.md','analyze.py','poems.txt.gz','poem_stats.tsv','output.txt','index_line.txt','brief.md']
mt=[(src/f).stat().st_mtime for f in chron]; assert mt==sorted(mt)
for n,clock in zip(chron,mt):record('source mtime',n,datetime.fromtimestamp(clock).astimezone().isoformat())
record('Hash and time evidence consistent with preregistration, not a third-party timestamp.')
# Recheck antecedent receipts rather than extrapolate from the index.
d39=(src.with_name('20261225-burn-D39-repl')/'output.txt').read_text(); d96=(src.with_name('20261225-burn-D96')/'output.txt').read_text()
assert '48.4503 [48.1885, 48.7177]' in d39 and '4096 poems x 80' in d39 and '95% percentile' in d39
assert '10.917183' in d96 and '0.0377029993' in d96
with (src/'poem_stats.tsv').open() as f:
    rd=csv.reader(f,delimiter='\t'); cols=next(rd)[1:]; rows=t.tensor([[float(x) for x in r[1:]] for r in rd],dtype=t.float64)
n,m=rows.shape; assert n==1536 and m==719 and n==int(re.search(r'(\d+) poems x 80',replay)[1])
normal=NormalDist(); approx=(48.7177-48.1885)*.5*math.sqrt(4096/n); se=approx/1.96
power=normal.cdf(1.5/se-normal.inv_cdf(.995)); assert round(approx,4)==.4321 and power>.99
record('D39-repl 48.1885..48.7177 (95%%, n=4096) -> n=%d projected half-width %.8f pp, 1.5 pp shift at marginal 99%%: %.8f one-direction normal power'%(n,approx,power))
record('Empirical whole-poem SE (pp, not power) R N P',*('%.6f'%float(rows[:,cols.index('full.'+r+'.draw.K')].std()*100/80/math.sqrt(n)) for r in 'RNP'))
# Sample all row indices in one call. Bincount the multiplicities for each resample separately.
B=5000; g=t.Generator().manual_seed(146010); ix=t.randint(0,n,(B,n),generator=g)
wt=t.stack([t.bincount(batch,minlength=n) for batch in ix]).double(); del ix
assert (wt.sum(1)==n).all()
# Sum on the original panel first, then pool with the same counts across numerator/denominator and paired arms.
values=dict(zip(cols,t.vstack((rows.sum(0),wt@rows)).T)); del wt
record('Resampling: 5000 paired whole-poem draws with replacement, seed 146010. Percentile 99% intervals marginal only.')
def ci(v):
    ordered=sorted(v[1:].tolist()); assert len(ordered)==B and math.isfinite(ordered[0]) and math.isfinite(ordered[-1])
    def interp(u):
        j,d=divmod(u*(B-1),1); j=int(j); return ordered[j]+d*(ordered[j+1]-ordered[j])
    return [float(v[0]),interp(.005),interp(.995)]
def nice(v,p=4): return f'{float(v):.{p}f}'
def pt(v,p=4): return nice(v[0],p)
def interval(v,p=4): return [nice(a,p) for a in ci(v)]
def group(r='R',mode='full',kind='draw'): return mode+'.'+r+'.'+kind+'.'
def val(pre,measure,c='all'): return values[pre+measure+('.'+c if c!='all' else '')]
def unit(pre,measure,c='all'): return val(pre,measure,c)/values['n.'+c]
def pct(pre,measure,c='all'): return 100*unit(pre,measure,c)
def K(r='R',mode='full',kind='draw'):return pct(group(r,mode,kind),'K')
def S(r,c,mode='full',kind='draw'): return pct(group(r,mode,kind),'S',c)
def ratio(r,left='five',right='rest',mode='full'): return S(r,left,mode)/S(r,right,mode)
def center(name,side='both',part='total'):return values[f'center.{side}.{name}.{part}']/values['n.'+name]
def line(prefix):
    found=[x for x in lines if x.startswith(prefix)]; assert len(found)==1,(prefix,found); return found[0]
def source(prefix,*expected):
    # assert semantically chosen source line and signed tokens (not accidental substrings)
    x=line(prefix); tokens=re.findall(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?',x)
    for val_ in expected: assert str(val_) in tokens,(prefix,val_,x)
    return x
reps='RNP'; order='KCSOT'; p1=[]; p2=[]; verdict=[]
for mode in ['full','global','column']:
    for r in reps:
        tag=mode+'.'+r; main=group(r,mode)
        for kind,text in [('draw',''),('two','K vs S, no census vote '),('top','eligible top-1 '),('mismatch','mismatched ')]:
            if mode!='full' and kind in ['top','mismatch']: continue
            base=group(r,mode,kind); counts=[int(values[base+z][0]) for z in order]; assert sum(counts)==n*80 and counts[-1]==0
            fmt=' '.join('%s=%d(%s%%)'%(z,count,pt(pct(base,z))) for z,count in zip(order,counts))
            expected=tag+' '+text+fmt; assert expected in O
            record(expected)
            if kind in ['two','mismatch']:
                signs=[pt(S(r,c,mode,kind)) for c in ['five','rest','~','⏎']]; assert ' '.join(signs) in line(tag+' '+text+'K=')
                record(tag,kind,'S% five/rest/~/⏎',*signs)
        assert ci(K(r,mode))[1]>0
        majors=[interval(pct(main,z)) for z in 'KCS']
        source(tag+' K '+majors[0][0]+'%',*[x for vals in majors for x in vals]); record(tag,'99% K/C/S',majors)
        signvec=[S(r,'five',mode),S(r,'rest',mode),ratio(r,mode=mode),S(r,'~',mode),S(r,'⏎',mode)]
        band=[interval(x) for x in signvec]; source(tag+' S% five ',*[x for vals in band for x in vals]);record(tag,'99% S five, rest, ratio, ~, ⏎',band)
        cost=[interval(unit(main,'cost'+c),6) for c in 'KCS']; source(tag+' mean hurt nats ',*[x for vals in cost for x in vals]);record(tag,'99% nats K C S',cost)
        cost_sign=[interval(unit(main,'cost'+c,'five'),6) for c in 'KS']; source(tag+' mean five hurt nats ',*[x for vals in cost_sign for x in vals]);record(tag,'99% nats five K S',cost_sign)
        assert t.equal(values[main+'costC'],values['full.R.draw.costC'])
        if mode=='full':
            p1.extend([ci(v)[1]>threshold for v,threshold in zip(signvec[2:],[2,50,50])]);p2.append(ci(K(r)))
            assert all(ci(pct(main,'K')-pct(main,z))[1]>0 for z in 'CS')
            for c in ['~','⏎','。','？','！','，','␣']:
                scores=[pt(pct(main,z,c)) for z in 'KCS'];source(tag+' group '+c+' ',*scores);record(tag,c,'K/C/S %',*scores)
            sh=pt(100*val(main,'S','five')/val(main,'S'));source(tag+' S% of seven ',sh);record(tag,'five share of S',sh)
            original=[ratio(r,'open','late'),ratio(r,'love','nonlove')];assert all(ci(v)[2]<1.5 for v in original)
            rr=[interval(v) for v in original];source(tag+' open / late ',*[x for vals in rr for x in vals]);record(tag,'open/late, 愛 or 你/nonlove',rr,'bar 1.5')
        else:
            assert ci(unit(main,'costS')-unit(main,'costK'))[1]>0 and all(ci(v)[1]>50 for v in signvec[-2:])
            assert ci(unit(main,'costK','five'))[2]<0
    for a,b in [('R','P'),('R','N'),('N','P')]:
        flip='flip.'+'.'.join(sorted([mode+'.'+a,mode+'.'+b])); changes=int(values[flip][0]); share=interval(100*values[flip]/values['n.all']); diff=interval(K(b,mode)-K(a,mode)); which=mode+' '+a+'→'+b
        source(which+' flips ',changes,*share,*diff); record(which,'changed',changes,'%',share,'delta K pp',diff)
        matrix=ast.literal_eval(line(which+' label flow ').split('cols ')[1]); assert sum(sum(row)-row[j] for j,row in enumerate(matrix))==changes
        if which=='full R→P': flows=matrix
for side in ['both','in','out']:
    for c in ['five','~','。','⏎','？','！']:
        allthree=[center(c,side,a) for a in ('total','any','which')]; assert t.allclose(allthree[0],allthree[1]+allthree[2],rtol=0,atol=1e-10)
        band=[interval(v,6) for v in allthree];source('center '+side+' '+c+' ',*[x for vals in band for x in vals]);record('center',side,c,'total, any, which',band)
shams=[float((values['sham.%02d'%j]/values['n.five'])[0]) for j in range(19)]
assert ' '.join(nice(a,6) for a in shams) in O
beat=sum(float(center('five')[0])>s for s in shams)
p3=[ci(center(c))[1]>1 for c in ['~','⏎']]+[ci(center('five',part='which'))[1]>0,beat==len(shams)]
checks=[all(p1),p2[0][2]<50 and any(v[1]>50 for v in p2[1:]),all(p3)]
record('P1 sign gates',p1,'P2 majority bands',p2,'P3 gates',p3,'controls beat %d/%d max %.6f'%(beat,len(shams),max(shams)))
assert all(checks); record('D146 SUPPORTED %d/%d'%(sum(checks),len(checks)))
# Convert independent replay roundoff into the source's reporting precision (rather than compare decimal bounds to unrounded errors).
cent=Path('centering.log').read_text(); assert 'source-order exact receipt max' in cent
raw=ast.literal_eval(re.search(r'ordinary max errors (\{[^}]+\})',replay)[1]); ctr=ast.literal_eval(re.search(r'source reference error (\{[^}]+\})',cent)[1]); rawmax='%.4g'%max(raw.values()); ctrmax='%.5g'%max(ctr.values())
assert rawmax in line('BEFORE ABLATION P ') and ctrmax in line('all raw log-probabilities center.P ')
assert all('47185920/47185920' in line('BEFORE ABLATION '+r+' ') for r in reps)
record('Original arithmetic order, reported precision: max ordinary',rawmax,'max centered',ctrmax)
# Numeric sequences assigned by meaning and checked in order within each paragraph/line.
def tokens(x): return re.findall(r'(?<![\d.])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?|(?<=\.\.)\d+',x)
D={2:[1],4:[146],8:[*[pt(K(r)) for r in reps],sum(checks),len(checks)],10:[39,39],12:[99,B]}
for i,r in enumerate(reps):D[16+i]=[*interval(K(r)),*[pt(pct(group(r),z)) for z in 'CSO'],pt(S(r,'~')),pt(S(r,'⏎'))]
f=values['flip.full.P.full.R']; D[20]=[int(f[0]),pt(100*f/values['n.all']),*interval(K('P')-K('R')),flows[1][0],flows[0][1],pt(unit(group(),'costC'),6),*[pt(K(r,kind='two')) for r in reps],pt(K(kind='top'))]
D[22]=[39,'1.5',*[pt(ratio(r,'open','late')) for r in reps],*[pt(ratio(r,'love','nonlove')) for r in reps]]
D[24]=[*[pt(S(r,'five')) for r in reps],*[pt(ratio(r)) for r in reps],pt(100*val(group('P'),'S','five')/val(group('P'),'S')),pt(pct(group('P'),'C','。')),*[pt(S('P',a,kind='mismatch')) for a in ['five','rest','~']],pt(K('P',kind='mismatch'))]
D[26]=[pt(center('~'),6),pt(center('⏎'),6),int(values['n.five'][0]),*interval(center('five'),6),beat,len(shams),nice(max(shams),6)]
D[28]=[pt(center('five',part='any'),6),*interval(center('five',part='which'),6),*[pt(center(c,side),6) for c in ['⏎','？'] for side in ['in','out']]]
D[30]=[*[pt(K(r,'column')) for r in reps],*[pt(pct(group('P','column','two'),z)) for z in 'SKO'],*[pt(unit(group('P','column'),'cost'+z),6) for z in 'SK'],*[pt(ratio('R',mode=mode)) for mode in ['global','column']]]
saving=re.search(r'combined saving ([\d.]+)%',replay)[1];D[34]=[96,saving];D[36]=[pt(S('R','␣')),pt(S('P','␣'))]
first=int(rows.new_tensor(146827001).item()); logn=n*80*384; D[40]=[n,'0.85',80,first,first+n-1,n*80,1,logn,logn,rawmax,ctrmax,31,31]
idx=[146,sum(checks),len(checks),int(values['n.all'][0]),*[pt(K(r)) for r in reps],pt(S('P','~')),pt(S('P','⏎')),pt(center('five'),6),nice(max(shams),6),len(shams)]
fol=[146,*D[36],pt(S('P','⏎')),146,pt(unit(group('P','global'),'costK','five'),6),'+'+pt(unit(group('P'),'costK','five'),6)]
count=0
for i,text in enumerate(brief,1):
    expect=[str(v) for v in D.get(i,[])]; assert tokens(text)==expect,('brief',i,tokens(text),expect)
    if expect:record(f'brief.md:{i}',*expect); count+=len(expect)
assert tokens(ln)==list(map(str,idx)),(tokens(ln),idx)
assert tokens(fu)==list(map(str,fol)),(tokens(fu),fol)
for name,text in [('brief.md',br),('index_line.txt',ln),('followups.json',fu)]:
    nums=re.findall(r'\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    assert len(nums)==len(tokens(text)) and all(x in O for x in nums)
    record(name,len(nums),'numeric mentions, all located and in expected sequence')
record('Numeric mentions checked:',count,'+',len(idx),'+',len(fol),'=',count+len(idx)+len(fol),'including identifiers and metadata.')
record('Index:',ln.strip());record('Followups: valid two-object title/goal array, values',*fol)
record('Receipt audit complete. Source, preregistration and weights fingerprints as in replay.log.')
combo=replay+'\n'+cent+'\n'+'\n'.join(entries)+'\n';Path('output.txt').write_text(combo)
print('\n'.join(entries[-7:]))
