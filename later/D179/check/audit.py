"""D179-v: independent estimates, decision and row-by-row receipt checks from replay.py."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, hashlib, json, re
from collections import Counter,defaultdict
from math import fsum,sqrt
from statistics import NormalDist
from pathlib import Path
S=Path('../20261227-burn-D179')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
pre=Path('replay.txt').read_text(); assert pre.endswith('REPLAY COMPLETE\n') and sha('recomputed.tsv.gz') in pre
for f in S.iterdir(): assert not f.is_file() or f'D179 {f.name} {sha(f)}' in pre
src=(S/'output.txt').read_text().splitlines(); z=NormalDist().inv_cdf(.975); n=2560
fout=open('output.txt','w',encoding='utf8'); fout.write(pre)
def say(*v): print(*v,file=fout,flush=True)
say('Verification programs',sha('replay.py'),sha('audit.py'))
assert 'max error source-order raw factorial 1.110223e-16' in pre and 'max error additive_all_ids 1.110223e-16' in src
with gzip.open('recomputed.tsv.gz','rt') as f:
    rs=[{k:float(v) for k,v in r.items() if v} for r in csv.DictReader(f,delimiter='\t')]
assert all(r['depth']==r['t']-r['a'] and 1<=r['depth']<=5 for r in rs)
strip=lambda x:x.strip().replace('-0.00000,','+0.00000,').replace('-0.00000]','+0.00000]').replace('-0.00000 ','+0.00000 ')
lookup={strip(s):i+1 for i,s in enumerate(src) if s.strip()}
checked=set()
def check(s):
    assert strip(s) in lookup,s
    i=lookup[strip(s)]
    checked.add(i); say('source',i,'matched:',s)

# Evaluate per-poem sums and denominators, not a rowwise independent variance.
# Raw target = ratio of two totals. Equal-poem target = mean of within-poem means.
class Stat:
    def __init__(self,m,dev):
        self.m=m; self.dev=dev
        self.se=sqrt(n/(n-1)*fsum(d*d for d in dev)); self.mde=(z+NormalDist().inv_cdf(.8))*self.se
        self.lo=m-z*self.se; self.hi=m+z*self.se
    def __str__(self): return f'{self.m:+.5f} [{self.lo:+.5f}, {self.hi:+.5f}]'
    def delta(self,other): return Stat(self.m-other.m,[a-b for a,b in zip(self.dev,other.dev,strict=True)])

class Panel:
    def __init__(self,name,rows):
        self.name=name; self.rows=rows; self.size=len(rows); self.by=defaultdict(list)
        for row in rows: self.by[row['seed']].append(row)
        self.poems=len(self.by); self.enough=self.size>=150 and self.poems>=75
        self.large=self.size>=1000 and self.poems>=400
        check(f'{name} prefixes {self.size} poems {self.poems} slice-size {self.enough} primary-size {self.large}')
    def est(self,key,equal=False):
        def value(r): return r[key] if isinstance(key,str) else key(r)
        den=[1 if equal else len(block) for block in self.by.values()]
        totals=[fsum(value(r) for r in block)/(len(block) if equal else 1) for block in self.by.values()]
        denom=sum(den); m=fsum(totals)/denom
        return Stat(m,[(y-m*x)/denom for x,y in zip(den,totals,strict=True)])
    def diff(self,x,y): return self.est(lambda r:r[x]-r[y])
    def report(self,keys):
        for k in keys: check(f'{self.name} {k} {self.est(k)}')
    def counts(self,arm):
        c=Counter((r['sample_N']>0,r['sample_'+arm]>0) for r in self.rows)
        retained=c[True,True]; lost=c[True,False]; gained=c[False,True]; initial=retained+lost
        check(f'{self.name} {arm} positive total {retained+gained} of {self.size} N-positive lost {lost}/{initial} {100*lost/initial:.3f}% retained {retained} gained {gained}')
    def gate(self): check(f"{self.name} q_lower>0.05 newest {self.est('Dnew').lo>.05} old {self.est('Dold').lo>.05}")
    def factorial(self):
        self.report('t depth k K g q_tilde q_new q_dn q_old q_do q_prompt q_other Dnew Dold pp_new pp_dn pp_old pp_do pp_prompt pp_other pp_displaced'.split())
        self.gate()
        for b in ('raw_','mask_','sample_'):
            self.report([b+a for a in ['OFF','S','N','O','B']])
            for key,x,y in [('newLoss','S','N'),('oldBefore','S','O'),('oldLoss','N','B')]:
                check(f'{self.name} {b}{key} {self.diff(b+x,b+y)}')
            ii=self.est(lambda r:(r[b+'S']-r[b+'O'])-(r[b+'N']-r[b+'B']))
            check(f'{self.name} {b}I {ii}')
        se1=self.est('sample_N'); se2=self.est('sample_B')
        check(f'{self.name} sample N SE {se1.se:.6f} approximate 80% MDE {se1.mde:.5f} pp sample B SE {se2.se:.6f} approximate 80% MDE {se2.mde:.5f} pp')
        check(f"{self.name} sample N positive {sum(r['sample_N']>0 for r in self.rows)} of {self.size}")
        self.counts('B')
    def control(self,arm):
        ref='J' if arm in ('P','X') else 'B'
        self.report(['k','Dnew','Dold']); self.gate()
        others=list(dict.fromkeys([arm,ref,'B']))
        for other in others:
            check(f"{self.name} {other} incremental net q loss vs N {self.diff('D_'+other,'D_N')}")
            self.counts(other)
        for mode in ('raw','mask','sample'):
            stem=mode+'_'
            for test in ['N']+others:
                check(f"{self.name} {mode} {test} benefit {self.est(stem+test)} loss from N {self.diff(stem+'N',stem+test)}")
            for real in others[1:]:
                check(f'{self.name} {mode} {arm} minus {real} {self.diff(stem+arm,stem+real)}')
        extra=self.diff('D_'+ref,'D_'+arm); real=self.diff('D_'+ref,'D_N'); effect=self.diff('sample_'+arm,'sample_'+ref)
        check(f'{self.name} EXTRA conditional share displaced by {ref} vs {arm} {extra}')
        valid=self.enough and min(extra.lo,real.lo,effect.lo)>0
        check(f"{self.name} specificity {valid} "+('diagnostic only' if arm=='Hsym' else 'registered'))
        say('paired extra-loss approx 80% MDE pp',arm,'%.5f'%effect.mde,'whole-set sensitivity lower %.5f'%self.est('Dold').lo)
        return valid

say('\nRECOMPUTED from model and decoded pages | units: pp contrasts vs OFF, conditional q shares; 95% seed cluster intervals. Signed zero at displayed precision treated equally.')
full=[r for r in rs if r['full']]; multi=[r for r in full if r['k']>0]; none=[r for r in full if r['k']==0]
for label,rows in [('ref-k0',[r for r in rs if r['ref'] and not r['k']]),('ref-multi',[r for r in rs if r['ref'] and r['k']]),('incomplete-multi',[r for r in rs if not r['full'] and r['k']])]:
    ref=Panel(label,rows); ref.report(['k','Dnew','sample_S','sample_N','raw_N'])
main=Panel('multiple',multi); no=Panel('none',none)
main.factorial(); no.factorial()
for k in range(1,5):
    g=Panel(f'k{k}'+('+' if k==4 else ''),[r for r in multi if min(r['k'],4)==k]); g.factorial()
shams={}
for a in ['P','X','M','H','Hsym']:
    panel=Panel('sham-'+a,[r for r in multi if 'sample_'+a in r]); shams[a]=panel.control(a)
tests={'primary size':main.large,'stock positive':main.est('sample_S').lo>0,'new sensitivity':main.est('Dnew').lo>.05,'old sensitivity':main.est('Dold').lo>.05,
       'N positive':main.est('sample_N').lo>0,'B negative':main.est('sample_B').hi<0,
       'loss raw':main.diff('raw_N','raw_B').lo>0,'loss sampler':main.diff('sample_N','sample_B').lo>0,
       'k0 sensitive negative adequate':no.enough and no.est('Dnew').lo>.05 and no.est('sample_N').hi<0,
       **{a:shams[a] for a in ('P','X','M','H')}}
say('Registered gates from independent rows:',tests)
assert all(tests.values()),tests
check('D179 verdict: SUPPORTED')
say('Loss MDE80 raw %.5f sampler %.5f pp'%(main.diff('raw_N','raw_B').mde,main.diff('sample_N','sample_B').mde))

say('\nPost hoc check (not a vote): contributing-poem means incl. paired shifts and composition by k')
for key in ['Dnew','Dold','raw_N','raw_B','sample_S','sample_N','sample_O','sample_B','raw_N-B','sample_N-B']:
    fn=key if not key.endswith('-B') else lambda r:r[key[:-2]]-r[key[:-3]+'B']
    a=main.est(fn); b=main.est(fn,equal=True)
    check(f'posthoc {key} per-prefix {a} per-poem {b} shift {b.delta(a)}')
mix=0.; within=0.
for k in [1,2,3,4]:
    flag=lambda r:min(r['k'],4)==k
    val=lambda r:r['sample_N']*flag(r)
    p=main.est(flag).m; q=main.est(flag,True).m
    orig=main.est(val).m/p; eq=main.est(val,True).m/q
    mix+=(q-p)*orig; within+=q*(eq-orig)
    check(f"posthoc k {k}{'+' if k==4 else ''} prefix share {p*100:.3f}% reweighted share {q*100:.3f}% sample N mean {orig:+.5f} -> {eq:+.5f}")
check(f'posthoc sample N shift pp = composition {mix:+.5f} plus within-slice {within:+.5f} total {mix+within:+.5f}')
assert abs((main.est('sample_N',True).m-main.est('sample_N').m)-(mix+within))<1e-10
# Verify completeness of the comparison for all interval, count, and MDE lines.
stat_lines={i for i,s in enumerate(src,1) if re.search(r'\[[+-]\d+\.\d+, [+-]\d+\.\d+\]|approximate 80% MDE|N-positive lost|sample N positive [0-9]',s)}
assert stat_lines<=checked, sorted(stat_lines-checked)
say('Source lines reproduced at display precision',len(checked),'including all estimate/interval, MDE and sign-count rows',len(stat_lines))

# Manual semantic crosswalk of every numeric-bearing line in brief, index and proposal.
# The source output is hash-checked against the replay. Do not search the whole log for a coincidental substring.
links={2:[5],4:[540],14:[6,15,29,54],18:[6,11],22:[79,99],23:[80,100],24:[81,101],25:[82,102],27:[105,109],29:[10,14,37,44,67,68],35:[17,111,157,159],36:[18,168,182,214,216],37:[19,225,239,271,273],38:[20,282,296,328,330],39:[14,339,353,385,387],49:[396,421,422,424],50:[429,454,455,457],51:[462,481,482,483],52:[30,487,506,507,508],54:[30,466,480,512,533],58:list(range(69,76)),60:[84,85,96,106,549],62:[339,586,589,593,597,598],64:[7]}
index={1:[54,85,100,102,540,589]}; proposal={4:[540,100,589]}
brief=(S/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D179')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len((S/'index_line.txt').read_text().splitlines())==1
follow=json.loads((S/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'title','goal'} and all(follow[0].values())
assert 'older' in follow[0]['title'] and 'post hoc' in follow[0]['goal']
say('\nLine-level semantic receipt map. Includes model/card identifiers, parameters and repeated mentions.')
# Displayed magnitudes can omit a leading plus (e.g. displacement share).
pat=r'D\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:%|\+|/\d+)?'
for filename,mapping in [('brief.md',links),('index_line.txt',index),('followups.json',proposal)]:
    total=0; unique=set(); seen=set()
    for ln,s in enumerate((S/filename).read_text().splitlines(),1):
        nums=re.findall(pat,s)
        if not nums: continue
        assert ln in mapping,(ln,s); seen.add(ln)
        quoted=[src[i-1] for i in mapping[ln]]
        for tok in nums:
            assert any(tok in r for r in quoted),(filename,ln,tok,quoted)
            if '.' in tok or '/' in tok or len(tok)>3 and tok.isdigit():
                assert any(re.search(r'(?<![0-9.])'+re.escape(tok)+r'(?![0-9.])',r) for r in quoted),(filename,ln,tok)
        unique.update(nums); total+=len(nums)
        say(filename,'line',ln,'=> D179 output',','.join(map(str,mapping[ln])),':',*nums)
    assert seen==mapping.keys(),(filename,seen^mapping.keys())
    say(filename,'occurrences',total,'distinct tokens',len(unique),'missing 0')
say('Run level: 1e-9 numerical tolerance before display rounding. No original code imported. Same-model verification; fixed-prefix test, not feedback or upstream evidence.')
say('End check verifier PREREG',sha('PREREG.md'),'weights',sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))
say('PASS numerical and citation checks.')
fout.close()
print('PASS numerical and citation checks; displayed source rows',len(checked),'interval/MDE/sign rows',len(stat_lines))
