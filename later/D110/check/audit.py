"""D110-v replay: audit the registered estimates, ancillary files, and exact evidence lines."""
import sys
sys.dont_write_bytecode=True
import torch as t
from pathlib import Path
from collections import defaultdict,Counter
from statistics import NormalDist
from hashlib import sha256
import csv,math,json,re,os
import datetime as dt
ROOT=Path('../20261227-burn-D110')
assert Path.cwd().name=='20261227-burn-D110-v'
orig=(ROOT/'output.txt').read_text()
lines=orig.splitlines()
reg,_,extra=orig.partition('\n===== POST HOC')
engine=Path('engine.log').read_text()
def sha(f): return sha256(Path(f).read_bytes()).hexdigest()
def say(*a): print(*a,file=out,flush=True)
def source():
    assert sha('stats.pt') in engine and sha(ROOT/'output.txt') in engine
    assert 'PASS at 1e-9' in engine and 'tolerance 1e-9' in reg
    say('Independent verification of D110 by same-model worker D110-v on 2026-12-27. Source hashes, method, and results below.')
    say(engine)
    say('Audit code',sha('audit.py'))
    verify=(ROOT/'verify.txt').read_text()
    hs=re.findall(r'^([0-9a-f]{64})  (\S+)$',verify,re.M)
    for h,f in hs:
        assert sha(ROOT/f)==h
        say('verified D110',f,h)
    assert set(f for h,f in hs)=={f.name for f in ROOT.iterdir()}-{'check_receipts.py','verify.txt'}
    for f in ('PREREG.md','analyze.py','poem.txt'): assert sha(ROOT/f) in reg
    for f in ('POSTHOC.md',): assert sha(ROOT/f) in extra
    h=sha256(reg.encode()).hexdigest(); assert h in extra
    say('base output matched addendum pin',h)
    w=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
    assert engine.count(w)==2 and reg.count(w)==2
    for f in ['PREREG.md','analyze.py','matched-cells.tsv','POSTHOC.md','contrasts.py','output.txt','brief.md']:
        say('D110 mtime',f,dt.datetime.fromtimestamp((ROOT/f).stat().st_mtime).astimezone().isoformat())
    assert (ROOT/'PREREG.md').stat().st_mtime<(ROOT/'analyze.py').stat().st_mtime<(ROOT/'matched-cells.tsv').stat().st_mtime<(ROOT/'POSTHOC.md').stat().st_mtime<(ROOT/'contrasts.py').stat().st_mtime<(ROOT/'output.txt').stat().st_mtime
    assert re.search('mismatches 0',engine) and re.search('mismatches 0',reg)
    assert (ROOT/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D110')
    assert re.findall('^## (.+)$',(ROOT/'brief.md').read_text(),re.M)==['Verified','What it means','Open questions']
    assert len((ROOT/'index_line.txt').read_text().splitlines())==1
    follow=json.loads((ROOT/'followups.json').read_text()); assert 1<=len(follow)<=2
    assert all(set(o)=={'title','goal'} and all(isinstance(v,str) and v for v in o.values()) for o in follow)
    say('frontmatter, headings, one-line index, followups.json title/goal schema; entries',len(follow))
    # Each token must map to the right results row(s), not merely occur somewhere in the log.
    trace={2:[2],4:[2],12:[4,8,12],14:[12,14],18:[31,33],19:[40,42],20:[49,51],21:[22,24],31:[24,42],32:[25,43],33:[26,44],34:[27,45],36:[4,12,25,43,69,70],38:[10,27,45],42:[134,135,139],44:[136,142,148],45:[144,146,149,151],46:[154,155,161,167,171,178],48:[219,220,221,222],52:[12,82,217],56:[86,95],57:[87,96],58:[88,97],59:[89,98],60:[90,99],62:[84,86,93,95,106],64:[228,229,230],66:[12,108,112,121],70:[5,7,46,105],72:[47],74:[5,8,201]}
    for f,refs in [('brief.md',trace),('index_line.txt',{1:[2,22,24,25,26,27,155,161]}),('followups.json',{4:[2]})]:
        count=0
        for k,r in enumerate((ROOT/f).read_text().splitlines(),1):
            nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?',r)
            if not nums: continue
            assert k in refs,(k,nums)
            domain=' '.join(lines[j-1] for j in refs[k]); missing=[tok for tok in nums if tok not in domain]
            assert not missing,(k,missing,domain)
            say('trace',f,k,'D110 output lines',','.join(map(str,refs[k])),':',' '.join(nums)); count+=len(nums)
        say(f,'exact numeric occurrences',count,'missing 0')
        assert f'{f}: all {count} numeric occurrences' in verify

# Aggregation over whole poem IDs; in matched arms, direct dictionaries keyed on ordered pairs (t,K).
N=3072
normal=NormalDist().inv_cdf(.975)
class Estimate:
    def __init__(self,mu,influence):
        self.mu=mu; self.d=influence
        self.se=float(influence.std(correction=1))*math.sqrt(N)
        self.lo=mu-normal*self.se; self.hi=mu+normal*self.se
    def __sub__(self,other): return Estimate(self.mu-other.mu,self.d-other.d)
    def ci(self,n=4):
        return f'{self.mu:+.{n}f} [{self.lo:+.{n}f}, {self.hi:+.{n}f}]'
    def mde(self): return self.se*(normal+NormalDist().inv_cdf(.8))

def group(rows,names,design=None):
    ix=rows.nonzero().flatten(); p=d['p'][ix]
    if design is None:
        weights=t.ones(len(ix))/len(ix); idx=t.zeros(len(ix),dtype=t.int64)
    else:
        lookup={key:j for j,key in enumerate(design.keys())}
        idx=t.tensor([lookup[keys[j]] for j in ix.tolist()]); denom=t.bincount(idx)
        weights=t.tensor(list(design.values()))[idx]/denom[idx]
    assert abs(float(weights.sum())-1)<1e-12
    stats={}
    for name in names:
        x=d[name][ix].double(); assert x.isfinite().all(),name
        cellmeans=t.bincount(idx,weights=x)/t.bincount(idx)
        contrib=t.bincount(p,weights=weights*(x-cellmeans[idx]),minlength=N)
        assert abs(float(contrib.sum()))<1e-10
        stats[name]=Estimate(float(x@weights),contrib)
    return stats

checks=[]
def testrow(text):
    # At published precision; sign of a rounded zero is not a difference.
    norm=lambda s:re.sub(r'-0\.(0+)(?!\d)',r'+0.\1',s)
    assert norm(text) in norm(reg).splitlines(),text
    checks.append(text);say('recomputed',text)

def counts(tag,mask):
    return f'{tag} periods {int(mask.sum())} poems {len(t.unique(d["p"][mask]))}'

arms=['stock','U','P','R','tilt']
def table(tag,mask,w=None):
    groups=['t','K','depth','gate','off','observed','aolder','Bolder','displaced']+[s+a for a in arms for s in ['prob','B','R','a','m','copy','loss']]
    stats=group(mask,groups,w)
    def v(key):return stats[key].mu
    testrow(counts(tag,mask)+' t %.4f K %.4f depth %.4f gate %.5f OFF %.4f%% observed %.4f%%'%tuple(v(n) for n in groups[:6]))
    for a in arms:
        row=f'{tag} {a} {v("prob"+a):.4f}% '+stats['B'+a].ci()+' %+.4f %.5f %.5f %.5f '%tuple(v(s+a) for s in ['R','a','m','copy'])+stats['loss'+a].ci(5)
        testrow(row)
    testrow(f'{tag} older-only tilt conditional at a {v("aolder"):.5f} B '+stats['Bolder'].ci())
    return stats

def matched(tag,cut):
    a=pop['Y']; b=pop['O']&(d['depth']>=cut)
    y,o=[Counter(keys[i] for i in sel.nonzero().flatten().tolist()) for sel in (a,b)]
    overlap={k:2./(1/y[k]+1/o[k]) for k in sorted(y.keys()&o.keys()) if min(y[k],o[k])>=4}
    total=math.fsum(overlap.values()); w={k:v/total for k,v in overlap.items()}
    with (ROOT/(tag+'-cells.tsv')).open() as f:
        data=list(csv.DictReader(f,delimiter='\t'))
    assert len(data)==len(w)
    maxerr=0.
    for line,(k,val) in zip(data,w.items()):
        assert tuple(int(line[c]) for c in ['t','K','nY','nO'])==(*k,y[k],o[k]); maxerr=max(maxerr,abs(val-float(line['weight'])))
    assert maxerr<1e-15
    has=t.tensor([k in w for k in keys]); na,nb=int((a&has).sum()),int((b&has).sum())
    power=min(na,nb)>=500 and len(w)>=25
    say(tag,'tsv all cell keys and counts correct; max |weight error|',maxerr)
    testrow(f' {tag} exact t,K overlap d>= {cut} cells {len(w)} eligible power {power} Y {na}/{int(a.sum())} O {nb}/{int(b.sum())}')
    young=table(tag+'-Y',has&a,w); old=table(tag+'-O',has&b,w)
    for k in ['t','K']: assert abs(young[k].mu-old[k].mu)<1e-11
    gap=lambda key:young[key]-old[key]
    for arm in arms:
        z=gap('B'+arm); ha=gap('a'+arm)
        testrow(f'{tag} Y-O {arm} B pp {z.ci()} q_open {ha.ci(5)} stock B gap minus this gap pp '+(gap('Bstock')-z).ci())
    e=gap('lossP'); passed=power and young['Bstock'].lo>0 and old['Bstock'].hi<0 and e.lo>0
    testrow(f'{tag} B stock excess over position at opening Y minus O {e.ci(5)} conjunction {passed}')
    def decomposed(g):
        return [100*g['copystock'].mu,g['displaced'].mu,g['Rstock'].mu,g['Bstock'].mu-g['Rstock'].mu,g['Bstock'].mu]
    yvec=decomposed(young); ovec=decomposed(old)
    for label,figs in [('Y',yvec),('O',ovec),('Y-O',[v-u for v,u in zip(yvec,ovec)])]:
        prefix=f'{tag} {label} accounting approx '
        printed=next(row for row in lines if row.startswith(prefix)); vals=list(map(float,printed.split()[-5:]))
        deviation=max(abs(x-y) for x,y in zip(figs,vals)); assert deviation<.002
        say('rounded addendum',printed,'; independently from unrounded prefixes',' '.join(f'{x:+.7f}' for x in figs),'max discrepancy',deviation,'<0.002 pp')
    return passed,gap('Bstock')-gap('Btilt')

def swaps(tag,mask,minimum):
    need=['prior'] if tag=='C-prior' else ['prompt','Han']; tests=['swap','prompt','Han']+(['prior'] if tag=='C-prior' else [])
    names=['stock','q_a','q_b','q_drop','lag_diff','q_pos_drop']+[name for key in tests for name in [key,'q_'+key]]
    if tag=='C-prior': names+=['q_prior_margin','p_prior_margin','excess']
    enough=int(mask.sum())>=minimum
    testrow(counts(tag,mask)+f' min {minimum} enough {enough}')
    stats=group(mask,names)
    for k,e in stats.items(): testrow(f'{tag} {k} {e.ci(5)}')
    base=mask&(d['stock']>0); n=int(base.sum())
    for k in tests:
        lost=int((base&(d[k]<=0)).sum())
        testrow(f'{tag} {k} individual positives lost {lost}/{n} = {100*lost/n:.3f}% stock minus arm pp '+(stats['stock']-stats[k]).ci())
        if k!='swap': testrow(f'{tag} {k} minus swap pp '+(stats[k]-stats['swap']).ci())
    gate=stats['q_drop'].lo>.05
    passed=enough and gate and min(stats[k].lo for k in need+['stock'])>0 and stats['swap'].hi<0 and all((stats[k]-stats['swap']).lo>0 for k in need) and ('prior' not in need or stats['excess'].lo>0)
    testrow(f'{tag} q_a-q_b sensitivity {gate} conjunction {passed}')
    precision(tag+' swap mean vs zero (pp)',stats['swap']);precision(tag+' q_a-q_b',stats['q_drop'])
    return passed

def precision(label,e):
    say('precision',label,'estimate',e.ci(6),'cluster SE %.6f local Gaussian MDE80 %.6f'%(e.se,e.mde()))

def main():
    global d,pop,keys
    source(); t.set_default_dtype(t.float64);t.set_num_threads(1)
    d=t.load('stats.pt',weights_only=True,map_location='cpu')
    assert int(d['p'].min())==0 and int(d['p'].max())==N-1
    dep=d['depth']; internal=d['internal']; early=(dep>=1)&(dep<=5); late=dep>=41
    assert int(dep.min())>=1 and int(dep.max())<=79
    keys=list(zip(d['t'].tolist(),d['K'].tolist()))
    pop={'E':early,'prompt':early&(d['a']==0),'Y':early&internal,'X':early&~internal&(d['a']>0),'O':~early&internal,'late':late}
    testrow(f'R nonzero shifts {int((d["t"]-1).sum())} t=1 identity rows {int((d["t"]==1).sum())} identity checks {len(dep)}')
    testrow(f'TEST ONLY periods {len(dep)} E d=1..5; Y last 。~; X other internal; O last 。~ d=6..79; late d=41..79 all')
    for age in range(1,6):
        h=dep==age; row=' '.join(str(int((h&pop[k]).sum())) for k in ['prompt','Y','X','E'])
        testrow(f'depth {age} {row} {d["Bstock"][h].mean():+.4f}')
    tabs={k:table(k,v) for k,v in pop.items()}
    say('Power diagnostic (not a verdict criterion): local two-sided Gaussian 80% MDE = SE × (z.975+z.80), using clustered SE at observed variance, not prospective joint power. Intervals are marginal, calibrated tilt and match weights held fixed.')
    reversals=[]
    for groupname in ['E','Y']:
        gr=tabs[groupname]; assert gr['Bstock'].lo>0
        for c in ['U','P','R']:
            gate=gr['loss'+c].lo>.05
            label='WEAK' if not gate else 'REVERSED' if gr['B'+c].hi<0 else 'RETAINED' if gr['B'+c].lo>0 else 'UNRESOLVED'
            testrow(f'A {groupname} {c} sensitivity {gate} {label} paired stock minus arm pp '+(gr['Bstock']-gr['B'+c]).ci())
            reversals.append(label=='REVERSED'); precision(groupname+' '+c+' B pp',gr['B'+c]); precision(groupname+' '+c+' lost opening share',gr['loss'+c])
    B,gap=matched('matched',6); matched('strict',41)
    y=pop['Y']; donor=d['b']>=0; second=d['j']>=0; both=y&donor&second; prior=d['old']>=0; no=both&~prior
    testrow(f'C swap inventory Y {int(y.sum())} no donor {int((y&~donor).sum())} donor but no other Han {int((y&donor&~second).sum())} full {int(both.sum())} without prior 。~ on full {int(no.sum())}')
    c1=swaps('C-main',both,500);c2=swaps('C-prior',both&prior,300)
    for arm in ['stock','swap','prompt','Han']:
        actual=float(d[arm][no].mean()); visible=next(r for r in lines if r.startswith(f'no-prior {arm} B pp approx'))
        assert abs(actual-float(visible.split()[5]))<.001
        say('no-prior true prefix mean %+.8f vs'%actual,visible)
        if arm!='stock':
            base=no&(d['Bstock']>0); lost=int((base&(d[arm]<=0)).sum()); n=int(base.sum())
            phrase=f'no-prior {arm} positives lost {lost}/{n} {100*lost/n:.3f}%'; assert phrase in extra; say(phrase)
    Y=tabs['Y']; testrow('D calibrated tilt test Y B pp '+Y['Btilt'].ci()+' stock minus tilt pp '+(Y['Bstock']-Y['Btilt']).ci()+' conditional q_open loss '+Y['losstilt'].ci(5))
    testrow('D matched stock gap minus tilt gap pp '+gap.ci()+f' positive {gap.lo>0}')
    testrow(f'A all {len(reversals)} reversal + sensitivity gates {all(reversals)} B {B} C-main {c1} C-prior {c2}')
    assert any(reversals) and not all(reversals) and Y['Bstock'].lo>0 and tabs['E']['Bstock'].lo>0
    testrow('D110 registered verdict for native routing: PARTIALLY SUPPORTED')
    say('independently regenerated display rows at published precision',len(checks),'including depth, cluster intervals, gates, priors, sampling, and paired contrasts.')
    say('Numerics: reporting precision compared, not a claim of bitwise-identical arithmetic. Original logged drift',lines[200],'; verifier using independent scoring and summation:',next(line for line in engine.splitlines() if 'raw gate (unchanged)' in line))
    say('D110 source unchanged at close',sha(ROOT/'output.txt')); assert engine.count(sha(ROOT/'output.txt'))==2
    say('D110-v all numerical, integrity and trace assertions PASS.')
    print('PASS; reproduced',len(checks),'results rows; see output.txt')
if __name__=='__main__':
    with open('output.txt','w') as out: main()
