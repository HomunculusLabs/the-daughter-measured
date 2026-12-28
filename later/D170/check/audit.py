"""D170-v receipts and decision from replay.py data. Run second, via dpy."""
import sys
sys.dont_write_bytecode=True
import os, re, json, hashlib, math
from pathlib import Path
from datetime import datetime
from collections import Counter
import torch as t

t.set_num_threads(1); t.set_num_interop_threads(1)
assert os.nice(0)>=15
src=Path('../20261227-burn-D170'); weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
def text(f):return (src/f).read_text(encoding='utf-8')
def digest(buf):return hashlib.sha256(buf).hexdigest()
def sha(f):return digest(f.read_bytes())
log=text('output.txt'); L=['']+log.splitlines()
assert sha(src/'output.txt')=='5d2a694cc1760646c1d0e0aadfbc89f9b29bfe8dcb9f349a5b344886e30e774c'
report=[]
def emit(*a): report.append(' '.join(map(str,a)))
replay=Path('replay.txt').read_text();assert replay.endswith('FULL REPLAY OK\n')
assert sha(Path('rebuilt.jsonl')) in replay and sha(Path('replay.py')) in replay
assert sha(Path('PREREG.md')) in replay
emit('D170-v | independent verification |',datetime.now().astimezone().isoformat())
emit('Verifier audit.py sha256',sha(Path('audit.py')))
emit(replay)
emit('ARTIFACT INTEGRITY')
for p in (weights/'model.safetensors',weights.parent.parent/'daughter.py',weights/'config.json',*(src/f for f in ('PREREG.md','analyze.py','sample.py','explain.py','POSTHOC.md','poem.txt','pages.jsonl','pairs.tsv.gz','blocks.tsv','extra.tsv'))):
    h=sha(p); assert h in log
    emit('original receipt',p.name,h,'occurrences',log.count(h))
assert text('sampling.txt') in log
primary=digest(log.split('\nEXPLORATORY D170 |')[0].encode()); assert primary in text('POSTHOC.md') and log.count(primary)==2
emit('primary before addendum',primary)
for f in ('PREREG.md','sample.py','sampling.txt','pages.jsonl','analyze.py','blocks.tsv','POSTHOC.md','explain.py','extra.tsv','output.txt','brief.md','index_line.txt','followups.json'):
    p=src/f; emit('mtime',datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),f,sha(p))
order=['PREREG.md','sample.py','pages.jsonl','analyze.py','blocks.tsv','POSTHOC.md','explain.py','extra.tsv','output.txt','brief.md']
stamps=[(src/p).stat().st_mtime_ns for p in order];assert stamps==sorted(stamps)
emit('Order consistent with registration before sampling and clearly separated post hoc addendum; timestamps are not external attestations.')
records=[json.loads(line) for line in Path('rebuilt.jsonl').read_text().splitlines()]
assert len(records)==48
counts=json.loads(Path('replay_counts.json').read_text())
for k,v in counts.items():assert k+' '+str(v)+'\n' in replay

def contains(line,*parts):
    for p in parts:assert str(p) in L[line],(line,p,L[line])
    emit('checked output',line,L[line])

emit('\nPROTOCOL AND SAMPLE')
contains(12,'48 blocks x (32 target + 32 P + 64 M) = 6144 poems; ~ plus 80 draws at 0.85; seeds 1702710001..1702716144')
contains(20,f"exact replays {counts['direct replays']}",f"probability vectors {counts['stock teacher-forced decisions']}")
assert float(L[20].split()[-1])<1e-9
contains(27,format(counts['wrong center PR shift'],'.9f'))
contains(37,'1536 targets, 1536 P donors, 3072 M donors','2560 rows/cloud; positions 1..80',counts['ledger rows'])
contains(38,'1702720001');contains(39,counts['same current in P'])
for line,k in enumerate(('mark','nl','I','of','stop'),40):
    n=counts['observed '+k];a=counts['matched '+k]; sub=sum(row[k]['n'] for row in records)
    contains(line,f'observed {n} eligible {a} ({100*a/n:.3f}%) in panel {sub}')
eligible_count=counts['matched mark']; allmarks=counts['observed mark']; sizes=[r['mark']['n'] for r in records]
for line,n,k in ((45,eligible_count,'eligible'),(55,allmarks,'all')):
    hits=counts['stop before '+k]
    contains(line,f"n {n} '。' {hits} ({100*hits/n:.3f}%)")
contains(57,f'{eligible_count}/{allmarks} ({100*eligible_count/allmarks:.3f}%)',f'excluded {allmarks-eligible_count}',f'min {min(sizes)} max {max(sizes)}')
contains(58,f"{counts['unchanged E mark']}/{eligible_count}",f"E changed {counts['changed E mark']}",f"{counts['earlier text differs M']}/{eligible_count}")
contains(59,counts['position-matched panel blocks']); contains(61,'10000','1702720002','95%')
for i in range(172,195):assert abs(float(L[i].split()[-1]))<1e-8
contains(195,'2560',f"literal hybrids {counts['study literal total']} through t 80",*[str((a,counts['study literal '+a])) for a in 'PMESJ'])
contains(196,counts['no-op E'],counts['no-op J']);contains(199,'gates PASS')
contains(201,'[75%, 125%]','<50%','>=90%','lower >0')
# The original uses bootstrap multiplicities. Direct indexing of equal-sized
# lists instead; no unnormalized PR differences enter a recovery quotient.
ix=t.randint(48,(10000,48),generator=t.Generator().manual_seed(1702720002))
def draws(x):
    return t.cat((x.mean().reshape(1),x[ix].mean(dim=1)))
def summary(x):
    assert t.isfinite(x).all()
    s=x[1:].sort().values
    def edge(p):
        r=p*(len(s)-1);i=int(r)
        return float(s[i]+(r-i)*(s[i+1]-s[i]))
    return float(x[0]),edge(.025),edge(.975)

def table(key):
    columns={k:t.tensor([r[key][k] for r in records],dtype=t.float64) for k in records[0][key]}
    if key!='post':
        pr=lambda a: columns[a+'_PR']
        columns['G']=100*(pr('P')/pr('N')-1)
        for a in 'NPRMESJ':
            if a+'_PR' in columns: columns[a+'_H']=100*(pr(a)-pr('R'))/pr('N')
    return {k:draws(v) for k,v in columns.items()}
def ratio(x,y):
    _,lo,hi=summary(y)
    if lo<=0<=hi or (y==0).any():return None
    return 100*x/y
verified_stats=Counter()
def compare(line,*vectors):
    # One numerical mean and both confidence bounds for each named measure,
    # compared after rounding to exactly the printed number of places.
    original=L[line]; marks=re.findall(r'-?\d+\.\d+',original)
    assert original.count('UNSTABLE')==sum(v is None for v in vectors)
    calculated=[f for v in vectors if v is not None for f in summary(v)]
    assert len(calculated)==len(marks),(line,marks,calculated)
    for token,z in zip(marks,calculated):
        rendered=f"{z:.{len(token.split('.')[1])}f}"
        assert rendered==token or float(rendered)==float(token)==0,(line,token,rendered)
    assert not verified_stats[line]
    verified_stats[line]=len(marks); emit('recomputed',line,original)

emit('\nRECOMPUTED MEANS AND MARGINAL INTERVALS | original output line and matched values')
Z=table('mark'); G=Z['G']; A=Z['N_A']-Z['P_A']; H=Z['P_H']
compare(66,G)
Q=Z['N_Q']-Z['P_Q'];endpoint=Z['N_part']-Z['P_part']
compare(67,Q,endpoint,ratio(endpoint,Q));compare(68,H,ratio(H,G))
for i,a in enumerate('NPRMESJ'):
    compare(69+i*2,Z[a+'_PR'],Z[a+'_H'])
    compare(70+i*2,Z[a+'_A'],Z[a+'_raw'],Z[a+'_dist'])
checks={}
for first,metric,ref in ((84,'A','N'),(91,'A','R'),(98,'raw','N'),(105,'H','R'),(112,'dist','N')):
    def loss(arm):
        v=Z[arm+'_'+metric]
        return v if metric in ('dist','H') else Z[ref+'_'+metric]-v
    total=loss('P'); compare(first,total)
    recoveries={}
    for offset,arm in enumerate('MESJ',1):
        removed=total-loss(arm); value=ratio(removed,total)
        compare(first+offset,loss(arm),removed,value)
        recoveries[arm]=summary(value)
    compare(first+5,ratio(loss('E')-loss('M'),total))
    if first in (84,105): checks[metric]=recoveries
allz=table('all');part=allz['N_part']-allz['P_part']
compare(120,allz['N_A']-allz['P_A'],allz['N_raw']-allz['P_raw'])
compare(121,part,ratio(part,allz['N_Q']-allz['P_Q']))
compare(122,allz['R_PR'],allz['P_H'],ratio(allz['P_H'],allz['G']))
for i,key in enumerate(('nl','I','of','stop')):
    first=127+11*i;x=table('mark_'+key);y=table(key)
    total=sum(r[key]['n'] for r in records); assert all(r[key]['n']==r['mark_'+key]['n']>=2 for r in records)
    contains(first,f'{total} per side in 48 blocks; 0 omitted')
    def effects(panel,a):
        if a=='N':return panel['N_A']-panel['P_A'],panel['P_H']
        return panel[a+'_A']-panel['P_A'],panel['P_H']-panel[a+'_H']
    for j,panel in enumerate([x,y]):
        D,K=effects(panel,'N');base=first+3*j+1
        compare(base,D,K,ratio(K,panel['G']))
        for offset,a in enumerate('ME',1):
            d,k=effects(panel,a)
            compare(base+offset,d,ratio(d,D),k,ratio(k,K))
    for j,a in enumerate('NME',7):
        compare(first+j,*(l-r for l,r in zip(effects(x,a),effects(y,a))))
post=table('post')
for i,k in enumerate(('both','mixed','neither','pr'),217):compare(i,post[k])
def count(k):return sum(r['post'][k] for r in records)
ins,c,orig=[count(k) for k in ('inserted','collision','original')]
contains(222,f'{c}/{eligible_count}',f'Of {ins} inserted',f'after separator {c}',f'vs {orig} ')
for first,k in ((223,'pr'),(226,'angle')):
    compare(first,post[k])
    for i,grp in enumerate(['C_','O_'],1):
        v=post[grp+k];compare(first+i,v,ratio(v,post[k]))
assert float(L[229].split()[-1])<1e-8
emit('Compared',verified_stats.total(),'decimal estimates/bounds in',len(verified_stats),'output lines; no discrepancies.')

emit('\nDECISION AND PRECISION')
assert min(sizes)>=2 and eligible_count/allmarks>=.90 and all(summary(v)[1]>0 for v in (G,A,H))
status={}
for metric,q in checks.items():
    act=[q[a][1:] for a in 'ME']; neg=[q[a][2] for a in 'SJ']
    passed=all(lo>=75 and hi<=125 for lo,hi in act) and max(neg)<50
    contradicted=any(lo>125 or hi<75 for lo,hi in act)
    status[metric]='PASS' if passed else ('CONTRADICTED' if contradicted else 'UNRESOLVED')
    emit(metric,status[metric],'largest sham upper limit',max(neg),'active intervals',act)
    for a in 'ME':
        lo,hi=q[a][1:]; emit('metric',metric,'arm',a,'interval width pp',hi-lo,'lower vs 75',lo-75,'lower vs 125',lo-125,'upper vs 125',hi-125)
assert status=={'A':'PASS','H':'CONTRADICTED'}
contains(202,'all prerequisites True');contains(203,'A PASS');contains(204,'H CONTRADICTED')
contains(208,'D170 PARTIALLY SUPPORTED 1/2'); contains(233,'D170 PARTIALLY SUPPORTED 1/2')
emit('The edit PR interval clears the rejection boundary narrowly under the specified marginal bootstrap. This is not simultaneous coverage or proof of a history length. The shams rule out recovery of the stated magnitude by an unconditioned switch or edit.')

# Routing table for the brief/index/follow-up: each numeric token in order,
# with its actual supporting source line (no searching for accidental digits).
brief={2:[1],4:[1],8:[208,208],10:[12,12,12,12,12,12,37,37,37],12:[57,57,57,45,55,58,58,58,58],
       18:[70,69],19:[72,71],20:[76,75],21:[78,77],22:[74,73],24:[84,66,68,61,61],
       28:[85]*3+[106]*3,29:[86]*3+[107]*3,30:[87]*3+[108]*3,31:[88]*3+[109]*3,
       33:[201,201,201,92,93,121,122],39:[127,132,133,131,128],40:[138,143,144,142,139],
       41:[149,154,155,153,150],42:[160,165,166,164,161],44:[129,130,134,134,134],
       46:[20,20,195],50:[113,114],52:[220,217,218,219],54:[222,222,222,224,225]}
idx={1:[208,208,208,57,85,106,86,107,107,107]}
fu={4:[208,86,107,222,222,222]}
emit('\nNUMBER CROSSWALK: document line | value -> original output.txt line')
for f,mapping in [('brief.md',brief),('index_line.txt',idx),('followups.json',fu)]:
    total=0;seen=set()
    for lineno,ln in enumerate(text(f).splitlines(),1):
        nums=re.findall(r'[-+]?\d+(?:\.\d+)?',ln)
        if not nums:continue
        seen.add(lineno); sources=mapping[lineno]
        assert len(nums)==len(sources),(f,lineno,nums,sources)
        for token,source in zip(nums,sources):
            assert re.search(r'(?<!\d)'+re.escape(token)+r'(?!\d|\.\d)',L[source]),(f,lineno,token,L[source])
        emit(f,lineno,' | ',' '.join(n+'->'+str(s) for n,s in zip(nums,sources)))
        total+=len(nums)
    assert seen==set(mapping)
    emit(f,total,'numeric tokens supported')
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D170')
assert re.findall(r'^## (.+)$',text('brief.md'),re.M)==['Verified','What it means','Open questions']
assert len(text('index_line.txt').splitlines())==1
ideas=json.loads(text('followups.json'));assert len(ideas)==1 and set(ideas[0])=={'title','goal'}
emit('Design: blocks include both private donor pools. Prompt excluded as a scored row. Pairings regenerate exactly. All arms and trimmed controls use the same base and recompute the global center. Controls have no separate claim of equivalence. The supplemental split is descriptive, signs and full-stop incidents agree; the proposal poses a fresh causal test, not a result.')
emit('The archived output and all conclusions support filing unchanged. Verifier PASS.')
assert sha(weights/'model.safetensors') in replay and sha(src/'PREREG.md') in replay
emit('FINAL model.safetensors',sha(weights/'model.safetensors'))
Path('output.txt').write_text('\n'.join(report)+'\n')
for line in report:
    if any(needle in line for needle in ['Compared','numeric tokens','active intervals','D170 PARTIALLY','Verifier PASS','FINAL model','recomputed 107 ']):print(line)
