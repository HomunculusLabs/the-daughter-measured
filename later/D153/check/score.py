"""D153-v. Gates from independent replay.py rows, plus a source-line ledger.
Run with 20261227/dpy score.py from this verification directory.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict,Counter
import csv, statistics as st, json, math, re, hashlib
import torch
torch.set_num_threads(1)
here=Path.cwd(); assert here.name=='20261227-burn-D153-v'
target=here.parent/'20261227-burn-D153'
old=here.parent/'20261225-burn-D15-repl.cut1'
report=(target/'output.txt').read_text(); ref=report.splitlines()
dump=[]
def log(*s):
    text=' '.join(map(str,s));dump.append(text);print(text,flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(x):return [float(t[x[1]]) for t in rows[x[0]]]
def interval(v):
    mean=st.fmean(v); se=st.stdev(v)/math.sqrt(len(v))
    return mean,mean-1.96*se,mean+1.96*se

def show(g,k,sample=None):
    y=sample if sample is not None else data((g,k)); mid,lo,hi=interval(y)
    log(g,k,'n='+str(len(y)),f'log={mid:+.8f} [{lo:+.8f}, {hi:+.8f}]',f'factor={math.exp(mid):.6f} 95% [{math.exp(lo):.6f}, {math.exp(hi):.6f}]')
    return mid,lo,hi

assert 'END MODEL REPLAY PASS' in Path('output.txt').read_text()
assert sha(Path('recomputed.jsonl')) in Path('output.txt').read_text()
assert json.loads(Path('source_manifest.json').read_text())=={p.name:sha(p) for p in target.iterdir()}
log('D153-v statistical crosscheck | score.py',sha(Path(__file__)))
rows=defaultdict(list)
for line in open('recomputed.jsonl'):
    table,meta,z=json.loads(line)
    rows[table].append(meta|z)
rows['matched']=rows['pairs'];rows['replayed']=rows['anchor']
with (old/'donor_slots.tsv').open() as f:
    for r in csv.DictReader(f,delimiter='\t'):
        j=float(r['delta_joint']);t=float(r['delta_token'])
        rows['archived'].append(dict(J=j,T=t,R=j-t))
rows['same absolute position']=[r for r in rows['matched'] if r['endpoint_index']==r['k']]
for r in rows['direct']:r['left_cut_minus_off']=r['F_cut']-r['F_off']
log('n:',{k:len(v) for k,v in rows.items()})
log('direct sign counts',dict(Counter(x['follower'] for x in rows['direct'])))
# Match the whole displayed empirical line, not only a rounded factor.
calcs={}; tags=Counter()
for line in ref:
    match=re.match(r'^(archived|replayed|literal|strict|direct|matched|same absolute position) (\w+) n=(\d+) log=',line)
    if not match:continue
    g,k,n=match.groups(); y=data((g,k)); assert len(y)==int(n);tags[g]+=1
    mu,l,h=show(g,k);calcs[g,k]=mu,l,h
    f=f'{g} {k} n={n} log={mu:+.8f} [{l:+.8f}, {h:+.8f}] factor={math.exp(mu):.6f} 95%'
    ci=f'[{math.exp(l):.6f}, {math.exp(h):.6f}]'
    if 'MDE80' in line:
        v=2.8*st.stdev(y)/math.sqrt(len(y));pos=sum(z>0 for z in y)
        expected=f'{f} CI {ci} positive={pos}/{n} MDE80_log={v:.6f}'
    else: expected=f'{f} {ci}'
    assert expected==line,(line,expected)
assert tags=={'archived':3,'replayed':3,'literal':3,'strict':3,'direct':26,'matched':25,'same absolute position':5},tags
log('empirical effect/interval rows, MDEs and sign counts checked',sum(tags.values()),dict(tags))
# Confirm the published design illustration against the full generated strings.
first=rows['matched'][0]
assert (first['previous_index'],first['h'])==(2,2)
charpair=[]
for db,seed,key,firstseed in [('fresh','seed','endpoint_index',1530867001),('bank','control','k',1530870001)]:
    x=(target/(db+'.txt')).read_text().splitlines()[first[seed]-firstseed][:first[key]]
    assert x in ref[143] and '`'+x+'`' in (target/'brief.md').read_text()
    charpair.append(x)
assert charpair==['~盈盈。聲','~雨盈盈，']
assert first['donor_A']+first['donor_B']=='曾酒' and first['previous']=='盈'
log('first pair',*charpair,'cue',first['previous'],'donors',first['donor_A'],first['donor_B'],'rows',first['row_A'],first['row_B'])
# Balance and contrasts. Report normalized slot mass independently of logits.
endpos=data(('matched','endpoint_index')); ctrlpos=data(('matched','k'));gaps=data(('matched','position_gap'))
line=f"balance means: end j {st.fmean(endpos):.3f} control k {st.fmean(ctrlpos):.3f} abs gap {st.fmean(gaps):.3f} median gap {st.median(gaps):.3f} pointer lag both {st.fmean(data(('matched','pointer_lag'))):.3f}; equal positions {gaps.count(0)}; original cue varieties {len(set(r['previous'] for r in rows['matched']))}"
assert line in report;log(line)
log('Verifier-only wording diagnostic, fixed weights, stock softmax slot mass BEFORE combining labels & applying sampler temperature:')
for g,prefix in [('direct',''),('matched','end_'),('matched','nonfinal_')]:
    show(g,prefix+'slot_factor_log'); w=data((g,prefix+'normalized')); m,l,h=interval(w)
    log(g,prefix,'mean slot probability difference (matching minus opposite)',f'{m:+.9f} [{l:+.9f}, {h:+.9f}]')
for drug,raw in [('F_cut','loss'),('F_off','off_loss'),('F_retag','value')]:
    f=data(('direct','F'));v=data(('direct',raw)); frac=math.fsum(v)/math.fsum(f)
    log('direct',drug,'fraction removed',f'{frac:.3%}')
    assert f'direct {drug} share of mean net F removed {frac:.3%}' in report
    if raw!='value':
        width=1.96*st.stdev([x-frac*y for x,y in zip(v,f)])/math.sqrt(len(v))/st.fmean(f)
        text=f'{raw} {frac:.3%} 95% [{frac-width:.3%}, {frac+width:.3%}]'
        assert text in report;log('post hoc ratio',text)
assert f"direct fixed/raw net log share {st.fmean(f)/calcs['direct','R'][0]:.3%}" in report
ps={}
for name in ('F','loss'):
    dav=data(('label_null',name)); obs=calcs['direct',name][0]
    ps[name]=(1+sum(d>=obs for d in dav))/(1+len(dav))
    detail=f'shuffled {name} {len(dav)} family re-deals log [min {min(dav):+.8f}, max {max(dav):+.8f}], mean {st.fmean(dav):+.8f}; factor range [{math.exp(min(dav)):.6f}, {math.exp(max(dav)):.6f}] vs {math.exp(obs):.6f}; p={ps[name]:.3f}'
    assert detail in report;log(detail)
f=torch.tensor(f,dtype=torch.float64)
# Sign calibration expressed via the second moment, not a call to the original estimator.
signbits=torch.randint(0,2,(500,f.numel()),generator=torch.Generator().manual_seed(1530862002))
means=((2*signbits-1).double()@f)/len(f)
se=((f.square().mean()-means.square())/(len(f)-1)).sqrt()
neg=int((means>1.96*se).sum());pos=int((means+math.log1p(.01)>1.96*se).sum())
log('independent sign-flip check',f'{neg}/500 null, {pos}/500 after synthetic 1.01')
assert f'null {neg}/500 synthetic F x1.01 {pos}/500' in report
# Use paired whole-unit multinomial counts, order-statistic interpolation as in log.
for g,seed,names in [('strict',1530862003,'J T R'),('direct',1530862004,'F loss fixed_half off_test cut_test'),('pairs',1530862005,'diff_loss end_value_gain nonfinal_value_gain end_score nonfinal_score')]:
    arr=torch.tensor([data((g,q)) for q in names.split()],dtype=torch.float64).T
    n=len(arr);picks=torch.randint(0,n,(2000,n),generator=torch.Generator().manual_seed(seed))
    wt=torch.zeros(picks.shape,dtype=torch.float64).scatter_add_(1,picks,torch.ones_like(picks,dtype=torch.float64))
    sims=(wt@arr/n).sort(0).values
    def percentile(q):
        v=q*(len(sims)-1); f=math.floor(v); return sims[f]+(v-f)*(sims[f+1]-sims[f])
    for name,lo,hi in zip(names.split(),percentile(.025).tolist(),percentile(.975).tolist()):
        detail=f'bootstrap {g} {name} 95% log limits [{lo:+.8f}, {hi:+.8f}] factor [{math.exp(lo):.6f}, {math.exp(hi):.6f}]'
        assert detail in report;log(detail)
    log('whole-unit resamples',len(sims),'seed',seed)
# Apply the original gates (mean log endpoints). No rounded-factor decisions.
oldR=calcs['archived','R'][0];low,high=oldR-.005,oldR+.005
log('anchor band',f'{low:+.8f} {high:+.8f}');assert f'[{low:+.8f}, {high:+.8f}]' in report
A=all(calcs[g,q][1]>0 for g in ('literal','strict') for q in ('J','R','T')) and all(low<calcs[g,'R'][1] and calcs[g,'R'][2]<high for g in ('literal','strict'))
B=min(calcs['direct',q][1] for q in ('F','fixed_half'))>0 and ps['F']<=.01 and neg<=50 and pos>=400
C=max(calcs['direct',q][2] for q in ('cut_test','off_test'))<0 and ps['loss']<=.01
D=len(rows['matched'])>=512 and min(calcs['matched',q][1] for q in ('diff_loss','end_value_gain','nonfinal_value_gain','end_score','nonfinal_score'))>0
log('registered D153 gates A B C D',A,B,C,D,'passed',str(sum([A,B,C,D]))+'/4')
assert A and B and C and D and 'D153 VERDICT SUPPORTED 4/4' in report
# Exhaustive line-bound number ledger (numbers in identifiers included). All empirical source lines
# above were independently reproduced, with design/identifier references checked separately.
refs={'brief.md':{2:[1],4:[1],8:[128,83],10:[8,144],12:[49,55],16:[18,19,20],17:[50,51,52],18:[53,54,55],20:[9,16,17,27,35],24:[36,59,60,62],28:[63],29:[64],30:[65],32:[82,83,66,67,45,46,48],36:[40,112,115],40:[96,97,99],41:[100,101,103],43:[106,141]},'index_line.txt':{1:[128,55,60,64,83,65]},'followups.json':{4:[1,60,64]}}
ledger=['file\tline\tvalue\tD153_output_lines']
for path,anchors in refs.items():
    text=(target/path).read_text(); count=0
    for num,line in enumerate(text.splitlines(),1):
        for number in re.findall(r'[+]?\d+(?:\.\d+)?(?:/\d+|%)?',line):
            lines=[str(h) for h in anchors.get(num,[]) if number in ref[h-1]]
            assert lines,(path,num,number)
            ledger.append(f'{path}\t{num}\t{number}\t'+','.join(lines));count+=1
    assert f'{path} numbers in output: {count} missing=[]' in (target/'checks.txt').read_text()
    log(path,'tokens',count,'missing=0')
Path('ledger.tsv').write_text('\n'.join(ledger)+'\n')
log('line-bound ledger',len(ledger)-1,'numeric occurrences checked. ledger.tsv',sha(Path('ledger.tsv')))
assert len((target/'index_line.txt').read_text().splitlines())==1
src=(target/'brief.md').read_text(); assert src.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D153')
assert re.findall('^## (.+)$',src,re.M)==['Verified','What it means','Open questions']
fup=json.loads((target/'followups.json').read_text());assert len(fup)<=2 and all(set(x)=={'goal','title'} and all(isinstance(v,str) and v.strip() for v in x.values()) for x in fup)
oldcells=[f'{math.exp(calcs["archived",s][0]):.6f}' for s in ('J','T','R')]
assert all(v in (old/'output.txt').read_text() for v in oldcells)
log('D153',old.name,'J T R',*oldcells,'(from unrounded paired logs)')
log('D153 SUPPORTED',str(sum([A,B,C,D]))+'/4','reproduced. Structure and follow-up schema checked. SOURCE UNCHANGED.')
assert json.loads(Path('source_manifest.json').read_text())=={p.name:sha(p) for p in target.iterdir()}
with Path('output.txt').open('a') as f: print('\n'.join(dump),file=f)
