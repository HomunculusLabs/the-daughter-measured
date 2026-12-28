"""D189-v part II: over the independent replay, with original seeds for direct comparison."""
import sys
sys.dont_write_bytecode=True
import csv, json, hashlib, os, math, re
from pathlib import Path
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64)
assert t.get_num_threads()==1
src=Path('../20261227-burn-D189'); old=src.with_name('20261227-burn-D120')
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
file=Path('output.txt'); before=file.read_text()
assert 'REPLAY PASS' in before and sha('replay.json') in before
# Append atomically at the end of a successful run.
messages=[]
def report(*items):messages.append(' '.join(map(str,items)))
text=(src/'output.txt').read_text(); rows=text.splitlines()
report('\nD189-v | inference on new implementation | resample.py sha256',sha('resample.py'))
report('torch',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
for p in src.iterdir():
    if p.is_file(): assert f'{p} {sha(p)}' in before

def read(fp):
    with fp.open() as f:return list(csv.DictReader(f,delimiter='\t'))
raw=json.loads(Path('replay.json').read_text()); P,V=({key:t.tensor(data) for key,data in raw[role].items()} for role in ['page','vocab']); del raw
names=[r['a']+r['b'] for r in read(src/'matches.tsv')]; n=P['slots'].numel(); k=len(names)
assert n==1536 and k==56
for key,v in V.items(): assert abs(float(v.sum()-P[key].sum()))<1e-7

def draw(seed,limit,dims):return t.randint(limit,dims,generator=t.Generator().manual_seed(seed))
# Bincount each bootstrap sample, retaining all columns and the same draws for ratios.
copies=t.stack([t.bincount(r,minlength=n) for r in draw(1892702,n,(4000,n))]).double()
assert (copies.sum(1)==n).all()
weights=t.cat([t.ones(1,n),copies]); free=list(P)
res=dict(zip(free,(weights@t.stack(list(P.values())).T).T)); del weights,copies
# Null via sums of *flipped* pair totals, not independent slot signs.
flips=(1-draw(1892703,2,(19999,k))).double()
assert set(flips.unique().tolist())=={0,1}
report('Intervals: 95% paired percentile bootstrap; 4000 whole poem-pair resamples seed 1892702. Label swaps: 19999 shared panel flips seed 1892703 plus observed; p+ <=0.05 and positive lower interval required.')
summary=read(src/'summary.tsv'); assert len({row['label'] for row in summary})==len(summary)
# Build the expected set rather than trusting the file to be complete.
labels={a for a in V if a.count('.')==2}
for pane in ['all','twins','strict']:
    for r in ['qk','pos','red']:
        for drop in ['word','tags','rest']:labels.add(f'{pane}.{r}.without_{drop}')
    for c in ['qk-red','qk-pos','red-pos']:
        for field in ['total','final','word','tags','rest','resid','pp','residPP']:labels.add(f'{pane}.{c}.{field}')
assert {q['label'] for q in summary}==labels

def fetch(d,label):
    pane,route,stat=label.split('.')
    if '-' in route:
        one,two=route.split('-');return d[f'{pane}.{one}.{stat}']-d[f'{pane}.{two}.{stat}']
    if stat.startswith('without_'):
        return d[f'{pane}.{route}.total']-d[f'{pane}.{route}.{stat[8:]}']
    return d[label]

def percentile(data,p):
    # Linear interpolant over order statistics.
    x=p*(len(data)-1); j=math.floor(x); return float(data[j]+(data[j+1]-data[j])*(x-j))

def interval(z):
    assert t.isfinite(z).all(); y=z[1:].sort().values
    return float(z[0]),percentile(y,.025),percentile(y,.975)

vals={}; passed={}; maxdiff=0; estimates={}
for row in summary:
    name=row['label']; den=res[name.split('.')[0]+'.n']; assert (den>0).all()
    z=fetch(res,name)/den; vals[name]=z
    estimate,lo,hi=interval(z); contrib=fetch(V,name)/den[0]
    assert abs(float(contrib.sum())-estimate)<1e-10
    null=estimate-2*(flips@contrib)
    p=(1+int((null>=estimate-1e-11).sum()))/(1+len(flips)); absp=(1+int((abs(null)>=abs(estimate)-1e-11).sum()))/(1+len(flips))
    ref=null.sort().values
    q1,q95,q2=[percentile(ref,v) for v in [.025,.95,.975]]
    found=[estimate,lo,hi,p,absp,q1,q95,q2]; out=[float(row[key]) for key in ['obs','lo','hi','p_upper','p_abs','null025','null950','null975']]
    e=max(abs(a-b) for a,b in zip(found,out)); assert e<1e-9 and found[3:5]==out[3:5],(name,e,found,out)
    estimates[name]=found; passed[name]=lo>0 and p<=.05; maxdiff=max(e,maxdiff)
    formatted='%-34s %+.5f [%+.5f, %+.5f] p+=%.5f pAbs=%.5f null95=%+.5f null2.5..97.5=[%+.5f, %+.5f]'%(name,estimate,lo,hi,p,absp,q95,q1,q2)
    assert formatted in text,formatted
    if name.split('.')[1] in ('qk','pos') or name.endswith(('.total','.final','.word')):report(formatted)
report('Summary verified',len(summary),'rows; max absolute error vs unrounded summary.tsv','%.10g'%maxdiff,'all randomized ranks identical and printed output exact')

def required(line):
    assert line in rows,line
    report(line)
# Leave-out and split halves recomputed on fresh summaries.
for pane in ['all','twins','strict']:
    for route in ['qk','pos','red']:
        root=pane+'.'+route+'.'
        for field in ['total','final','resid','pp','residPP']:
            key=root+field; count=pane+'.n'
            l=[]; hit=0
            for i in range(k):
                if V[count][i]>0:
                    not_i=t.arange(k)!=i
                    l.append((float(V[key][not_i].sum()/V[count][not_i].sum()),names[i]))
                    hit+=int(V[key][i]>0)
            h=[float(P[key][sl].sum()/P[count][sl].sum()) for sl in [slice(n//2),slice(n//2,None)]]
            required('ROBUST %-26s LOO [%+.5f (%s), %+.5f (%s)] positive %d/%d informative; seed halves %+.5f %+.5f'%(key,*min(l),*max(l),hit,int((V[pane+'.active']>0).sum()),*h))

def ratio(label,num,den):
    assert (vals[den]>0).all()
    pt,lo,hi=interval(vals[num]/vals[den]); required('RATIO %-34s %+.5f [%+.5f, %+.5f]'%(label,pt,lo,hi))
    if '.red.' not in label:required('Percentage %-34s %.2f%% [%.2f%%, %.2f%%]'%(label,pt*100,lo*100,hi*100))
    return lo,hi
votes=[]
for pane in ['all','twins','strict']:
    for route in ['qk','pos','red']:
        root=f'{pane}.{route}.'
        linear=ratio(root+'resid/total',root+'resid',root+'total')
        balanced=ratio(root+'residPP/pp',root+'residPP',root+'pp')
        ratio(root+'final/total',root+'final',root+'total')
        A=passed[root+'total'] and passed[root+'pp']; B=passed[root+'final']
        C=A and B and max(abs(q) for q in linear+balanced)<.20
        fail=A and any((low>.20 or high<-.20) for low,high in [linear,balanced])
        required(f"TEST {pane} {route} A {A} B {B} C {C} clear_non_erasure {fail} residual+ {passed[root+'resid']} positive_pp_residual {passed[root+'residPP']}")
        if route=='qk' and pane!='strict':votes.append((A,B,C,fail))
        if route!='qk':
            lower,_=ratio(root+'total/qk.total',root+'total',pane+'.qk.total')
            inc=passed[f'{pane}.qk-{route}.total']; required(f'ROUTE {pane} {route} retains_half {lower>.5} positive_stock_increment {inc}')
        if route!='red' and pane!='strict':
            for term in ['total','final']:
                keep=f'{pane}.{route}_keep.{term}'; loss=f'{pane}.{route}_loss.{term}'
                ratio(root+'keep/base.'+term,keep,root+term)
                assert (vals[root+term]-vals[keep]-vals[loss]).abs().max()<1e-9
                required(f'INPUT {pane} {route} {term} retained+ {passed[keep]} loss+ {passed[loss]}')
verdict=('SUPPORTED' if all(v[2] for v in votes) else 'REFUTED' if all(v[3] for v in votes) else 'NO REPLICATION' if not any(v[0] for v in votes) else 'PARTIAL/UNRESOLVED')
required('VERDICT D189 output-final erasure '+verdict)
# Explicitly enumerate all sign vectors on informative twins (not subset-search).
sel=V['twins.active']>0; bits=int(sel.sum()); den=2**bits
qkeys=['twins.qk.'+m for m in ['total','pp','nat','final','resid','residPP']]
blocks=t.stack([V[k][sel] for k in qkeys],dim=1)/V['twins.n'].sum()
ref=blocks.sum(0); ranks=t.zeros(len(qkeys),dtype=t.long)
for offset in range(0,den,16384):
    ints=t.arange(offset,min(offset+16384,den)); bank=((ints[:,None]>>t.arange(bits))&1)*2-1
    ranks+=(bank.double()@blocks>=ref-1e-11).sum(0)
for key,rank in zip(qkeys,ranks.tolist()):
    required('Exact %s one-sided rank %d/%d = %.6f (registered %.5f)'%(key,rank,den,rank/den,estimates[key][3]))
# Calibration: inject directly into each shuffled score vector then *rerank*; no reuse of a fixed power threshold.
report('Calibration: 500 background assignments at seed 1892704, injected aligned mean 0,1,4 millinats; direct reranking of each set.')
random=2.*draw(1892704,2,(500,k))-1.
for pane in ['all','twins']:
    aligned=V[pane+'.xx']/V[pane+'.xx'].sum()
    for stat in ['total','final','resid']:
        label=pane+'.qk.'+stat
        bg=random*(V[label]/V[pane+'.n'].sum()); fires=[]
        for amp in [0,1,4]:
            z=bg+amp*aligned
            assert (z.sum(1)-bg.sum(1)-amp).abs().max()<1e-10
            nwin=0
            for section in z.split(50):
                # Any nonpositive subset sum contributes to the upper rank, including ties.
                ranks=1+((flips@section.T)<=5e-12).sum(0)
                nwin+=int((ranks/(len(flips)+1)<=.05).sum())
            fires.append(nwin)
        required('CAL %-21s at 0,1,4: %d/500 %d/500 %d/500'%(label,*fires))
# Old widths quoted for planning precision. Not a power calculation for erasure.
for low,high,obs in [(.09830,.13745,.11783),(.08251,.12319,.10292)]:
    assert '%+.5f [%+.5f, %+.5f]'%(obs,low,high) in (old/'output.txt').read_text()
    pred='%.5f'%((high-low)*.5*math.sqrt(1536/3072)); assert pred in (src/'PREREG.md').read_text()
    report('D120-based approximate balanced half-width (pp)',pred,'relative to planned 20% of',obs)
report('Resampling / labels / ratios / power PASS')
# Context-specific lookup: no large unstructured grep of coincidental substrings.
# Map each numbered brief line to the output rows for that claim, and exactly match signed numbers.
report('2026-12-27 verifier log: initial crosswalk run stopped on unlisted YAML metadata line 2 (daughter-eim1); added its EIM-1 source, no statistical change. Torch warned that NumPy is absent; scripts require only torch and standard library for computation.')
mapbrief={2:[1],4:[1],10:[15],14:[1,13,19,66],20:[82,226],21:[83,227],22:[84,228],23:[85,229],24:[81,225],25:[86,230],27:[490,96,240],31:[517,87,88,89,91],33:[75,517],35:[488,489,510,511],36:[499,225,75,482,483],40:[1,496,100,103,105,244,247],42:[170,171],44:[491,149,147,146,157],48:[19,66,13,67,68,72],49:[14],50:[75,219,222],51:[1,16,17,46,62]}
# Header D number, head identifier, D120, counts vs row IDs and scales included.
number=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')
for f,scope in [('brief.md',mapbrief),('index_line.txt',{1:[1,490,87,88,488,225,496]})]:
    lines=(src/f).read_text().splitlines(); tokens=0
    if f=='brief.md':
        assert lines[0:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
        assert {'## Verified','## What it means','## Open questions'}<=set(lines)
    else:assert len(lines)==1
    for l,line in enumerate(lines,1):
        found=number.findall(line)
        if not found:continue
        refs=scope[l]; source=[rows[j-1] for j in refs]
        eligible={w for r in source for w in number.findall(r)}
        for num in found:assert num in eligible or '+'+num in eligible,(f,l,num,source)
        tokens+=len(found)
        report('crosswalk',f,l,'<- D189/output.txt',','.join(map(str,refs)),':',*found)
    report(f,tokens,'numeric tokens all located in assigned output rows')
    report('checked',f); report('\n'.join(lines))
# Source-only floating maxima require original evaluation order. Keep distinct from independent recomputation.
report('Original gate references (not my rounding maxima):',rows[45].strip(),';',rows[61].strip())
follow=json.loads((src/'followups.json').read_text());assert 0<len(follow)<=2
for item in follow:
    assert set(item)=={'title','goal'} and all(type(s)==str and s for s in item.values())
    assert passed['all.pos_keep.final'] and 'L0H1' in item['goal'] and 'lag>=4' in item['goal']
    report('follow-up source premise: positive all.pos_keep.final; proposal:',item['title'])
report('followups.json validated proposals',len(follow))
model=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'); assert sha(model) in before
report('weights sha256 end',sha(model)); report('RECEIPT PASS: D189, source numerical and artifact checks; registered conclusion',verdict)
with file.open('a') as f:print(*messages,sep='\n',file=f)
for msg in messages:
    if msg.startswith(('Summary verified','TEST ','VERDICT','Exact ','CAL ','brief.md','index_line','RECEIPT ','weights','followups.','Percentage all.qk.','Percentage twins.qk.','Percentage all.pos.total')):print(msg)
