"""D144-v: independent audit of the saved tables after replay.py. Invoke via dpy audit.py."""
import sys, os, csv, gzip, hashlib, json, re, math
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
here=Path.cwd(); assert here.name=='20261227-burn-D144-v' and here==Path(__file__).resolve().parent
os.environ['TMPDIR']=str(here)
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_grad_enabled(False)
root=here.parent/'20261227-burn-D144'; wd=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
repl=Path('replay.txt').read_text(); assert repl.endswith('REPLAY PASS\n')
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
for f in root.iterdir(): assert f'D144 {f.name} {sha(f)}' in repl
vocab=json.loads((wd/'config.json').read_text())['vocab']; idof=vocab.index
freeze=json.loads((root/'freeze.json').read_text()); specs=freeze['specs']; targets=freeze['chars']
# freeze.json sorts keys; compare the output in the actual table's column order.
with gzip.open(root/'natural.tsv.gz','rt') as inp:
    names=[item[:-2] for item in inp.readline().strip().split('\t')[4::2]]
assert sorted(names)==sorted(specs)
output=(root/'output.txt').read_text().splitlines()
logfile=open('output.txt','w',buffering=1); logfile.write(repl)
def log(*a): print(*a,file=logfile)
log('audit.py',sha('audit.py'),'identical source artifact digests at replay and reanalysis')
log('Registered tests on fresh seeds. Independently recalculate statistics using the table rows that replay.py compared against stock.')

def tab(path,k):
    with gzip.open(root/path,'rt') as f:
        header=f.readline().strip().split('\t'); ix=[header.index(f'{name}_{s}') for name in names for s in 'TW']
        chunks=[]; x=[]
        for row in csv.reader(f,delimiter='\t'):
            x.append([float(fld) for fld in row[:k]]+[float(row[i]) for i in ix])
            if len(x)==4096: chunks.append(t.tensor(x,dtype=t.float64)); x=[]
        if x: chunks.append(t.tensor(x,dtype=t.float64))
    joined=t.cat(chunks); return joined[:,:k].long(),joined[:,k:].float().double()

# Distinct resampling implementation: resample complete poems / balanced strata,
# histogram the indices, compute pooled counts per draw. Quantiles by direct sorting.
def resamples(size,seed,stratified):
    rng=t.Generator().manual_seed(seed); picks=t.randint(size//(2 if stratified else 1),(2000,size),generator=rng)
    if stratified:
        picks[:,::2]*=2; picks[:,1::2]=picks[:,1::2]*2+1
    cnt=t.stack([t.bincount(a,minlength=size) for a in picks]).double()
    assert (cnt.sum(1)==size).all() and (not stratified or (cnt[:,1::2].sum(1)==320).all())
    return t.cat([t.ones(1,size,dtype=t.float64),cnt])

def interval(z):
    v=z[1:].sort(0).values
    assert len(v)==2000 and t.isfinite(v).all()
    def pct(prob):
        low,part=divmod((len(v)-1)*prob,1); i=int(low)
        return float(v[i]+part*(v[i+1]-v[i]))
    return [float(z[0]),pct(.025),pct(.975)]

def pline(z):
    x,lo,hi=interval(z); return f'{x:.5f} [{lo:.5f}, {hi:.5f}]'

def ratio(a,b): return 'NA' if b==0 else f'{a/b:.5f}'
def fmt(a): return ','.join(f'{v:.5f}' for v in a)
# Compare numeric fields in context, not just by substring. 5-place half-ties
# may differ by 1 last digit (e.g. averaging binary fractions by matrix product).
seen=set(); counts=Counter(); tie=[]
def check(message):
    global cursor
    ref=output[cursor-1]; assert cursor not in seen
    a=' '.join(message.split()); b=' '.join(ref.split()); key=b.split()[0]
    if a!=b:
        fields=r'-?\d+\.\d{5}(?!\d)'
        assert re.sub(fields,'#',a)==re.sub(fields,'#',b),(cursor,a,b)
        for v,w in zip(re.findall(fields,a),re.findall(fields,b)):
            if v!=w:
                assert abs(float(v)-float(w))<=1.000001e-5,(cursor,a,b)
                tie.append((cursor,v,w))
    seen.add(cursor); counts[key]+=1; log(f'orig:{cursor} {a}'); cursor+=1

meta,nat=tab('natural.tsv.gz',4); curr=meta[:,3].view(2048,80); prev=meta[:,2].view(2048,80)
truthmarks=t.stack([prev==idof('~'),(prev==idof(' '))|(prev==idof('\n'))],-1)
cut=t.tensor([[p['cut'] for p in specs[name]['pair']] for name in names],dtype=t.float64)
nat=nat.reshape(2048,80,len(names),2); positive=nat>=cut
weight=resamples(2048,14402,False); log('2000 whole poem resamples 95% percentile; 2048 poems; prompt excluded, positions=161792')
macro={}; H=[]; cursor=91
for i,name in enumerate(names):
    who=specs[name]['ch']; truth=(curr==idof(who))[:,:,None]&truthmarks
    f1=[]; whole=positive[:,:,i,:]; raw=nat[:,:,i,:]
    for j,lab in enumerate(('Tilde','White')):
        y=truth[:,1:,j]; pred=whole[:,1:,j]; nz=raw[:,1:,j]>0
        n,c,h=[weight@mask.sum(1).double() for mask in [y,pred,y&pred]]
        tp=int(h[0]); actual=int(n[0]); calls=int(c[0]); nnz=int(nz.sum()); zn=int((nz&y).sum())
        p=h/c; r=h/n; f=2*h/(c+n); f1.append(f)
        check(f'H {name} {lab}→{who} true={actual} called={calls} tp={tp} miss={actual-tp} fp={calls-tp} P={pline(p)} R={pline(r)} F1={pline(f)} nonzero P={ratio(zn,nnz)} R={ratio(zn,actual)} hits={zn}/{nnz}')
        if name in ('A','B'):
            H.append(bool(actual>=100 and min(p[0],r[0])>=.70 and min(interval(p)[1],interval(r)[1])>.50))
            log('natural event bearing distinct poems',name,lab,int(y.any(1).sum()),'max events/poem',int(y.sum(1).max()))
    macro[name]=sum(f1)*.5
    check(f'H macroF1 {name} {pline(macro[name])}')
    for ch in targets:
        current=curr[:,1:]==idof(ch); remaining=current.clone()
        for j,s in enumerate(['tilde','space','newline','stop','else']):
            cell=remaining if j==4 else current & (prev[:,1:]==idof('~ \n。'[j]))
            remaining=remaining & ~cell
            n=int(cell.sum()); tcall,wcall=whole[:,1:][cell].sum(0).tolist(); nt,nw=(raw[:,1:][cell]>0).sum(0).tolist()
            msg=f'CELL {name} {ch} prev={s} n={n} T={tcall}/{n} ({ratio(tcall,n)}) W={wcall}/{n} ({ratio(wcall,n)}) nonzero={nt},{nw}'
            if ch==who and j<3 and n:
                d=weight@cell.sum(1).double(); h=weight@(cell&whole[:,1:,int(j>0)]).sum(1).double()
                if d.min()>0: msg+=' intendedR_CI='+pline(h/d).split(' ',1)[1]
            check(msg)
        assert not remaining.any()
        first=curr[:,0]==idof(ch); n=int(first.sum()); msg=f'PROMPT {name} ~{ch} n={n}'
        if n:
            vals=raw[:,0][first]; assert (vals-vals[0]).abs().max()<1e-4
            a,b=whole[:,0][first].sum(0).tolist(); msg+=f' first raw={fmt(vals[0])} called T={a}/{n} W={b}/{n}'
        check(msg)
assert cursor==601 and len(H)==4
log('H results',H); assert all(H)
# Forced experiment: code each sign's pair as a two-bit number. Only [1,2,2] is a swap.
# D = linear contrast on the raw coefficient difference between the T and W units.
_,forced=tab('forced.tsv.gz',0); forced=forced.reshape(640,len(targets),4,len(names),2)
weight=resamples(640,14403,True); log('2000 stratified whole-prefix resamples, 。 320 / Han 320')
def swaps(pred):
    f=pred[...,0].long()+2*pred[...,1].long(); on=f[...,0]==1
    s=(f[...,1]==2)&on; n=(f[...,2]==2)&on
    return s&n,s,n,f[...,3]==0
# Real panel size for scoring-power tests, not invented inputs to the model.
checker=t.zeros((640,len(targets),4,2),dtype=t.bool); checker[:,:,0,0]=True; checker[:,:,1:3,1]=True
assert swaps(checker)[0].all() and not swaps(checker.flip(-1))[0].any()
assert not swaps(checker[:,:,:1].expand_as(checker))[0].any()
checker[:,1:]=False
assert swaps(checker)[0][:,0].all() and not swaps(checker)[0][:,1:].any()
log('scoring checks PASS: separator only always swaps; reversed and current only never swap; joint swaps only on target')
E=[]; X=[]; stop=[]; strict={}; raw_total={}; cursor=603
for i,name in enumerate(names):
    z=forced[:,:,:,i]; called=z>=cut[i]
    y,s,n,o=swaps(called); strict[name]=y
    ref=targets.index(specs[name]['ch']); mean=lambda x: (weight@x.double())/640
    dif=z[...,0]-z[...,1]; d=(2*dif[:,:,0]-dif[:,:,1]-dif[:,:,2])/4; D=mean(d); raw_total[name]=D
    totals=mean(y)
    for j,ch in enumerate(targets):
        ds=D[:,j]; sw=totals[:,j]; gap=ds-D[:,ref]/2
        check(f'PAIR {name} {ch} swap={int(y[:,j].sum())}/640 {pline(sw)} S={float(s[:,j].double().mean()):.5f} N={float(n[:,j].double().mean()):.5f} neitherStop={float(o[:,j].double().mean()):.5f} D={pline(ds)} ratioD={ratio(float(ds[0]),float(D[0,ref]))} halfGap={pline(gap)}')
        av=z[:,j].mean(0); prop=called[:,j].double().mean(0)
        check(f'RAW {name} {ch} T={fmt(av[:,0])} W={fmt(av[:,1])} callsT={fmt(prop[:,0])} callsW={fmt(prop[:,1])}')
        a,b=z[:,j].unbind(-1)
        deltas=t.column_stack((a[:,0]-a[:,1],a[:,0]-a[:,2],b[:,1]-b[:,0],b[:,2]-b[:,0]))
        assert (deltas.mean(1)-d[:,j]).abs().max()<1e-12
        deltaboot=mean(deltas)
        ds_stop=[av[0,0]-av[3,0],av[1,1]-av[3,1],av[2,1]-av[3,1]]
        check(f'DIFF {name} {ch} '+' '.join(f'Δ{k+1}={pline(deltaboot[:,k])}' for k in range(4))+f' strictRawWins={fmt((deltas>0).double().mean(0))} Δstop={fmt(ds_stop)}')
        for g,label in enumerate(['。','Han']):
            sel=slice(g,None,2); num=int(y[sel,j].sum()); m=d[sel,j].mean()
            check(f'STRATUM {name} {ch} after={label} swap={num}/320 {num/320:.5f} D={m:.5f} Δ1..4={fmt(deltas[sel].mean(0))} neitherStop={o[sel,j].double().mean():.5f}')
        if name in ('A','B'):
            if j==0:
                E.append(bool(sw[0]>=.70 and interval(sw)[1]>.50 and min(interval(k)[1] for k in deltaboot.T)>0))
                stop.append(bool(o[:,0].double().mean()>=.70))
            else:
                X.append(bool(sw[0]<.20 and interval(gap)[2]<0))
                assert not called[:,j].any() if ch=='吾' else True
    if name in ('A','B'): assert targets[1+int(D[0,1:].argmax())]=='吾'
assert cursor==1003 and len(E)==2 and len(X)==14 and all(E+X+stop)
log('E',E,'secondary stop',stop,'X',X)
ss={k:(weight@v[:,0].double())/640 for k,v in strict.items()}
B=[]; cursor=1005
for fit in ['A','B']:
    for ctrl in ['ReLU','RandA','RandB','ReLU-sep','RandA-sep','RandB-sep']:
        cat='Stress' if ctrl.endswith('sep') else 'B'
        for metric,arr in [('macroF1',macro),('swap',ss)]:
            difference=arr[fit]-arr[ctrl]; passed=bool(difference[0]>=.05 and interval(difference)[1]>0)
            if cat=='B': B.append(passed)
            check(f'{cat} {fit} minus {ctrl} {metric} {pline(difference)} bar {passed}')
assert cursor==1029 and len(B)==12 and all(B)
log('B',B)
# Addendum: intersection, not a preregistered additional test.
cursor=1054
def both(msg,a,b):
    table=t.bincount(a.long()+2*b.long(),minlength=4); n=len(a); neither,onlya,onlyb,ab=table.tolist()
    check(f'{msg}: both={ab}/{n} ({ab/n:.5f}) Aonly={onlya} Bonly={onlyb} neither={neither}')
both('Strict swaps for 我 on same prefixes',strict['A'][:,0],strict['B'][:,0])
for lab,marks,k in [('Tilde','~',0),('White',' \n',1),('space',' ',1),('newline','\n',1)]:
    mask=(curr==idof('我'))&t.isin(prev,t.tensor([idof(s) for s in marks])); mask[:,0]=False
    both('Natural true '+lab+'→我',*[positive[:,:,names.index(which),k][mask] for which in 'AB'])
assert cursor==1059
log('all output metric rows compared',len(seen),dict(counts)); log('printed-value last-place differences',tie)
# If a formatting tie occurs on the lower endpoint of A minus RandB swap,
# check it exactly in integer successes and again in D144's numerical order.
assert all(line==1010 for line,_,_ in tie),tie
net=(strict['A'][:,0].double()-strict['RandB'][:,0].double())
order=(weight[1:]@net).sort().values
assert order[49]==order[50]
count=int(order[49]); log('lower endpoint A minus RandB swap, adjacent sorted counts',int(order[49]),int(order[50]),'exact',f'{count}/640',f'{count/640:.6f}')
def by_orig(name):
    tmp=t.zeros((640,len(targets),9),dtype=t.float64)
    tmp[:,:,5]=strict[name].double()
    return ((weight[1:]/640)@tmp.flatten(1))[:,5]
lower=t.quantile(by_orig('A')-by_orig('RandB'),t.tensor(.025,dtype=t.float64))
assert f'[{lower:.5f},' in output[1009] and abs(float(lower)-count/640)<1e-13
log('D144 order: first divide bootstrap weights then subtract banks;',f'lower={lower:.17g} -> {lower:.5f}', 'reproduced. Not a quoted endpoint in brief or index.')
log('Independent decision D144 SUPPORTED 4/4: E H X B. E point >=0.70, lower>0.50; H precision and recall >=0.70 lower>0.50 min n=100; X <0.20 and upper half-gap <0; B >=0.05 lower>0.')
assert all(x in '\n'.join(output) for x in ['E PASS','H PASS','X PASS','B PASS','VERDICT D144 SUPPORTED 4/4 E=True H=True X=True B=True','RECOUNT PASS'])
# Context-restricted ledger. Numbers must match the evidence for that sentence/row,
# including inline metadata, neuron IDs and denominators, not merely occur anywhere.
ledger={2:[4],4:[1],6:[1048],10:[1,29,30,33,34,48,49,54,55,78],12:[83],14:[89],16:[603],17:[683],19:[606,607,686,687,1003],21:[605,685],23:[82],27:[91],28:[92],29:[193],30:[194],32:[91,92,95,96,97,99,197,198,199,201],34:[100,202,608,688],36:[51,52,57,58,603,608,613,683,688,693],38:[4,93],40:[93],42:[93,603],43:[195,683],44:[399,843],45:[501,923],46:[297,763],48:[60,61,63,64,348,803,1029],50:[3,79,80,82,89,1047,1054,1055,1056]}
indexledger={1:[1,1048,603,683,608,688,91,92,193,194,613,693]}
for file,refs in [('brief.md',ledger),('index_line.txt',indexledger)]:
    lines=(root/file).read_text().splitlines(); tokens=[]; destinations=[]
    if file=='brief.md':
        assert lines[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
        assert lines[1] in Path('dispatcher/tasks/D144.md').read_text()
        log('Tag daughter-eim1 identifier matches D144 card literally; digit in that name checked only for lexical coverage in worker output.')
        assert [s[3:] for s in lines if s.startswith('## ')]==['Verified','What it means','Open questions']
    else: assert len(lines)==1
    for n,line in enumerate(lines,1):
        numbers=re.findall(r'\d+(?:\.\d+)?',line)
        if not numbers: continue
        assert n in refs,(n,line)
        evidence={i:output[i-1] for i in refs[n]}
        hits=[]
        for token in numbers:
            rx=r'(?<![\d.])'+re.escape(token)+r'(?!\d|\.\d)'
            where=[i for i,s in evidence.items() if re.search(rx,s)]
            assert where,(file,n,token,refs[n])
            hits.append(token+'@'+str(where[0])); tokens.append(token)
        log(file,'line',n,'tokens@D144output',' '.join(hits)); destinations.append(n)
    log(file,'numeric occurrences',len(tokens),'context matches',len(tokens),'missing 0, lines with numbers',len(destinations))
    print(file,len(tokens),'numbers all found in contextual receipts')
assert sha(wd/'model.safetensors') in repl
log('weights final SHA256',sha(wd/'model.safetensors'))
log('AUDIT PASS'); print('All registered gates pass; metric rows checked',len(seen),'last-place differences',tie)
