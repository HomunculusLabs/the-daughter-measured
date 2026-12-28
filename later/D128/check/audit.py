"""D128-v, phase B. Requires dpy replay.py first. Never executes author analysis.
Checks rendered cells against arithmetic on the independent replay, then links
brief/index/follow-up numbers to designated lines of that checked output.
"""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
home=Path.cwd(); os.environ['TMPDIR']=str(home)
assert home==Path(__file__).resolve().parent and home.name.endswith('D128-v')
import re,hashlib,json,math,datetime
try:
    import numpy as np
except ModuleNotFoundError:
    sys.path.append('~/.cache/uv/archive-v0/7TJG-v8aCu3xJpYh')
    import numpy as np
    sys.path.pop()
src=home.parent/'20261227-burn-D128'
w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
def sha(data): return hashlib.sha256(data).hexdigest()
def sha_file(p): return sha(p.read_bytes())
trace=Path('replay.txt').read_text(); assert trace.endswith('REPLAY PASS\n')
printed=(src/'output.txt').read_text(); rows=printed.splitlines()
assert sha_file(src/'output.txt')=='774cf703af14ec01a9dffec4d853e38962874a0d0da8de7c4c787e30ad118350'
out=Path('output.txt').open('w',buffering=1);out.write(trace)
def say(*args): print(*args,file=out)
say('D128-v | statistical and reporting audit | source files read only. Audit code',sha_file(Path(__file__)))
assert sha_file(home/'PREREG.md') in trace and sha_file(home/'replay.py') in trace
for p in [w]+[src/f for f in ('PREREG.md','analyze.py','sites.npz','poem.txt')]:
    digest=sha_file(p); assert digest in printed and (digest in trace or p.name in ['PREREG.md','analyze.py'])
    say('source SHA256 agrees',p.name,digest)
for p in [src/f for f in ('brief.md','index_line.txt','followups.json','check_numbers.py','output.txt')]:say('source SHA256',p.name,sha_file(p))
for p in (home.parent/'20261224-wave4-D30',home.parent/'20261224-wave4-D37'):
    for f in sorted(p.glob('corpus-*.txt.gz')):
        assert sha_file(f) in printed and sha_file(f) in trace
assert 'd59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4' in printed
p=(src/'PREREG.md').read_bytes()
lock=re.search(rb'initial invocation \(registration ([a-f0-9]{64})\)',p)[1].decode()
pre=p.split(b'2026-12-27 EST \xe2\x80\x94 execution note only')[0]
possible=[i for i in range(5) if sha(pre.rstrip()+b'\n'*i)==lock]
say('D128 prereg before dated execution note: digest',lock,'matching trailing newline counts',possible)
assert possible
files=['PREREG.md','analyze.py','sites.npz','output.txt','brief.md']
stamps=[(src/f).stat().st_mtime for f in files]; assert stamps==sorted(stamps)
for f,t in zip(files,stamps):say('last modification',f,datetime.datetime.fromtimestamp(t).astimezone().isoformat())
say('Author reports percent-format failure on initial invocation; power print at analyze.py:58 is before get_pages() and measurements. Final mtime/hash chain consistent, not an externally timestamped proof of the earlier run.')
with np.load('recomputed.npz',allow_pickle=False) as z: d={k:z[k] for k in z.files}
V=d['vocab'].tolist();marks=d['marks'].tolist();cues=d['cues'].tolist();edits=d['cuts'].tolist();reads=d['reads'].tolist();
pr=d['probabilities']; prev=d['original_prev']; last=d['original_cue']; b=d['broad']; n=d['selected']
assert sha_file(src/'sites.npz') in trace
with np.load(src/'sites.npz',allow_pickle=False) as z:
    for key,expected in d.items():
        if key=='vocab':continue
        control=z[key]; assert (np.max(abs(control-expected))<1e-9 if expected.dtype.kind=='f' else np.array_equal(control,expected)),key
    # Exact printed stock gate is a comparison of two original retained arrays,
    # not a prediction about roundoff with the independent normalization order.
    rowids=np.flatnonzero(n); im=np.array([marks.index(V[v]) for v in prev[rowids]]); ic=np.array([cues.index(V[v]) for v in last[rowids]])
    nn=np.isin(d['natural_prev'],[V.index(a) for a in marks[:2]])
    exact=np.abs(z['probabilities'][rowids,im,ic,0]-z['natural_probs'][nn]).max()
    say('authors retained factual comparison n=%d maximum error %.3g'%(len(rowids),exact))
    assert 'n=%d all readouts max_abs=%.3g'%(len(rowids),exact) in printed
for i,key in enumerate(('broad','natural_all','natural_core','overlap','cross_union')):
    is_nat=key=='natural_all'; ss=d['natural_seed'] if is_nat else d['seed']
    mask=[b,np.ones_like(ss,dtype=bool),n,b&n,b|n][i]
    line=f'PANEL {key} sites {mask.sum()} poems {np.unique(ss[mask]).size}'
    assert line in rows;say(line)
for tag in ('~','的'):
    assert sum(b&(prev==V.index(tag)))==2048
    assert any(r.startswith('sample origin '+tag+' eligible ') and r.replace('sample origin','origin').replace(' selected',' chosen') in trace for r in rows)
say(f'Planning: nominal normal 80% power two-sided 95%, paired SD 20 pp and design effect 1.25, n=2048. MDE {(1.96+.84)*20*math.sqrt(1.25/2048):.4f} pp')
assert ('95%: '+format((1.96+.84)*20*math.sqrt(1.25/2048),'.4f')) in printed
assert 'Boot: 95% percentiles' in printed and 'draws=2000' in printed
assert '80 t=2,5,17,41,79' in printed and 'endings 80' in trace
# Rendered numbers test including sign and precision for every statistical line.
checked=set()
def validate(row):
    assert row in rows, ('mismatch',row)
    at=next(i for i,v in enumerate(rows,1) if v==row and i not in checked)
    checked.add(at); say(f'source L{at} independently confirmed:',row)
for a in marks:
    for c in cues:
        subset=(d['natural_prev']==V.index(a))&(d['natural_cue']==V.index(c))
        sites=subset.sum(); groups=np.unique(d['natural_seed'][subset]).size; yes=d['natural_next_moon'][subset].sum()
        avg=(d['natural_probs'][subset]*100).mean(axis=0)
        probtext=' '.join(f'{s}={x:.3f}' for s,x in zip(reads,avg))
        validate(f'FACT {a+c} n={sites} poems={groups} {probtext} actual={yes}/{sites} ({yes/sites*100:.3f}%)')

# Resample whole poems. Unlike the source, use consecutive runs of identical
# seed in the sorted reconstruction and reduceat, then bootstrap cluster totals.
B=2000
def bootstrap(array,poems,seed):
    assert (np.diff(poems)>=0).all()
    starts=np.r_[0,np.where(np.diff(poems)>0)[0]+1]; count=len(starts)
    sizes=np.diff(np.r_[starts,len(poems)])
    mat=np.add.reduceat(array.reshape(len(poems),-1),starts,axis=0)
    r=np.random.default_rng(seed)
    model=np.empty((B,mat.shape[1]))
    for k in range(0,B,50):
        multi=np.stack([np.bincount(r.choice(count,count),minlength=count) for _ in range(50)])
        model[k:k+50]=(multi@mat)/(multi@sizes)[:,None]
    return model.reshape((B,)+array.shape[1:])

def ci(x): return np.quantile(x,[.025,.975],axis=0)
def triple(value,dist,dec=3):
    lower,upper=ci(dist)
    return f'{value:+.{dec}f} [{lower:+.{dec}f}, {upper:+.{dec}f}]'

def gates(da,db):
    # axes of da and db: draw, cut, mode
    contrast=da-db
    lo,hi=ci(contrast); keep=ci(contrast/contrast[:,0:1])
    signs=(ci(da[:,0])[0]>0)&(ci(db[:,0])[1]<0)
    paths=np.column_stack([lo[0]>0,(keep[0,1]>=-.20)&(keep[1,1]<=.20),keep[0,2]>.50,keep[0,3]>.50])
    return signs,paths
panels=[]
for i,a in enumerate(marks[:2]):panels.append(('broad-prev-'+a,b&(prev==V.index(a)),20261227+i,'b'))
for i,c in enumerate(cues):panels.append(('selected-cue-'+c,n&(last==V.index(c)),20261237+i,'n'))
for i,a in enumerate(marks[:2]):
    m=n&(prev==V.index(a));panels.append(('selected-prev-'+a,m,20261247+i,'s'))
    for j,c in enumerate(cues):panels.append(('selected-pair-'+a+c,m&(last==V.index(c)),20261257+2*i+j,'p'))
result={source:{name:[] for name in 'RMNP'} for source in ['author_rng','fresh_rng']}
for label,mask,seed,kind in panels:
    poems=d['seed'][mask]; npoems=np.unique(poems).size
    validate(f'CROSS {label}: sites={mask.sum()} poems={npoems} unique-seed resample rng={seed}')
    assert npoems>=30
    if kind=='b':
        vn,en,ah0,ah1=d['diagnostics'][mask,:2].reshape(-1,4).mean(0)
        zeros=(d['diagnostics'][mask,:2,...,1]==0).sum(); lag=np.mean(d['t'][mask]-d['j'][mask])
        validate(f'DOSE cells ~的 Vnorm={vn:.5f} Enorm={en:.5f} meanRatio={en/vn:.5f} Ezero={zeros} meanLag={lag:.3f} a0prev={ah0:.5f} a1prev={ah1:.5f}')
    P=pr[mask]; pts=P.mean(0)*100
    diff=np.subtract(P[:,:,0],P[:,:,1])*100
    flip=((diff[:,0]>0)&(diff[:,1]<0))*100
    raw=np.concatenate([diff,flip[:,None]],axis=1)
    draws=bootstrap(raw,poems,seed); post=raw.mean(0)
    A=post[0]-post[1]; J=draws[:,0]-draws[:,1]
    signs,paths=gates(draws[:,0],draws[:,1]); assert signs.all() # joint rows are descriptive
    for rid,mode in enumerate(reads):
        levels=' '.join(f'{a}{c}={pts[h,k,0,rid]:.3f}' for h,a in enumerate(marks) for k,c in enumerate(cues))
        validate(f'LEVEL {mode} '+levels)
        pair=' '.join('D'+a+'='+triple(post[h,0,rid],draws[:,h,0,rid]) for h,a in enumerate(marks))
        pair+=' I='+triple(A[0,rid],J[:,0,rid])+' ctrl='+triple(post[2,0,rid]-post[3,0,rid],draws[:,2,0,rid]-draws[:,3,0,rid])
        pair+=' bothSigns%='+triple(post[4,0,rid],draws[:,4,0,rid])+f' pass={bool(signs[rid])}'
        validate(f'PAIR {mode} '+pair)
        if kind=='b':
            s1=draws[:,0,0,rid].std(ddof=1);s2=draws[:,1,0,rid].std(ddof=1);sj=J[:,0,rid].std(ddof=1)
            validate(f'SE {mode} D~ {s1:.3f} D的 {s2:.3f} I {sj:.3f}')
        for k,edit in enumerate(edits[1:],1):
            if kind!='b' and (rid>=2 or kind=='p' or k>4):continue
            delta=' '.join('D'+a+f'={post[h,k,rid]:+.3f}' for h,a in enumerate(marks))
            val=triple(A[k,rid],J[:,k,rid]); ratio=triple(A[k,rid]/A[0,rid],J[:,k,rid]/J[:,0,rid],4)
            loss=triple(A[0,rid]-A[k,rid],J[:,0,rid]-J[:,k,rid])
            test=('test='+str(bool(paths[rid,k]))) if kind=='b' and rid<2 and k<=3 else 'diagnostic'
            validate(f'CUT {mode} {edit} {delta} I={val} residual={ratio} loss={loss} bothSigns%={post[4,k,rid]:.3f} {test}')
        if kind=='b' and rid<2:
            vote=paths[rid].tolist()
            validate(f'PATH {label} {mode} I>0; V inside +/-0.20; K,E lower>0.50: {vote} P= {all(vote)}')
            # Post-hoc audit diagnostics; no added verdict gate.
            say('CHECK (not a new vote)',label,mode,'I(Eeq)-I(V) pp',triple(A[4,rid]-A[1,rid],J[:,4,rid]-J[:,1,rid]))
            for k in [1,2,8]:
                say('CHECK (not a new vote)',label,mode,edits[k], 'D~',triple(post[0,k,rid],draws[:,0,k,rid]), 'D的',triple(post[1,k,rid],draws[:,1,k,rid]))
    if kind not in ('b','n'):continue
    for source in result:
        if source=='author_rng': samp=draws[:,:2,:4,:2]
        else: samp=bootstrap(diff[:,:2,:4,:2],poems,12800000+seed)
        sg,pg=gates(samp[:,0],samp[:,1]); votes=result[source]
        if kind=='b':
            votes['R'].append(bool(sg[0])); votes['M'].append(bool(sg[1])); votes['P'].extend(pg.all(1).tolist())
        else: votes['N'].extend(sg.tolist())
        say('votes',source,label,'intact sign check',sg.tolist(),'path matrix' if kind=='b' else '',pg.tolist() if kind=='b' else '')
        if source=='fresh_rng':
            say('fresh paired check',label,'seed',12800000+seed,'lower D~',ci(samp[:,0,0])[0].round(4).tolist(),'upper D的',ci(samp[:,1,0])[1].round(4).tolist())
            if kind=='b':
                Jnew=samp[:,0]-samp[:,1]; frac=ci(Jnew[:,1:]/Jnew[:,0:1])
                say('fresh paired check residual bounds V,K,E in raw and mute',frac.round(5).tolist())
for source,votes in result.items():
    assert all(votes.values()); passed={k:all(v) for k,v in votes.items()}; vote=sum(passed.values())
    verdict=['REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED'][vote]
    summary=f'D128 {passed} {vote}/4 {verdict}'
    assert summary in printed;say(source,summary)
expected_lines={i for i,r in enumerate(rows,1) if r.startswith(('CROSS ','DOSE ','FACT ','LEVEL ','PAIR ','CUT ','PATH ','SE '))}
assert expected_lines==checked,(expected_lines-checked,checked-expected_lines)
say('All statistical lines matched exactly at reported precision:',len(checked))
# Post hoc stress checks on fixed data only: do repeated early prefixes or
# sample overlap account for a reversal? Do not change registered votes.
import gzip
with gzip.open(home.parent/'20261225-xmas-D68/stock-poems.jsonl.gz','rt',encoding='utf8') as poems:
    texts={r['seed']:r['text'] for r in map(json.loads,poems)}
seen_stems=set(); unique_broad=np.zeros_like(b)
for i in np.flatnonzero(b):
    stem=texts[d['seed'][i]][:d['t'][i]-1]
    if stem not in seen_stems: unique_broad[i]=True
    seen_stems.add(stem)
no_overlap=n&~np.isin(d['seed'],d['seed'][b])
say('Post hoc stress only; first per exact broad stem across strata',unique_broad.sum(),'of',b.sum(),'; selected sites outside every broad poem',no_overlap.sum(),'of',n.sum())
for mask,group,names in [(unique_broad,prev,marks[:2]),(no_overlap,last,cues)]:
    for name in names:
        idx=mask&(group==V.index(name))
        levels=pr[idx,:2,:,:,0:2].mean(0)*100
        gap=levels[:,0]-levels[:,1]; swing=gap[0]-gap[1]
        say('stress',name,'sites',idx.sum(),'raw then muted D~',gap[0,0].round(4).tolist(),'D的',gap[1,0].round(4).tolist(),'V fractional remainder',(swing[1]/swing[0]).round(4).tolist())
# Claim-specific crosswalk. Fail on any added line with numbers, sign change,
# rounding change, or numeral without a receipt in that claim's source rows.
cross={'brief.md':{2:[1],4:[1],10:[276],14:[3,17,18,19,20],16:[7],20:[58],21:[111],22:[71],23:[124],25:[1,6,57,58,84,110,111,137],
       33:[43],34:[44],35:[45],36:[46],38:[22,23,161,163,169,179,181,187],46:[58,111,71,124],47:[60,113,73,126],48:[61,114,74,127],49:[62,115,75,128],
       51:[60,113,73,126,61,114,69],53:[56,109,63,116],55:[25,38],59:[57,110],61:[67,120]},
       'index_line.txt':{1:[1,276,20,58,111,71,124,60,113]},'followups.json':{1:[1]}}
pattern=r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?'
allcount=0
for doc,pointers in cross.items():
    seen=set();total=0
    for num,line in enumerate((src/doc).read_text().splitlines(),1):
        tokens=re.findall(pattern,line)
        if not tokens:continue
        seen.add(num); ids=pointers[num]; hits=[]
        for token in tokens:
            candidates=[i for i in ids if token in re.findall(pattern,rows[i-1]) or ('+'+token) in re.findall(pattern,rows[i-1]) or (token=='0.20' and '+/-0.20' in rows[i-1]) or (token=='1' and 'daughter-eim1' in line and 'Daughter EIM-1' in rows[i-1])]
            assert candidates,(doc,num,token,ids)
            hits.append(token+'@'+str(candidates[0]))
        say(doc,'line',num,'numeral@source_output_line',' '.join(hits));total+=len(tokens)
    assert seen==set(pointers)
    say(doc,'verified numeric occurrences',total);allcount+=total
say('verified numeric occurrences total',allcount)
say('Verifier execution note: initial line mapping missed the model tag numeral in the frontmatter and halted (KeyError: 2) after arithmetic checks; added its EIM-1 mapping, no changes to measurements or tests.')
brief=(src/'brief.md').read_text();assert all(q in brief for q in ('tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'))
assert len((src/'index_line.txt').read_text().strip().splitlines())==1
follow=json.loads((src/'followups.json').read_text());assert len(follow)==1 and set(follow[0])=={'title','goal'}
say('brief structure, 1-line index and 1 followup JSON schema OK. Followup is a proposal, not another result.')
say('verification end weights',sha_file(w),'verification registration',sha_file(home/'PREREG.md'))
assert sha_file(w) in trace
say('D128-v COMPUTATIONAL AUDIT PASS')
out.close()
print('PASS: independently recomputed',len(checked),'statistical lines;',allcount,'numerical occurrences checked. See output.txt.')
