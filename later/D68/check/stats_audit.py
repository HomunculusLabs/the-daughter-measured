"""Independent D68 statistics; run from this run with dpy. Only the optional P1 tie resolver is taken from the original, pure function, checked independently for optimality."""
import sys, os, re, ast, math, csv, json, gzip, subprocess, statistics, itertools, collections, functools, hashlib
sys.dont_write_bytecode=True
from pathlib import Path
home=Path.cwd(); assert home.name=='20261225-burn-D68-brief-v'; os.environ['TMPDIR']=str(home)
sys.stdout.reconfigure(line_buffering=True)
import torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
R=home.parent/'20261225-xmas-D68'; A=home.parent/'20261224-wave4-D36'; P=home.parent/'20261225-wave7-D53'
file=lambda n:(R/n).read_text()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=file('output.txt').splitlines()
info=json.loads(file('result.json'))
V=json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())['vocab']
idof={x:i for i,x in enumerate(V)}
E='妳白她妹姊髮頭老絲兮貓寸燈戲夕幸'; I=[idof[x] for x in E]; anchors='貓幸妹姊髮頭老'
ref=[r for r in csv.DictReader((A/'displacement.tsv').open(),delimiter='\t') if r['place_suggests']]
rows={r['character']:r for r in ref}
control=[idof[r['character']] for r in ref if max(float(r[z]) for z in ('P_too_rare_here','P_too_common_here'))<.5]
assert len(control)==324 and [V[i] for i in control]==json.loads(file('design.json'))['inline']
plan={n['char']:n for n in json.loads(file('design.json'))['edit']}
assert all(plan[c]['read']==int(rows[c]['training_count']) and plan[c]['place']==int(rows[c]['place_suggests']) for c in E)
start=68000001; N=40000; L=80; phrases=['白髮','姊妹','貓兒']
labels=['stock (original weights)','fork (daughter-furnished, D68)']
f64=torch.float64
def vec(a): return torch.tensor(a,dtype=f64)
def interval(v):return tuple(torch.quantile(v.double(),vec([.025,.975]),dim=0))
def samples(n,salt):return torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(20261225+salt))
def resamp(x,salt):return x[samples(len(x),salt)].mean(1)
def exact(a,b):return sum(math.comb(a+b,i) for i in range(b,a+b+1))/2**(a+b)

def read(arm):
    path=R/(arm+'-poems.jsonl.gz'); assert sha(path) in file('output-stage1.txt')
    txt=[]
    with gzip.open(path,mode='rt') as g:
        for i,ln in enumerate(g):
            r=json.loads(ln); t=r['text']; assert r['label']==labels[arm=='fork'] and r['seed']==start+i and len(t)==81 and t.startswith('~') and '＊' not in t
            txt.append(t)
    assert len(txt)==N
    print(f'{arm}: {N:,} matched poems, {start}..{start+N-1}; ~ + {L}, unknown masked; label and stage1 hash match: {sha(path)}')
    return txt

def hist(texts):
    # Per poem histogram from flattened events, offsets make poem ids distinct. No prompt in unigrams.
    z=torch.tensor([[idof[c] for c in t[1:]] for t in texts],dtype=torch.long)
    bins=(z+len(V)*torch.arange(len(texts))[:,None]).flatten()
    counts=torch.bincount(bins,minlength=len(V)*len(texts)).reshape(len(texts),len(V)).to(torch.float32)
    return counts

def cohort(c):
    # Original S1 is nearest in log(count+1) with vocab-distance tie break. Check sensitivity to absolute count distance.
    target=plan[c]['place']; k=idof[c]
    def key(i,raw):
        n=int(rows[V[i]]['training_count'])
        dist=abs(n-target) if raw else round(abs(math.log1p(n)-math.log1p(target)),9)
        return dist,abs(i-k)
    def result(raw):
        ids=sorted(control,key=lambda i:key(i,raw))[:20]
        lo,mid,hi=torch.quantile(tot[1,ids],vec([.1,.5,.9]))
        z=float(tot[1,k]); status='below' if z<lo else ('above' if z>hi else 'inside')
        return f'{z/float(mid):.2f}',status
    return result(False),result(True)

T=[read(s) for s in ['stock','fork']]
count=torch.stack([hist(t) for t in T],dim=1)
tot=count.sum(0,dtype=f64)
assert all(info['counts'][c]==tot[:,i].tolist() for i,c in enumerate(V))
print('Unigram recount agrees for every character, 384 per arm; prompt excluded.')
K=torch.tensor([[[s.count(p) for p in phrases] for s in arm] for arm in T],dtype=torch.float32).transpose(0,1)
D=vec([[len(set(itertools.pairwise(t)))/L for t in arm] for arm in T]); dd=D[1]-D[0]
print('Peer checks S1, fork: rates relative to median and percentiles 10% to 90% for 20 controls, log(count + 1) distance; absolute count sensitivity is not registered.')
match=alt=0
for c in E:
    (v,w),(v2,w2)=cohort(c); match+=w=='inside'; alt+=w2=='inside'
    print(f'{c} {v} {w}; absolute count {v2} {w2}')
    line=next(y for y in source if y.lstrip().startswith(c+'  stock, count'))
    assert v+' x the middle peer' in line and line.endswith(w)
print('S1:',match,'of 16 inside, alternative absolute count:',alt)
print('Replaying 2,000 paired seed resamples (same Torch random stream and percentile convention; independent counts and reductions).')
# One combined event matrix: both arm histograms, phrase counts and distinct-pair difference.
X=torch.cat((count.flatten(1),K.flatten(1),dd.float()[:,None]),dim=1)
batches=[]; g=torch.Generator().manual_seed(20261226)
for block in range(40):
    ix=torch.randint(N,(50,N),generator=g)
    w=torch.bincount((ix+N*torch.arange(50)[:,None]).flatten(),minlength=50*N).view(50,N).float()
    batches.append((w@X).double())
all_b=torch.cat(batches); del batches,X,w,ix
B=all_b[:,:768].reshape(2000,2,384)
lr=B.clamp_min(.5).log(); lr=lr[:,1]-lr[:,0]
lo,hi=interval(lr); lo=lo.exp(); hi=hi.exp()
rat=tot[1]/tot[0]; delta=vec([plan[c]['new']-plan[c]['old'] for c in E]); gain=rat[I].log()/delta
ci=interval((lr[:,I]/delta).mean(1)); moved={V[i] for i in I if lo[i]>1}
print('Character | stock→fork implied census | poems | tokens | occurrence ratio [95%] | log gain')
for j,c in enumerate(E):
    i=I[j]; a,b=tot[:,i].long().tolist(); s,f=(count[:,:,i]>0).sum(0).tolist()
    print(f"{c} | {plan[c]['read']} → {plan[c]['place']} | {s:,} → {f:,} | {a:,} → {b:,} | {rat[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}] | {gain[j]:.3f}")
    assert [s,f]==info['poems_with'][c]
    assert max(abs(float(z)-zz) for z,zz in zip((rat[i],lo[i],hi[i]),info['ratios'][c]))<1e-8
    if c in '貓幸':
        ss,ff=(count[:,:,i]>0).T; s_only=int((ss&~ff).sum()); f_only=int((ff&~ss).sum()); both=int((ss&ff).sum())
        print(f'  {c}: 1 in {N/s:,.0f} → 1 in {N/f:,.0f}; paired stock only={s_only}, fork only={f_only}, both={both}, one-sided exact sign p={exact(s_only,f_only):.6g}. Stock zero draws in bootstrap: {int((B[:,0,i]==0).sum())} (floor 0.5).')
        if c=='貓':
            for arm in T:print('  after 的, first cats:',sum('貓' in t and t[t.index('貓')-1]=='的' for t in arm),'of',sum('貓' in t for t in arm))
print(f'M1 mean gain {gain.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}], lower > 0.5; M2 {len(moved)} ≥ 13 of 16; M3 all 7 anchors {set(anchors)<=moved}; 1/0.85={1/.85:.3f}.')
assert max(abs(float(v)-u) for v,u in zip((gain.mean(),*ci),info['mean_gain']))<1e-8
# Show sensitivity to zeros on the 2 sparse stocks.
valid=(B[:,0,I]>0).all(1); gm=interval((lr[valid][:,I]/delta).mean(1))
print(f'Sensitivity (not verdict), drop bootstrap rows with zero stock count, {int(valid.sum())} retained: [{gm[0]:.3f}, {gm[1]:.3f}].')
for j,p in enumerate(phrases):
    q=K[:,:,j].sum(0).long().tolist(); z=all_b[:,768:774].view(-1,2,3)[:,:,j]; lo_p,hi_p=interval(z[:,1]/z[:,0].clamp_min(.5))
    print('Phrase',p,q[0],'→',q[1],f'{q[1]/q[0]:.2f} [{lo_p:.2f}, {hi_p:.2f}]' if q[0] else 'ratio undefined; do not quote a finite CI')
    if p=='白髮':assert f'{lo_p:.2f}, {hi_p:.2f}' in source[136]
pool=tot[:,control].sum(-1); poolb=B[:,:,control].sum(-1); c1ci=interval(poolb[:,1]/poolb[:,0]); c1=float(pool[1]/pool[0]);
print(f'C1 {pool[0]:,.0f} → {pool[1]:,.0f}; {c1:.4f} [{c1ci[0]:.4f}, {c1ci[1]:.4f}] vs [0.98, 1.02]')
a,b=lo[control],hi[control]; excluded=((a>1)|(b<1)); outside=(a>1.1)|(b<.9); within=(a>=.9)&(b<=1.1)
print(f'C2 wholly outside [0.90, 1.10]: {int(outside.sum())} of {len(control)} (limit 16); {int(excluded.sum())} intervals exclude 1, {int((a>1).sum())} up {int((b<1).sum())} down; {int(within.sum())} fully inside, {int((~outside&~within).sum())} straddle a boundary. Not an equivalence bound on each control.')
assert int(excluded.sum())==74 and not outside.any()
assert max(abs(float(v)-u) for v,u in zip((c1,*c1ci,int(outside.sum())),info['controls']))<1e-8
# Independent stock yardstick, separate bootstrap indices. Also check M applied to unrelated stock as null.
with gzip.open(P/'poems.jsonl.gz','rt') as stream: prior=[json.loads(line) for line in itertools.islice(stream,N)]
assert all(len(t)==81 and t[0]=='~' for t in prior)
old=hist(prior); oldtot=old.sum(0,dtype=f64); gen=torch.Generator().manual_seed(20261227); ob=[]
for _ in range(40):
    draws=torch.randint(N,(50,N),generator=gen)
    weights=torch.stack([torch.bincount(z,minlength=N) for z in draws]).float()
    ob.append((weights@old).double())
oldb=torch.cat(ob); oldlr=(oldb.clamp_min(.5)/B[:,0,:].clamp_min(.5)).log(); ol,oh=interval(oldlr); oldout=int(((ol[control]>math.log(1.1))|(oh[control]<math.log(.9))).sum()); oldm=int((ol[I]>0).sum()); ong=interval((oldlr[:,I]/delta).mean(1))
print(f'D53 stock / D68 stock negative control (first 40,000): pooled {oldtot[control].sum()/pool[0]:.4f}, outside band {oldout}. Negative M check (audit only): {oldm} move; mean gain interval [{ong[0]:.3f}, {ong[1]:.3f}].')
assert oldout==1 and oldm<13
b1=interval(all_b[:,-1]/N)
print(f'B1 (prompt pair included) {D[0].mean():.4f} → {D[1].mean():.4f}, {dd.mean():+.4f} [{b1[0]:+.4f}, {b1[1]:+.4f}] vs ±0.02.')
assert max(abs(float(z)-v) for z,v in zip((dd.mean(),*b1),info['distinct']))<1e-6
# B2: independent trie, dynamic programming on maximal closed clauses. Singletons always options, count only multi-character tokens.
marks='~。，？！ \n'; valid_chars=[c for c in V if c not in marks+'＊']
simple=subprocess.check_output(['opencc','-c','t2s.json'],input='\n'.join(valid_chars)+'\n',text=True).splitlines()
tr=dict(zip(valid_chars,simple)); tr.update(妳='你',著='着'); alpha=set(tr.values()); mapping=str.maketrans(tr)
trie={}; total=0
with open('/usr/share/opencc/jieba_dict/jieba.dict.utf8') as g:
    for l in g:
        word,freq,*_=l.split(' '); n=int(freq); total+=n
        if not all(c in alpha for c in word):continue
        branch=trie
        for ch in word:branch=branch.setdefault(ch,{})
        branch['$']=max(n,1)
@functools.lru_cache(None)
def segment(s):
    if not s:return 0.,0
    branch=trie; score=-math.inf; ncov=0
    for length,c in enumerate(s,1):
        branch=branch.get(c,{})
        if length>1 and not branch:break
        if length==1 or '$' in branch:
            suffix,covered=segment(s[length:]); candidate=suffix+math.log(branch.get('$',1)/total)
            if candidate>=score:score=candidate; ncov=covered+(length if length>1 else 0)
    return score,ncov
split=re.compile('[~。，？！ \\n]')
def coverage(t):
    parts=split.split(t.translate(mapping))[:-1]
    return sum(segment(w)[1] for w in parts)/max(1,sum(map(len,parts)))
cv=vec([[coverage(t) for t in arm[:10000]] for arm in T]); dc=cv[1]-cv[0]; b2=interval(resamp(dc,3))
print(f'B2 (first 10,000; dictionary coverage in terminated lines): {cv[0].mean():.4f} → {cv[1].mean():.4f}; {dc.mean():+.4f} [{b2[0]:+.4f}, {b2[1]:+.4f}], lower > -0.012.')
assert max(abs(float(z)-v) for z,v in zip((dc.mean(),*b2),info['cover']))<1e-6
# B3: reconstruct arms from messages, lock and key checks.
identical=sum(x==y for x,y in zip(*T)); diffs={i:next(j for j in range(1,L+1) if x[j]!=y[j]) for i,(x,y) in enumerate(zip(*T)) if x!=y}
print(f'Same poems {identical:,} of {N:,} ({identical/N:.1%}); first differing fork character edited: {sum(T[1][i][p] in E for i,p in diffs.items())} of {len(diffs)}.')
assert all(T[1][i][p] in E for i,p in diffs.items())
take=[i for i,p in diffs.items() if p<=40][:120]; show=lambda s:s.replace(' ','␣').replace('\n','⏎')
lookup={show(T[a][i]):(i,a) for i in take for a in (0,1)}; assert len(lookup)==240
sheet=file('sheet.txt').strip().split('\n\n'); ratings=file('ratings.txt').splitlines(); guesses=file('guesses.txt').splitlines(); key=list(csv.DictReader(file('sheet-key.tsv').splitlines(),delimiter='\t'))
assert len(sheet)==len(key)==len(ratings)==len(guesses)==240
seen={}; data=[]; texts=[]
for n,(item,rt,gs,k) in enumerate(zip(sheet,ratings,guesses,key),1):
    label,t=item.splitlines(); i,a=lookup[t]; r,m,ab=rt.split(); j,g=gs.split()
    assert label=='#'+str(n) and r==j==str(n) and ab==t[1:3] and (i,a) not in seen
    assert k==dict(number=str(n),label=labels[a],seed=str(start+i),mark=m,guess=g)
    seen[i,a]=(n,int(m=='2')); data.append((i,a,int(m=='2'),g=='F')); texts.append(t)
assert all((seen[i,0][0]<=120)!=(seen[i,1][0]<=120) for i in take)
assert all({d[0] for d in data[i:i+120]}==set(take) for i in [0,120]); assert [d[0] for d in data[:120]]!=take
score=[sum(seen[i,a][1] for i in take) for a in [0,1]]; dm=vec([seen[i,1][1]-seen[i,0][1] for i in take]); b3=interval(resamp(dm,4)); guess=sum(a==g for i,a,m,g in data)
print(f'First 120 pairs diverging within first 40, {start+take[0]}..{start+take[-1]}, arms reconstructed from sheet, guesses/marks match sheet-key.tsv. B3 fork {score[1]} of 120 stock {score[0]} of 120. {dm.mean():+.3f} [{b3[0]:+.3f}, {b3[1]:+.3f}]; required lower > -0.15. Correct guesses {guess} of 240.')
assert guess==240 and max(abs(float(v)-z) for v,z in zip((dm.mean(),*b3),info['read']))<1e-7
grp=[vec([d.item() for d,i in zip(dm,take) if (seen[i,1][0]<=120)==first]) for first in (True,False)]
adj=sum(float(x.mean()) for x in grp)/2; prob=interval((resamp(grp[0],6)+resamp(grp[1],7))/2)
print('Half totals',*[sum(v[2] for v in data[k:k+120]) for k in [0,120]],'of 120; batch drift',*[sum(v[2] for v in data[k:k+40]) for k in range(0,240,40)])
print(f'Unregistered order adjustment: {len(grp[0])} first {len(grp[1])} second; {adj:+.3f} [{prob[0]:+.3f}, {prob[1]:+.3f}].')
se=statistics.stdev(dm.tolist())/math.sqrt(len(dm)); risk=statistics.NormalDist(0,se).cdf(-.15+1.96*se)
print(f'Post hoc normal approximation, paired SE {se:.4f}, no-cost B3 failure chance {risk:.2f}; not exact bootstrap power or a guarantee of blinding.')
assert f'{adj:+.3f} [{prob[0]:+.3f}, {prob[1]:+.3f}]' in source[203] and f'{risk:.2f}' in source[260]
# P1. Compute edge weights independently; source matching() only to preserve exact tie choices.
source_tree=ast.parse(file('posthoc.py')); fn=next(t for t in source_tree.body if isinstance(t,ast.FunctionDef) and t.name=='matching')
ns={'__builtins__':{'len':len,'float':float,'range':range}}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'pure_assignment','exec'),ns)
W=[]; pred=[]
for i in range(120):
    w=[]; rules=[]
    for j in range(120,240):
        shared=len(os.path.commonprefix([texts[i],texts[j]])); u,v=(int(texts[q][shared] in E) for q in [i,j]); w.append(-shared if u!=v else 1000); rules.append((u,v))
    W.append(w); pred.append(rules)
opt=ns['matching'](W); assert set(opt.values())==set(range(120))
# No improving cycle in the directed exchange graph certifies a minimum assignment.
price=[0]*120
for _ in range(120):
    new=[min(price[i]+W[i][opt[j]]-W[i][opt[i]] for i in range(120)) for j in range(120)]
    if new==price:break
    price=new
else:raise AssertionError('negative cycle')
right=mates=0
for i,j in opt.items():
    assert W[i][j]<=0
    mates+=data[i][0]==data[j+120][0]; u,v=pred[i][j]; right+=(u==data[i][1])+(v==data[j+120][1])
print('Post hoc optimal prefix rule, original tie break:',mates,'of 120 twins,',right,'of 240 arms; optimality checked separately.')
assert right==238
M=bool(ci[0]>.5 and len(moved)>=13 and set(anchors)<=moved); C=bool(c1ci[0]>=.98 and c1ci[1]<=1.02 and outside.sum()<=16)
B1,B2,B3=bool(b1[0]>=-.02 and b1[1]<=.02),bool(b2[0]>-.012),bool(b3[0]>-.15); refuted=bool(ci[1]<.25 or len(moved)<4)
verdict='REFUTED' if refuted else ('SUPPORTED' if M and C and B1 and B2 and B3 else 'PARTIALLY SUPPORTED')
print('Conditional on file/model gates: M',M,'C',C,'B1',B1,'B2',B2,'B3',B3,'REFUTED branch',refuted,'VERDICT:',verdict)
assert verdict=='PARTIALLY SUPPORTED' and M and C and B1 and B2 and not B3
print('STATISTICS AUDIT COMPLETE')
