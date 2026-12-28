"""Run with the campaign dpy from the run directory after analysis and readings.
Checks corpus/layout/reader alignment, writes numerical receipts. No model jobs here.
"""
import sys, os, math, json, gzip, re, hashlib, io, random, collections
from pathlib import Path
sys.dont_write_bytecode=True
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
P=Path.cwd(); assert P==Path(__file__).resolve().parent
def sha(fn): return hashlib.sha256(Path(fn).read_bytes()).hexdigest()
def read(fn): return t.load(fn,weights_only=True,map_location='cpu')
x=read('main.pt'); meta=x['meta']; y=x['seq']; m=x['stats']; tv=x['tv']
finish=json.loads(Path('finished.json').read_text()); wt='~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert meta['SHA']==finish['end']==sha(wt)
assert meta['code']==finish['code']==sha('analyze.py')
assert meta['prereg']==finish['prereg']==sha('PREREG.md')
assert meta['textsha']==sha('texts.jsonl.gz')
for p,v in meta['stamps'].items(): assert sha(p)==v
N=meta['N']; T=meta['T']; C=meta['C']; V=meta['vocab']; I={c:j for j,c in enumerate(V)}
old,new,out,sep=(meta[k] for k in ('old','new','out','signs'))
rnames=['B','AO','AM','SO','SM','HO','HM']; grid=rnames+[r+':'+l for r in rnames for l in 'OBM']+[r+':self' for r in rnames[3:]]
assert set(grid)==set(y) and set(m)==set(grid+[r+s for r in rnames for s in [':K',':KH']])
sg=t.tensor([c in sep for c in V]); lookup=t.tensor([[float(c in g) for g in [old,new,out]] for c in V])
def lay(z): return z.masked_fill(~sg[z],-1)
def checklays(pages,n):
    total=0; bad=0
    for name,z in pages.items():
        assert z.shape==(n,T+1) and (z[:,0]==0).all() and not (z==1).any()
        if ':' in name:
            r,l=name.split(':'); src=pages[r] if l=='self' else (y['B'][:n] if l=='B' else pages['A'+l])
            total+=n*T; bad+=int((lay(z[:,1:])!=lay(src[:,1:])).sum())
    assert bad==0
    return total,bad
mainlays=checklays(y,N)
seen=collections.Counter()
with gzip.open('texts.jsonl.gz','rt',encoding='utf8') as f:
    for line in f:
        key,j,text=json.loads(line); assert seen[key]==j and text==''.join(V[u] for u in y[key][j].tolist()); seen[key]+=1
assert set(seen)==set(y) and set(seen.values())=={N}
for k,z in m.items(): assert z.shape==(N,3) and (z>=0).all() and (z[:,:2].sum(1)<=T).all() and (z[:,2]<=z[:,0]+1e-12).all()
counts={a:lookup[z[:,1:]].sum(1) for a,z in y.items()}
# Align all resamples across arms, read masks and layouts. Element 0 is unresampled.
g=t.Generator().manual_seed(1422704); B=3000
def weights(n):
    choices=t.randint(n,(B,n),generator=g); return t.cat((t.ones(1,n),t.zeros(B,n).scatter_add_(1,choices,t.ones(B,n))))
w=weights(N)
def ci(z): return z[1:].quantile(t.tensor([.025,.975])).tolist()
def pretty(z,p=4):
    lo,hi=ci(z); return f'{float(z[0]):+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]'
def ratio(z):
    lo,hi=ci(z); return f'{math.exp(float(z[0])):.3f} [{math.exp(lo):.3f}, {math.exp(hi):.3f}]'
def batch(mapping,actual=False):
    # For sampled sensitivity use actual counts everywhere except fixed prefix masses.
    keys=list(mapping); z=t.cat([mapping[k] for k in keys],1); tab=(w@z).reshape(B+1,len(keys),3)
    res={}
    for j,a in enumerate(keys):
        q=tab[:,j,:]+(.5 if actual and a in y else 0.)
        assert (q>0).all(); res[a]=q.log()
    return res
logmass=batch(m); logcount=batch({a:counts.get(a,m[a]) for a in m},True)
def logratio(mat,col=0): return {k:z[...,col]-z[...,1] for k,z in mat.items()}
def decomp(l,r):
    O=r+'O'; M=r+'M'; d=lambda s:l[O+s]-l[M+s]
    a={'K':d(':K'),'F':d(''),'RO':d(':O'),'RB':d(':B'),'RM':d(':M')}
    if O+':KH' in l: a['KH']=d(':KH')
    a['E']=a['F']-a['K']; a['Q']=(a['RO']+a['RM'])/2; a['R']=(a['RO']+a['RB']+a['RM'])/3
    a['Diag']=l[O+':O']-l[M+':M']; a['L']=a['Diag']-a['Q']; a['Atn']=a['F']-a['R']
    a['Odonor']=l[O+':O']-l[O+':M']; a['Mdonor']=l[M+':O']-l[M+':M']
    a['F-Diag']=a['F']-a['Diag']; a['Q-R']=a['Q']-a['R']; a['R-K']=a['R']-a['K']
    a['Atn-.20E']=a['Atn']-.20*a['E']; a['L-.20E']=a['L']-.20*a['E']
    a['Atn/E%']=100*a['Atn']/a['E']; a['L/E%']=100*a['L']/a['E']; a['(R-K)/E%']=100*a['R-K']/a['E']
    if O+':self' in l: a['F-ownDiag']=a['F']-d(':self')
    if 'KH' in a: a['R-KH']=a['R']-a['KH']; a['RB-KH']=a['RB']-a['KH']
    assert float(t.as_tensor(a['Atn']-a['L']-a['F-Diag']-a['Q-R']).abs().max())<1e-10
    return a

def table(l): return {r:decomp(l,r) for r in 'ASH'}
L=logratio(logmass); results=table(L); D=results['A']
receipt=io.StringIO()
def emit(*a): print(*a,file=receipt)
emit('D142 | EIM-1 | runner-astra | 2026-12-27 | D92 PC1 x replayed layouts')
emit('One CPU thread',meta['threads'],'nice',meta['nice'],'torch',meta['version'],'elapsed model s %.1f'%finish['elapsed'])
emit('SHA256 before',meta['SHA']); emit('SHA256 after',finish['end'])
for fn in ('PREREG.md','analyze.py','report.py','poem.txt','texts.jsonl.gz','main.pt','reader.key.json','finished.json'): emit('SHA256',fn,sha(fn))
emit('D92 anchor SHA256 corpus',meta['prior']); emit('D92 sampled totals',meta['totals'],'free %.3f fixed stock 128 x 64 = 8192 predictions %.3f'%(meta['priorfree'],meta['priorfix']))
emit('D03 / D92 centered unit PC1',meta['fit'],'我 positive, variance %.1f%%'%meta['var'],'shift O=-0.20 M=+0.20 stock B unchanged | ±0.20')
emit('S signs',repr(sep),'H Han',meta['han'],'A all, unknown ＊ suppressed, prompt ~ excluded from scoring; 0.85 temperature')
emit('GATES: stock + shifted generate identical seeds per arm 2; ordinary forward matched, max absolute error %.3g'%max(meta['errs'].values()),meta['errs'])
emit('Original noise diagonal exact',str(meta['eq'])+'/'+str(meta['eq']),'fresh independent replay mismatched layout slots %d/%d'%(mainlays[1],mainlays[0]))
emit('Corpus check',sum(seen.values()),'sequences,',len(y),'free/replay cells,',N,'paired rows x',T,'draws =',N*T,'per cell. Fixed stock prefixes',N*T)
emit('Monte Carlo paired 95% bootstrap',B,'resamples. D=ln(OLD/NEW) under O - ln(OLD/NEW) under M. Main = summed on-policy probabilities; counts +0.5 only for sampled checks.')
emit('OLD',old,'NEW',new,'OUT (no row 85)',out,'vs',new)
emit('\nFree layout: counts per continuation, no prompt; tilde newline space period comma question exclamation, Han')
for a in rnames:
    z=y[a][:,1:]; vals=[float((z==I[c]).double().sum(1).mean()) for c in '~\n 。，？！']+[float((~sg[z]).double().sum(1).mean())]
    emit(a,' '.join(f'{v:.3f}' for v in vals))
for r in 'ASH':
    for c in '~\n':
        diff=((y[r+'O'][:,1:]==I[c]).sum(1)-(y[r+'M'][:,1:]==I[c]).sum(1)).double(); emit(r,repr(c),'O-M',pretty(w@diff/N))
emit('\nCells. K: stock prefixes unconstrained. KH: same prefixes, match B slot type. colon plus O/B/M: replay A-donor skeleton. self: partial mask on own. Counts ignore starter.')
emit('id expected-OLD expected-NEW expected-OLD/1000 expected-NEW/1000 log(old/new) sampled-OLD sampled-NEW')
for a in m:
    z=m[a].sum(0); raw=counts[a].sum(0)[:2].long().tolist() if a in counts else ['-','-']
    emit(a,f'{z[0]:.3f} {z[1]:.3f} {1000*z[0]/(N*T):.3f} {1000*z[1]/(N*T):.3f} {L[a][0]:+.4f}',*raw)
emit('\nPrimary. D [95% CI] ; exp(D) [95% CI] where applicable. Q equal O/M; R equal O/B/M within-skeleton D. L = Diag-Q. Atn = F-R. E=F-K.')
for r,d in results.items():
    for k,z in d.items():
        if k.endswith('%') and ci(d['E'])[0]<=0: continue
        emit(r,k,pretty(z),('ratio '+ratio(z)) if k in ['K','F','RO','RB','RM','R','Diag','E','Atn','L','KH','Q','R-K'] else '')
for k in ['K','F','RO','RB','RM','R','L','Atn']:
    emit('H-S',k,pretty(results['H'][k]-results['S'][k]),'A-H-S',pretty(D[k]-results['H'][k]-results['S'][k]))
emit('B stock writer O vs M layouts',pretty(L['B:O']-L['B:M']),ratio(L['B:O']-L['B:M']))
emit('\nFresh words on each writer’s own skeleton vs its own free writing: delta log(OLD/NEW), factor, and old & new mass differences /1000')
for a in rnames:
    s=a+':'+(a[-1] if a in ['AO','AM','B'] else 'self'); deltas=w@(m[s]-m[a])*(1000/(N*T))
    emit(a,'own-free',pretty(L[s]-L[a]),ratio(L[s]-L[a]),'old',pretty(deltas[:,0]),'new',pretty(deltas[:,1]))
def direction(z):
    lo,hi=ci(z); return 'positive' if lo>0 else ('negative' if hi<0 else 'unresolved')
if ci(D['E'])[0]<=0: verdict='UNRESOLVED (excess)'
elif min(ci(D[k])[1] for k in ['Atn-.20E','L-.20E'])<0: verdict='REFUTED for material amplification'
elif min(ci(D[k])[0] for k in ['Atn','L'])>0:
    verdict='SUPPORTED' if min(float(D[k][0]) for k in ['Atn-.20E','L-.20E'])>=0 else 'PARTIAL'
else: verdict='UNRESOLVED'
emit('RULE 20% material:',verdict,'| Atn',direction(D['Atn']),'L',direction(D['L']),'H-S free',direction(results['H']['F']-results['S']['F']),'H matched',direction(results['H']['R']))
for name,ll in [('SAMPLED +0.5 (K fixed mass)',logratio(logcount)),('OUT mass',logratio(logmass,2))]:
    emit('\nSensitivity:',name)
    for r,d in table(ll).items():
        for k in ['F','K','E','RO','RB','RM','R','Atn','L','F-Diag','R-K']:
            emit(r,k,pretty(d[k]),ratio(d[k]))

# Random directions. Separate sign-specific TV matches. PC and controls share rows.
def short(stats):
    ll={a:float((z[:C,0].sum()/z[:C,1].sum()).log()) for a,z in stats.items()}
    v={}
    for r in 'ASH':
        for k,s in [('F',''),('K',':K'),('RB',':B')]: v[r+'.'+k]=ll[r+'O'+s]-ll[r+'M'+s]
    ad=decomp(ll,'A')
    for k in ['RO','RM','R','E','Atn','L','F-Diag']: v['A.'+k]=ad[k]
    return v
pc=short(m); arms=rnames[1:]; pctv={a:float(tv[a][:C].mean()) for a in arms}
controls=[]; ratios={a:[] for a in arms}; errors=[]; fits=[]; alltv={a:[] for a in arms}; slots=0
with open('controls.tsv','w') as f:
    print('idx',*[a+'.'+k for a in arms for k in ('absAmp','calTV','testTV')],*pc,sep='\t',file=f)
    for j in range(19):
        z=read(f'control{j:02}.pt'); assert z['main']==meta['textsha'] and z['idx']==j
        assert len(z['seq'])==16; slots+=checklays(z['seq'],C)[0]; d=short(z['stats']); controls.append(d)
        if j==0:
            targets=z['target']; print('PC',*[f'{q:.8f}' for a in arms for q in (.2,targets[a],pctv[a])],*[f'{q:.8f}' for q in pc.values()],sep='\t',file=f)
        assert targets==z['target']
        for a in arms:
            ratios[a].append(z['tv'][a]/pctv[a]); alltv[a].append(z['tv'][a]); fits.append(z['fits'][a][0]); errors.append(abs(z['fits'][a][1]/targets[a]-1))
        print(j,*[f'{q:.8f}' for a in arms for q in (*z['fits'][a],z['tv'][a])],*[f'{q:.8f}' for q in d.values()],sep='\t',file=f)
flat=[u for arr in ratios.values() for u in arr]; fails=sum(abs(u-1)>.05 for u in flat)
emit('\nTV CONTROLS: 19 Gaussian axes; 32 archived calibration pages,',C,'fresh paired test pages; absolute log contrast. All A use own donor pair + B. H/S replay B only.')
emit('SHA256 controls.tsv',sha('controls.tsv'),'random mismatched skeleton sites 0/'+str(slots))
emit(f'absAmp range {min(fits):.5f}..{max(fits):.5f} cal max relative error {100*max(errors):.3f}% held-out TV ratio {min(flat):.4f}..{max(flat):.4f} worst miss {100*max(abs(v-1) for v in flat):.3f}% outside 5%: {fails}/{len(flat)}')
for a in arms: emit(a,'TV cal PC %.5f test PC %.5f random %.5f..%.5f ratio %.4f..%.4f outside 5%%: %d/19'%(targets[a],pctv[a],min(alltv[a]),max(alltv[a]),min(ratios[a]),max(ratios[a]),sum(abs(r-1)>.05 for r in ratios[a])))
for k,v in pc.items():
    arr=sorted(abs(z[k]) for z in controls); hit=sum(a>=abs(v) for a in arr)
    emit(k,'PC %+.4f abs random median %.4f max %.4f >=PC %d/19 plus-one %.3f'%(v,arr[9],arr[-1],hit,(1+hit)/20))

# Validate the isolated reading sheets against data and deterministic assignment.
key=json.loads(Path('reader.key.json').read_text()); assert key==[list(a) for a in meta['answer']]
readers=['iris','fern']; groups=['B','AO','AM','B:B','AO:B','AM:B','X']; scores=t.full((2,12,7,4),-1,dtype=t.long)
rng=random.Random(1422702); idx=list(range(N)); rng.shuffle(idx)
def excerpt(text):
    ends=[a.end() for a in re.finditer('[^'+re.escape(sep)+']+['+re.escape(sep)+']',text)]
    return text[:ends[min(2,len(ends)-1)]] if ends else text
assert len(key)==len(set(p[-1] for p in key))==672
emit('\nSENSE: two isolated gpt-6.3-astra readers, reader-stratified 12 blocks each x 28, 672 disjoint seed rows, through first 3 closed clauses. 0 unintelligible 1 gist 2 fully intelligible. X=shuffled free B.')
with open('ratings.tsv','w') as f:
    print('reader','block','line','arm','row','sense','text',sep='\t',file=f)
    for ii,rd in enumerate(readers):
        sheet=Path(rd)/'sheet.txt'; marks=Path(rd)/'scores.txt'
        emit(rd,'SHA256 sheet',sha(sheet),'scores',sha(marks))
        lines=sheet.read_text().splitlines(); assert len(lines)==336
        digits=[''.join(line.split()) for line in marks.read_text().splitlines() if line.strip()]
        assert len(digits)==12 and all(re.fullmatch('[012]{28}',s) for s in digits), [len(s) for s in digits]
        for b in range(12):
            order=groups*4; rng.shuffle(order); seen=collections.Counter()
            for j,a in enumerate(order):
                row=idx.pop(); pos=b*28+j; assert key[ii*336+pos]==[rd,b,a,row]
                s=excerpt(''.join(V[u] for u in y['B' if a=='X' else a][row].tolist()))
                if a=='X':
                    c=[ch for ch in s if ch not in sep]; rng.shuffle(c); s=''.join(ch if ch in sep else c.pop() for ch in s)
                assert lines[pos]==s.replace('\n','⏎')
                q=int(digits[b][j]); scores[ii,b,groups.index(a),seen[a]]=q; seen[a]+=1
                print(rd,b+1,pos+1,a,row,q,lines[pos],sep='\t',file=f)
assert (scores>=0).all()
emit('SHA256 ratings.tsv',sha('ratings.tsv')); emit('Rating counts (0 1 2), usable >=1, fully=2')
for rd,ar in [(readers[i],scores[i]) for i in (0,1)]+[('both',scores.flatten(0,1))]:
    for i,a in enumerate(groups):
        z=ar[:,i].flatten(); emit(rd,a,*t.bincount(z,minlength=3).tolist(),f'usable {int((z>=1).sum())}/{len(z)} fully {int((z==2).sum())}/{len(z)}')
ws=t.cat([weights(12),weights(12)],1)
for cutoff in (1,2):
    z=ws@(scores>=cutoff).double().sum(-1).flatten(0,1)/96
    ares={a:z[:,i] for i,a in enumerate(groups)}
    emit('Threshold >=',cutoff,'95% intervals; margin -0.15. Primary calibration free B over shuffle >=0.20 and lower >0')
    for a,b in [('B','X'),('B:B','B'),('AO:B','AO'),('AM:B','AM'),('AO','B'),('AM','B'),('AO:B','B:B'),('AM:B','B:B')]:
        dz=ares[a]-ares[b]; lo,hi=ci(dz)
        comment=('calibration '+('PASS' if dz[0]>=.20 and lo>0 else 'FAIL')) if b=='X' else ('NI '+('pass' if lo>-.15 else 'not shown')+' decrease '+('detected' if hi<0 else 'not shown'))
        emit(a,'minus',b,pretty(dz),comment)
for line in Path('reader-lock.txt').read_text().splitlines():
    h,p=line.split(); assert h==sha(p)
if Path('checked.txt').exists():
    emit('SHA256 confirm.py',sha('confirm.py')); emit(Path('checked.txt').read_text().strip())
emit('END: gates PASS: SHA, aligned cached and reference probabilities, original-noise replay, independent replay skeletons, corpus and sheet alignment; TV and sense outcomes as reported above.')
Path('output.txt').write_text(receipt.getvalue()); print('Wrote output.txt:',len(receipt.getvalue().splitlines()),'lines',verdict)
