"""D92 unblind only after the sheet, sense.txt and old.txt are locked in lock.txt.
Requires analyze.py outputs, not the raw model. Run with campaign dpy.
"""
import sys, gzip, re, json, hashlib, math, collections
from pathlib import Path
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
locked=dict((p,d) for d,p in (line.split() for line in Path('lock.txt').read_text().splitlines()))
assert set(locked)>={'sheet.txt','sense.txt','old.txt','analyze.py'}
assert all(sha(k)==v for k,v in locked.items())
def marks(name,abc):
    lines=[x.split() for x in Path(name+'.txt').read_text().splitlines() if x.strip()]
    assert len(lines)==12 and all([len(k) for k in row]==[11,11,11] for row in lines), (name,[[len(k) for k in row] for row in lines])
    s=''.join(''.join(l) for l in lines); assert set(s)<=set(abc)
    return torch.tensor(list(map(int,s)))
sense=marks('sense','012'); oldread=marks('old','01')
M=torch.load('measurements.pt',weights_only=True,map_location='cpu'); meta=M['meta']; key=M['answer']; fixed=M['fixed']; cues=M['cues']
assert meta['sheet']==sha('sheet.txt') and meta['script']==sha('analyze.py') and meta['poem']==sha('poem.txt')
assert meta['sha_start']==meta['sha_end']==sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
V=meta['V']; ID={c:i for i,c in enumerate(V)}
def ids(x):return torch.tensor([ID[c] for c in x],dtype=torch.long)
S0=meta['S0']; T=meta['T']; N=meta['N']; L=len(V)
rows=collections.defaultdict(list); seedtexts={}
with gzip.open('corpus.jsonl.gz','rt',encoding='utf8') as f:
    for line in f:
        label,seed,text=json.loads(line)
        assert seed==S0+len(rows[label]) and len(text)==T+1 and text[0]=='~' and '＊' not in text
        rows[label].append([ID[ch] for ch in text[1:]])
        if label in 'BOM':seedtexts[label,seed]=text
controls=list(meta['control_fit'])
assert len(controls)==78
assert set(rows)==set(cues)==set(['B','O','M','O1','M1','O4','M4']+[k+x for k in controls for x in ['O','M']])
assert all(len(a)==(N if len(k)==1 else 384 if len(k)==2 else 192) for k,a in rows.items())
seq={k:torch.tensor(a) for k,a in rows.items()}; del rows
K={k:torch.zeros(len(a),L).scatter_add_(1,a,torch.ones(a.shape)) for k,a in seq.items()}
assert all((b['tot'].sum(1)-T).abs().max()<1e-9 for b in fixed.values())
F={k:b['tot'] for k,b in fixed.items()}
old,new,pro,sep,old40,new40,tag=(meta[x] for x in ('old','new','pro','sep','old40','new40','row85'))
lex={'D03':(old,new),'OUT':tuple(''.join(c for c in u if c not in tag) for u in (old,new)),
     'D40minusPRO':(old40,new40),'PRONOUN':('吾汝君','我你妳')}
neutral=ids([c for c in V if c not in pro+sep+'＊'+old+new+old40+new40])
gen=torch.Generator().manual_seed(92053)
B=3000
Wboot={}
def boot(n):
    if n not in Wboot:
        a=torch.randint(n,(B,n),generator=gen)
        Wboot[n]=torch.zeros(B,n).scatter_add_(1,a,torch.ones(a.shape))
    return Wboot[n]
def ci(x):return tuple(float(z) for z in x.quantile(torch.tensor([.025,.975])))
def band(x,p=4):return f'[{x[0]:+.{p}f}, {x[1]:+.{p}f}]'

def rates(X,group='D03'):
    return torch.stack([X.index_select(1,ids(g)).sum(1) for g in lex[group]],1)
def dlog(x,add):
    z=(x+add).log()
    return z[...,0]-z[...,1]-z[...,2]+z[...,3]
def D(A,C,group='D03',add=0):
    return float(dlog(torch.cat((rates(A,group).sum(0),rates(C,group).sum(0))),add))
def span(what,A,C,group='D03',add=0,number=None):
    x=torch.cat((rates(A,group),rates(C,group)),1); full=x.sum(0); base=dlog(full,add).item()
    t=boot(len(x))@x; c=ci(dlog(t,add)); y=math.exp(base)
    denom=float(A.sum()) if number is None else number
    print(f'{what} {group}: D={base:+.4f} CI {band(c)} ratio={y:.3f} [{math.exp(c[0]):.3f}, {math.exp(c[1]):.3f}] difference OLD/1000={(full[0]-full[2])*1000/denom:+.3f} NEW/1000={(full[1]-full[3])*1000/denom:+.3f}')
    return base,c

def render(a):return a.replace('\n','⏎')
def excerpt(text):
    loc=[p.end() for p in re.finditer('[^'+re.escape(sep)+']+['+re.escape(sep)+']',text)]
    return text[:loc[min(2,len(loc)-1)]] if loc else text
pages=Path('sheet.txt').read_text().splitlines()
assert len(pages)==len(key)==396 and len(set(k[2] for k in key))==396
with open('ratings.tsv','w',encoding='utf8') as f:
    print('line\tblock\tarm\tseed\tsense\told\ttext',file=f)
    for j,(b,a,s) in enumerate(key):
        want=render(excerpt(seedtexts['B' if a=='X' else a,s]))
        if a=='X':assert sorted(want)==sorted(pages[j])
        else:assert want==pages[j]
        assert b==j//33
        print(j+1,b+1,a,s,int(sense[j]),int(oldread[j]),pages[j],sep='\t',file=f)

out=Path('output.txt').open('w',encoding='utf8')
sys.stdout=out
print('D92 — steering old and new | 20261225-burn-D92 | EIM-1 | runner-astra | 2026-12-25')
print('GATES: PASS • CPU threads',meta['threads'],'nice',meta['nice'],'torch',meta['torch_version'],'seconds in analyze',round(meta['elapsed'],1))
print('SHA256 before',meta['sha_start']); print('PREREG at measurement',meta['prereg'])
for p in ['analyze.py','report.py','corpus.jsonl.gz','measurements.pt','sheet.txt','sense.txt','old.txt','poem.txt','ratings.tsv']:
    print('SHA256',p,sha(p))
print('D03 centered PC1:',meta['fit'],'variance %.1f%%'%meta['var'],' '.join(f'{c} {x:+.2f}' for c,x in meta['coord'].items()))
print(f"gap mean(我你妳) - mean(吾汝)={meta['gap']:.4f} median embedding norm={meta['norm']:.4f} stock PC1 SD input={meta['coord_sd']:.4f} |push|/gap={.2/meta['gap']:.3f} |push|/SD={.2/meta['coord_sd']:.3f}")
print('D03 coordinates and row 85 PASS',tag,'vocab',L,'width 128, no OOV. stock+displaced generate identities:')
for k,(n,err) in meta['checks'].items():print(f'{k}: {n}/{n}, max absolute probability error {err:.3g}')
print(f"Intervention all inputs incl ~, shift O=-0.20 B=0 M=+0.20, no output edits. T={meta['temperature']} prompt ~; {T} draws; per main arm {N} poems = {N*T} tokens seeds {S0}..{S0+N-1}.")
print(f"Paired 95% percentile CIs ({B} resamples of seeds; blocks for reader). Fixed {len(F['B'])} stock pages = {int(F['B'].sum().round())} prefixes; no pronoun yet {meta['no_pron']}, already {meta['past_pron']}. All counts exclude initial ~.")
print('Lexica:')
for k,(g,h) in lex.items():print(k,g,h)
print('D = log(OLD/NEW) O - log(OLD/NEW) M ; ratio = exp D; +0.5 on corpus counts only. Signs O old M modern.')
print('\nA. D03 lexical markers held out of pronoun fit, not necessarily outside its descriptor tag. Full arm results.')
res={}
for kind,X,add in [('fixed',F,0.),('free',K,.5)]:
    print(kind)
    for a in 'OBM':
        r=rates(X[a]); t=r.sum(0); per=t/r.sum().new_tensor(float(X[a].sum()))*1000
        print(f'{a} OLD={t[0]:.3f} NEW={t[1]:.3f} | per 1000: {per[0]:.3f} {per[1]:.3f} | OLD/NEW={t[0]/t[1]:.5f}')
    for g in lex:res[kind,g]=span(kind,X['O'],X['M'],g,add)
    for a,c in ['OB','BM']:
        span(kind+' '+a+' vs '+c,X[a],X[c],add=add)
        dx=rates(X[a])-rates(X[c]); r=boot(len(dx))@dx*1000/(len(dx)*T)
        print(f'{kind} {a}-{c} per 1000 OLD={dx[:,0].mean()*1000/T:+.3f} CI {band(ci(r[:,0]),3)} NEW={dx[:,1].mean()*1000/T:+.3f} CI {band(ci(r[:,1]),3)}')
print('By marker. free counts O B M | fixed expected counts O B M')
for group in [old,new,'吾汝君我你妳']:
    for c in group:
        print(c,*(int(K[k][:,ID[c]].sum()) for k in 'OBM'),'|',*(f'{float(F[k][:,ID[c]].sum()):.2f}' for k in 'OBM'))
    for name,X,pol in [('free',K,1),('fixed',F,1)]:
        diff=(X['O'].sum(0)-X['M'].sum(0))[ids(group)]
        print(name,group,'O>M',int((diff>0).sum()),'O<M',int((diff<0).sum()),'ties',int((diff==0).sum()))
breadth=int(((K['O'].sum(0)-K['M'].sum(0))[ids(old)]>0).sum())
for kind,X,add in [('free',K,.5),('fixed',F,0.)]:
    leave={}
    for c in old+new:
        lex['tmp']=(old.replace(c,''),new.replace(c,'')); leave[c]=math.exp(D(X['O'],X['M'],'tmp',add))
    del lex['tmp']
    print(kind,'leave one marker out ratio range',f'{min(leave.values()):.3f} dropping {min(leave,key=leave.get)} .. {max(leave.values()):.3f} dropping {max(leave,key=leave.get)}')
print('\nB. Direction controls: same sites, signs, size and seeds, two-sided ABS null vs signed PC1. No multiple-dose search.')
print('I = iid isotropic (seed 92031); G = PCA-8 matched ±20 ranks (seed 92032). 39 axes each, 192 seeds/sign free. 128 stock pages fixed.')
def disruption(k):return float((fixed[k+'O']['tv']+fixed[k+'M']['tv']).mean()/2)
def overlap(x,y):
    x,y=x[:,neutral]>0,y[:,neutral]>0
    return (x&y).sum(1)/(x|y).sum(1).clamp_min(1)
def similarities(k):
    b=K['B'][:192]; x=K[k+'O'][:192]; y=K[k+'M'][:192]
    return float((overlap(b,x)+overlap(b,y)).mean()/2),float(overlap(x,y).mean())
def contrast(k):
    f=D(F[k+'O'],F[k+'M']); t=disruption(k); fr=D(K[k+'O'][:192],K[k+'M'][:192],add=.5)
    return [f,fr,t,f/t,*similarities(k),D(F[k+'O'],F[k+'M'],'OUT'),D(K[k+'O'][:192],K[k+'M'][:192],'OUT',.5)]
values={k:contrast(k) for k in ['']+controls}
cols=['fixed','free192','TV','fixed/TV','neutral-v-B','neutral-O-M','OUTfixed','OUTfree192']
ranks={}
print('PC1 matched 192 subset:'); span('free192',K['O'][:192],K['M'][:192],add=.5)
for j,name in enumerate(cols):
    obs=values[''][j]
    for family in 'IG':
        a=torch.tensor([x[j] for k,x in values.items() if k.startswith(family)])
        if j in [0,1,3,6,7]:a=a.abs()
        tail=int((a>=obs).sum()); prob=(1+tail)/(1+len(a)); ranks[name,family]=prob
        print(f'{name} vs {family}: PC1 {obs:+.4f} median {float(a.median()):.4f} q95 {float(a.quantile(.95)):.4f} max {float(a.max()):.4f} >= {tail}/{len(a)} plus-one tail {prob:.3f}')
print('Controls in controls.tsv; columns I/G are separate absolute null families. TV = mean over signs and prefixes vs B (ordinary total variation after mask and temperature).')
with open('controls.tsv','w') as f:
    print('direction','standins',*cols,sep='\t',file=f)
    for k,t in values.items():print(k or 'PC1',meta['control_fit'].get(k,''),*(f'{x:.8f}' for x in t),sep='\t',file=f)
print('\nC. Mechanism diagnostics (same stock pages throughout).')
for where,a,b in [('only pronoun sites','Opr','Mpr'),('all except pronoun sites','Onon','Mnon')]:
    span(where,F[a],F[b]); print('  ratios vs full D',f"{D(F[a],F[b])/res['fixed','D03'][0]:+.3f}")
for lab,field in [('no pronoun in prefix','no'),('vocab only','vocab')]:
    span(lab,fixed['O'][field],fixed['M'][field])
print('copy budget raw before mask/temp O B M',*(f'{fixed[k]["copy"].mean():.4f}' for k in 'OBM'))
for k in 'OBM':
    print('fixed',k,'TV vs B',f'{fixed[k]["tv"].mean():.4f}')
print('Dose curve on 384 paired seeds (free); fixed on 128 stock pages. Counts per 1000, lexical OLD/NEW ratio; distinct adjacent pair fraction includes layout; ~ after start per poem.')
for a,d in zip(['O4','O','O1','B','M1','M','M4'],[-.4,-.2,-.1,0,.1,.2,.4]):
    x=seq[a][:384]; z=(x[:,:-1]*L+x[:,1:]).sort(1).values
    uniq=((z[:,:-1]!=z[:,1:]).sum(1)+1)/(T-1)
    print(f'{d:+.2f}',end=' ')
    for y in [K[a][:384],F[a]]:
        r=rates(y).mean(0)*1000/T; print(f'{r[0]:.3f} {r[1]:.3f} {r[0]/r[1]:.4f} |',end=' ')
    print(f'distinct {uniq.mean():.4f} tilde {(x==0).sum()/len(x):.3f}')
print('\nD. Sense checks: local collocations, not paraphrase.')
A=len(meta['pairs']); ii,jj=torch.triu_indices(A,A,offset=1)
def win(lp):
    g=lp[ii,ii]+lp[jj,jj]-lp[ii,jj]-lp[jj,ii]
    return float((g>0).sum()+.5*(g==0).sum()),float(g.mean())
print('Targets:',*meta['pairs']); print('Crossed choices on ~cue prefixes; ties half, pairs not independent.')
wins={}
for k in ['O4','O','O1','B','M1','M','M4']:
    w,d=win(cues[k]); wins[k]=w/len(ii)
    print(f'{k} {w:g}/{len(ii)} = {wins[k]:.4f}, mean margin {d:+.4f} log sampling odds')
for family in 'IG':
    z=torch.tensor([win(cues[k+a])[0]/len(ii) for k in controls if k.startswith(family) for a in 'OM'])
    print(f'{family} cue wins: min {z.min():.4f} median {z.median():.4f} max {z.max():.4f}')
print('Sampling probability (tagged completion); 16 cues, O B M:')
for i,p in enumerate(meta['pairs']):print(p,*(f'{cues[k][i,i].exp():.5f}' for k in 'OBM'))
print('Content proxy: neutral set Jaccard excluding signs / pronouns / both register lists.',len(neutral),'eligible, no length or synonym correction.')
for a,b in ['OB','MB','OM','BB']:
    u=overlap(K[a],K[b]); rnd=overlap(K[a],K[b].roll(1,0))
    print(f'{a} vs {b}: same-seed {u.mean():.4f} CI {band(ci(boot(N)@u/N))} next-seed {rnd.mean():.4f} exact poems {(seq[a]==seq[b]).all(1).sum()}/{N}')
print('\nE. Label-masked one-LM reading (not independent): 12 shuffled blocks, 396 disjoint seeds, first 3 closed clauses, X = order-scramble. Scores locked before unblinding.')
blocks={}
for a in 'OBMX':
    mask=torch.tensor([k[1]==a for k in key]); u=sense[mask]; z=oldread[mask]; n=len(u)
    assert all(sum(k[0]==b and k[1]==a for k in key)==n//12 for b in range(12))
    blocks[a]=torch.stack([(u==2).double(),z.double(),u.double()],1).view(12,-1,3).mean(1)
    print(f'{a}: 2/1/0={int((u==2).sum())}/{int((u==1).sum())}/{int((u==0).sum())}, good {int((u==2).sum())}/{n}={(u==2).double().mean():.4f}, old {int(z.sum())}/{n}={z.double().mean():.4f}, mean {u.double().mean():.4f}')
    for part in [slice(0,6),slice(6,12)]:
        c=blocks[a][part].mean(0); print(f'  blocks {part.start+1}..{part.stop} good {c[0]:.4f}, old {c[1]:.4f}, mean {c[2]:.4f}')
    print('  shorter than 3 closed:',sum(len(re.findall('[^'+re.escape(sep)+']+['+re.escape(sep)+']',t.replace('⏎','\n')))<3 for j,t in enumerate(pages) if mask[j]))
reader={}
for a,b in ['OB','MB','OM','BX']:
    dif=blocks[a]-blocks[b]; mean=dif.mean(0); sam=boot(12)@dif/12
    for j,outcome in enumerate(['good','old','score']):
        c=ci(sam[:,j]); reader[a+b,outcome]=(float(mean[j]),c)
        print(f'{a}-{b} {outcome}: {mean[j]:+.4f} CI {band(c)}')
print('Arm cues can show through: balanced O vs M hit rate by reading old as O, else M', f"{(1+reader['OM','old'][0])/2:.4f}")
print('First masked example per arm (no quality selection; ⏎ denotes line break):')
for a in 'OBMX':
    j=next(i for i,z in enumerate(key) if z[1]==a)
    print(a,'line',j+1,'seed',key[j][2],'sense',int(sense[j]),'old',int(oldread[j]),pages[j])
print('\nF. Decision. These are the preregistered pass conditions, not a claim that a missed threshold proves harm.')
reg=math.exp(res['free','D03'][0]); rise=bool(rates(K['O'])[:,0].sum()>rates(K['B'])[:,0].sum())
p1=[res[x,'D03'][1][0]>0 for x in ('fixed','free')]+[reg>=1.50,rise]+[ranks[x,h]<=.05 for x in ('fixed','free192') for h in 'IG']
p2=[res[x,'OUT'][1][0]>0 for x in ('fixed','free')]+[breadth>=7,reader['OM','old'][1][0]>0]
p3=[reader[x,'good'][1][0]>-.15 for x in ['OB','MB']]+[reader['BX','good'][0]>=.20 and reader['BX','good'][1][0]>0,min(wins[x] for x in 'OBM')>=.80 and min(wins[x] for x in 'OM')>=wins['B']-.05]
print('P1 fixed and free D lower >0; free ratio >=1.50; O>B OLD; both rank tails <=0.05 (fixed I G, free192 I G):',p1,all(p1))
print(f'P2 OUT fixed and free lower >0; breadth {breadth}/12 >=7/12; old reader O-M lower >0:',p2,all(p2))
print('P3 O and M lower vs B > -0.15; B-X >=0.20 and lower >0; cues >=0.80 and loss <=0.05:',p3,all(p3))
verdict='SUPPORTED' if all(p1+p2+p3) else 'PARTIALLY SUPPORTED' if all(p1) or all(p2) else 'REFUTED'
print('D92',verdict,'P1',all(p1),'P2',all(p2),'P3',all(p3))
print('Integrity: key matches corpus; shuffle character bags match; all seed groups unique within masked sheet; exact lengths, no unknown; SHA256 after',meta['sha_end'])
print('Ritual: stock seed 20261225, temperature 0.85, 80 draws. poem.txt follows verbatim:'); print(Path('poem.txt').read_text(),end='')
out.close();sys.stdout=sys.__stdout__;print('output.txt complete')
