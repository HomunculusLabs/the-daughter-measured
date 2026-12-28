"""D143-v statistical verification. Run dpy replay.py first, then dpy analyze.py.
All results independently calculated; no imports from the D143 worker.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os,math,csv,gzip,re,json,hashlib,itertools,statistics
import torch as t
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64);t.set_grad_enabled(False)
assert t.get_num_threads()==1 and os.nice(0)==15
R=Path('../20261227-burn-D143'); own=Path.cwd(); model=Path('~/Projects/daughter-eim1'); cfg=model/'weights/daughter-eim1/config.json'
weights=cfg.with_name('model.safetensors')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
get=lambda f:(R/f).read_text(encoding='utf-8')
lines=['']+get('output.txt').splitlines()
log=open('output.txt','w',encoding='utf-8')
def write(*a): print(*a,file=log,flush=True)
replay=Path('replay.txt').read_text()
assert 'Replay OK' in replay and sha(Path('replay-risk.pt')) in replay
write('D143-v independent verification | 2026-12-27 | same-engine, verifying D143, not a new cohort')
write('own PREREG sha256',sha(own/'PREREG.md'),'replay.py',sha(own/'replay.py'),'analyze.py',sha(own/'analyze.py'))
write(replay)
meta=json.loads(get('sampling.json'))
assert sha(weights)==meta['before']==meta['after'] and sha(weights) in lines[3]
assert sha(cfg)==meta['config'] and sha(model/'daughter.py')==meta['model']
assert sha(R/'sample.py')==meta['source'] and sha(R/'poem.txt')==meta['poem']
for file in ['sample.py','analyze.py','poem.txt','blocks.tsv.gz','extra.py','PREREG.md',*meta['parts']]:
    assert sha(R/file) in get('output.txt'),file
reg=get('PREREG.md'); prefix=reg.partition('None at registration.\n');assert prefix[1] and 'AFTER' in prefix[2]
pre=hashlib.sha256(''.join(prefix[:2]).encode()).hexdigest()
assert pre==meta['reg'] and pre in lines[2] and pre in lines[468] and pre in get('sample.py')
frozen=hashlib.sha256(('\n'.join(lines[1:470])+'\n').encode()).hexdigest()
assert frozen in reg and frozen in lines[472] and frozen in get('extra.py')
assert (R/'sample.py').stat().st_mtime<(R/'poem.txt').stat().st_mtime<(R/'paths-000.pt').stat().st_mtime<(R/'paths-096.pt').stat().st_mtime<(R/'PREREG.md').stat().st_mtime<(R/'extra.py').stat().st_mtime
write('Original prereg prefix through None at registration. matches sampling manifest, pinned digest in pre-sample generator and registered log before/after:',pre)
write('Amended registration',sha(R/'PREREG.md'),'preserves that prefix. Output through DONE (incl. newline) matches post-verdict pin:',frozen)
write('Working tree chronology and checksums consistent; not an independent timestamp authority. Worker sources/manifest/config/poem hashes verified.')
for f in sorted(R.iterdir()):write('Worker receipt',f.name,sha(f))
assert meta['nice']==15 and meta['threads']==1 and not meta['time_stop'] and meta['n']==128
assert get('progress.log').splitlines()[-1].endswith('DONE sampling; n/frame 128')
assert len(meta['audits'])==len(set(tuple(k[:4]) for k in meta['audits']))
assert set(tuple(k[:4]) for k in meta['audits'])==set((f,a,p,g) for f in range(8) for a in range(0,128,32) for p in range(2) for g in range(2 if a<64 else 1))
for f,a,p,g,r,n,e in meta['audits']:
    assert r==(f*7+3+a//32)%32 and n==4*5 and e<1e-9
nchecked=sum(a[-2] for a in meta['audits']); mxe=max(a[-1] for a in meta['audits'])
assert f'{nchecked}/{nchecked}' in lines[12] and f'{mxe:.5g}' in lines[12]
write(f'Worker replay audit accounted for: {nchecked}/{nchecked} paths, max error {mxe:.5g}. Free full 80, shared 41–80 with donor identification.')
frames='~S ~初S ~S天 ~S的 ~S。 ~S天。 ~S又來了。 ~又是S天。'.split(); cues='春夏秋冬';words='花聲';vocab=json.loads(cfg.read_text())['vocab'];target=[vocab.index(x) for x in words]
assert all(x in lines[19] and x in reg and x in Path('../20261225-burn-D93/PREREG.md').read_text() for x in frames)
assert '0.85' in lines[20] and '1–40 / 41–80' in lines[20]
write(lines[19]);write(lines[20]);write(lines[26])
seeds=set(143270001+1000*f+j for f in range(8) for j in range(128)); assert len(seeds)==1024
old93=Path('../20261225-burn-D93/output.txt').read_text().splitlines()
assert '93000001 + 512*f + j' in old93[2] and not seeds.intersection(range(93000001,93000001+8*512))
assert 'BAN 花 first' in old93[431] and '[-0.074948, +0.012088]' in old93[431]
sd=(0.074948+0.012088)*160/1000*math.sqrt(len(seeds))/3.92
write('Frame set and fresh paired seeds vs D93 confirmed. Previous BAN first-花 planning SD',sd,'inflated 0.17, approximate planned MDE pp',100*2.802*.17/math.sqrt(len(seeds)))
old19=Path('../20261224-wave3-D19')
with gzip.open(old19/'corpus-BASE.txt.gz','rt') as src: poems=[line.rstrip('\n') for line in src]
assert len(poems)==5000 and all(len(row)==81 and row.startswith('~') for row in poems)
for i,w in enumerate(words):
    freq=sum(row[1:].count(w) for row in poems)
    assert f'written    {freq*100/len(poems):.1f}' in lines[22+i] and lines[22+i].split('reference: ')[1] in (old19/'output.txt').read_text()
    write('Recount D19 BASE:',w,freq,len(poems),f'{freq*100/len(poems):.1f} per 100 poems')

# Derive all exported scalar fields re-using no analysis functions or results.
raw={'free':[],'shared':[]}; risks=t.load('replay-risk.pt',weights_only=True,map_location='cpu')
for a in range(0,128,32):
    for key,val in t.load(R/f'paths-{a:03d}.pt',weights_only=True,map_location='cpu').items():raw[key].append(val)
allcells={}; context={}; maxrisk=0.
for key,pack in raw.items():
    x,p,win=[t.cat(items,dim=1) for items in zip(*pack)]
    # Permute to arm/step then frame, seed, mode, cue for forward sums.
    x=x.permute(3,5,0,1,2,4).long();p=p.permute(6,3,5,0,1,2,4)
    data={};context[key]=(x,p)
    for z,tok in enumerate(target):
        fields={}; code='FN'[z]
        for a,b in enumerate('BFN'):
            events=x[a]==tok; h=p[z,a,40:]; early=events[:40].any(0)
            # Identify first use by the *time* of first occurrence, not current token.
            when=t.where(events,t.arange(80).reshape(80,1,1,1,1),80).min(0).values
            prior=when[None]<t.arange(40,80).reshape(40,1,1,1,1)
            first=(when>=40)&(when<80)
            dx={'early_draw':early,'first_draw':first,'late_draw_count':events[40:].sum(0),
                'late_first_mass':h.masked_fill(prior,0.).sum(0),'late_repeat_mass':h.masked_fill(~prior,0.).sum(0),
                'late_total_mass':h.sum(0),'late_pre40_repeat':h.sum(0)*early,'late_new_repeat':h.masked_fill(~prior,0.).sum(0)*~early,
                'h41':h[0],'h41_first':h[0]*(when>=40)}
            fields.update({b+'_'+k:v.double() for k,v in dx.items()})
        H=p[z,3+z]
        # Separate log-survivals; compare to independent reverse recurrence from the model, not 1-prod.
        logS=t.log1p(-H).cumsum(0); e=logS[39]; half=logS[59]-e
        L=-t.expm1(logS[-1]-e); r=risks[key][:,:,:,z]
        maxrisk=max(maxrisk,(L-r[...,0]).abs().max().item(),(H[40]-r[...,1]).abs().max().item())
        fields.update(L=r[...,0],rel41=r[...,1],firsthalf=-t.expm1(half),secondhalf=half.exp()*(-t.expm1(logS[-1]-logS[59])),D_draw=fields[code+'_first_draw'],D_mass=fields[code+'_late_first_mass'])
        if key=='free':
            fields.update(eligible=e.exp(),early=-t.expm1(e),B_weighted=e.exp()*r[...,0],B41_weighted=e.exp()*r[...,1])
            assert (H[0]-p[z,0,0]).abs().max()<1e-10
        else:
            fields.update(eligible=1-fields['B_early_draw'],early=fields['B_early_draw'],B_weighted=fields['B_late_first_mass'],B41_weighted=fields['B_h41_first'])
        data.update({words[z]+'.'+k:v for k,v in fields.items()})
    allcells[key]=data
assert maxrisk<1e-10
write('Log-survival on all archived vs reverse recurrence on stock replay and release-step probabilities: max error',maxrisk)
# Scan ALL cells, including control/repeat measures, shared eligibility and identity fields.
records=0; fieldschecked=0; maxerr=0
with gzip.open(R/'blocks.tsv.gz','rt',encoding='utf8') as fp:
    src=csv.reader(fp,delimiter='\t'); col=next(src)
    assert col[:6]==['design','seed','frame','cue','donor','pointer'] and len(col)==len(set(col))
    for key,n in (('free',128),('shared',64)):
        assert set(col[6:])==set(allcells[key]); predicted=t.stack([allcells[key][k] for k in col[6:]],-1)
        supplied=[]
        for p,f,j,c in itertools.product(range(2),range(8),range(n),range(4)):
            row=next(src);records+=1
            assert len(row)==len(col) and row[:6]==[key,str(143270001+f*1000+j),str(f),cues[c],'-' if key=='free' else cues[j%4],('ON','OFF')[p]]
            supplied.append(list(map(float,row[6:])))
        vals=t.tensor(supplied).reshape(2,8,n,4,-1).permute(1,2,0,3,4)
        assert t.isfinite(vals).all()
        fieldschecked+=vals.numel();maxerr=max(maxerr,(vals-predicted).abs().max().item())
    assert next(src,None) is None
assert maxerr<1.e-10 and str(records) in lines[28]
write(f'blocks.tsv.gz complete and ordered: {records} rows, {len(col)} columns; all 6 identifying fields and {fieldschecked} scalar values checked; max abs discrepancy {maxerr:.6g}.')

# Recreate bootstrap with array of indices -> bincount per row, not worker resampling code.
def bootstrap(n,donors,seed=14327091):
    g=t.Generator().manual_seed(seed)
    rep=t.randint(n//donors,(4000,8,n//donors,donors),generator=g)
    idx=rep*donors+t.arange(donors)+n*t.arange(8).reshape(1,8,1,1)
    weights=t.stack([t.bincount(r,minlength=n*8) for r in idx.flatten(1)]).double()
    assert (weights.reshape(4000,8,n//donors,donors).sum(2)==n//donors).all()
    return t.cat([t.ones(1,n*8),weights],0)/(8*n)
W={'free':bootstrap(128,1),'shared':bootstrap(64,4)}
def apply(w,data): return (w@data.flatten(0,1).flatten(1)).reshape(len(w),*data.shape[2:]) if data.ndim>2 else w@data.flatten()
def gap(a):return a[...,0]-a[...,1:].mean(-1)
def pair(a):return t.stack([a[...,0],a[...,1:].mean(-1)],-1)
def ci(y):return t.quantile(y[1:],t.tensor([.025,.975])).tolist()
def fmt(y,d=3,scale=100):
    lo,hi=ci(y*scale)
    return f'{y[0]*scale:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]'
verified=set()
def match(i,*items):
    assert all(s in lines[i] for s in items),(i,items,lines[i])
    write('worker',i,'matched statistic(s):',lines[i]);verified.add(i)
def compare(i,y,d=3,rr=False):
    q=pair(y); texts=[f'{100*q[0,0]:.{d}f} vs {100*q[0,1]:.{d}f}',fmt(gap(y),d)]
    if rr:
        ratio=q[:,0]/q[:,1];lo,hi=ci(ratio);texts.append(f'RR {ratio[0]:.4f} [{lo:.4f}, {hi:.4f}]')
    match(i,*texts)
def flat(key,w,col):return allcells[key][w+'.'+col]
write('\nModel replay and numerical receipt reconciliation (worker output line numbers).')
res={key:{c:apply(W[key],v) for c,v in table.items()} for key,table in allcells.items()}
for key,p,origin,decision in [('free',0,45,454),('free',1,141,457),('shared',0,236,460),('shared',1,326,463)]:
    a=res[key]; effects=[]
    for z,w in enumerate(words):
        def val(col):return a[w+'.'+col][:,p]
        row=origin+z*(45 if key=='free' else 42)
        for i,col,places in [(row,'L',3),(row+2,'firsthalf',3),(row+3,'secondhalf',3),(row+4,'D_draw',3),(row+6,'D_mass',3),(row+10,'rel41',5)]: compare(i,val(col),places,True)
        for i,col,d in [(row+1,'L',3),(row+11,'rel41',5)]:match(i,*[f'{c} {x*100:.{d}f}' for c,x in zip(cues,val(col)[0])])
        rawdraw=flat(key,w,'D_draw')[:,:,p].flatten(0,1); n=len(rawdraw)
        match(row+5,f'春 {int(rawdraw[:,0].sum())}/{n} other {int(rawdraw[:,1:].sum())}/{3*n}', ' '.join(str(int(k)) for k in rawdraw.sum(0)))
        compare(row-8,val('early'),3,True);compare(row-4,val('B_weighted'),3,True)
        eligible=pair(val('B_weighted'))/pair(val('eligible'));compare(row-1,eligible,3,True)
        match(row+16,fmt((val('L')-val('B_weighted')).mean(1)))
        match(row+19,fmt(val('L').mean(1)-val('B_weighted').mean(1)/val('eligible').mean(1)))
        other='NF'[z]
        compare(row+20,val(other+'_late_first_mass'),3,True)
        match(row+23,fmt(gap(val(other+'_late_first_mass')-val('B_late_first_mass'))))
        for i,col in enumerate(['late_total_mass','late_first_mass','late_repeat_mass','late_pre40_repeat','late_new_repeat','late_draw_count']):
            compare(row+25+i,val('B_'+col),3,True)
        effects.append((gap(val('L')),gap(val('rel41'))))
        match(decision+z,fmt(effects[-1][0]),fmt(effects[-1][1],5))
    match(decision+2,fmt(effects[0][0]-effects[1][0]),fmt(effects[0][1]-effects[1][1],5))
    if decision==454:match(125,fmt(effects[0][0]-effects[1][0]))
for k,start in [('free',406),('shared',416)]:
    for i,c in enumerate(['L','rel41']):
        y=res[k]['花.'+c]; match(start+i,fmt(gap(y[:,0])-gap(y[:,1]),3 if i==0 else 5))
primary=flat('free','花','L')[:,:,0];obs=gap(primary);boot=gap(res['free']['花.L'][:,0]);low,high=ci(boot)
assert t.allclose(boot[1:],obs.flatten()[t.randint(128,(4000,8,128),generator=t.Generator().manual_seed(14327091))+128*t.arange(8).reshape(1,8,1)].mean((1,2)))
bar=.015;tag='SUPPORTED' if boot[0]>=bar and low>0 else ('REFUTED' if high<bar else 'INCONCLUSIVE')
specificity=low>0 and ci(boot-gap(res['free']['聲.L'][:,0]))[0]>0
match(466,tag,'+1.50',fmt(boot),f'supported={specificity}')
# Precision, cue calibration and checks unconnected to actual treatment success.
term=obs-obs.mean(1,keepdim=True); se=math.sqrt((term**2).sum().item()/(128-1)/8/1024)
se_mde=se*(statistics.NormalDist().inv_cdf(.975)+statistics.NormalDist().inv_cdf(.8))
match(29,f'{100*se:.4f}',f'{100*se_mde:.4f}')
index=t.randint(4,(20,1024,100),generator=t.Generator().manual_seed(14327092)).permute(0,2,1).reshape(2000,1024)
q=primary.flatten(0,1);nullgap=t.stack([q[:,k]-q[:,[u for u in range(4) if u!=k]].mean(1) for k in range(4)],1)
null=nullgap[t.arange(1024),index].mean(1); nl,nh=t.quantile(null,t.tensor([.025,.975]));sens=float((null+bar>nh).double().mean())
match(30,f'[{nl*100:+.4f}, {nh*100:+.4f}]',f'{int((null>=bar).sum())}/2000',f'{100*sens:.2f}%')
initial=context['free'][1][0,0,0,:,:,0]
assert (initial==initial[:,:1]).all()
match(31,f'{100*gap(initial).mean():+.5f}')
write(f'Independent stratified normal interval pp {(obs.mean()-1.959964*se)*100:+.4f} to {(obs.mean()+1.959964*se)*100:+.4f}.')
write('Paired raw vs integrated contrast check (integrated minus actual pp):',fmt(boot-gap(res['free']['花.D_draw'][:,0])))
for i,frame in enumerate(frames):
    match(444+i,frame,*[f'{u*100:.4f}' for u in primary[i].mean(0)],f'Δ {obs[i].mean()*100:+.4f}')
loo=(obs.sum()-obs.sum(1))/(7*128)*100
write('Verifier-only stress: leave-one-frame-out primary point range pp',float(loo.min()),float(loo.max()),'(registered inference is for fixed frames).')
normal=statistics.NormalDist()
write('Normal approximation power to reject zero at +1.50 pp (not the power to pass a magnitude rule at its own boundary)',1-normal.cdf(1.959964-bar/se)+normal.cdf(-1.959964-bar/se))
# Post-verdict controls. Independent ratio-of-probabilities then log, with whole-block denominators.
X,P=context['shared']
for a in range(3):
    keep=(~t.isin(X[a,:40,:,:,0,0],t.tensor(target))).all(0)
    ratio=P[0,a,40]/P[1,a,40]; logr=ratio.log();err=((logr[:,:,0]-logr[:,:,1])[keep]).abs().max().item();assert err<1e-9
    contrast=gap(logr[:,:,0]); positive=int((contrast[keep]>0).sum());den=int(keep.sum())
    def selected(x):return apply(W['shared'],x*keep)/apply(W['shared'],keep.double())
    c=selected(contrast);val=c.exp();l,h=ci(val)
    match(475+3*a,f'{den}/512',f'{positive}/{den}',fmt(c,5,1),f'{val[0]:.5f} [{l:.5f}, {h:.5f}]')
    for z in range(2):match(476+3*a+z,fmt(selected(gap(P[z,a,40,:,:,0])),5))
    write('ON/OFF log ratios: max error over noncopyable pairs',err)
for p in range(2):
    free=gap(flat('free','花','rel41')[:,:,p]);shared=gap(flat('shared','花','rel41')[:,:,p])
    for i,d in enumerate([free[:,:64],free[:,64:],free,shared]):
        s='free' if i==2 else 'shared';dist=apply(W[s],d); strata=1 if s=='free' else 4
        by=d.reshape(8,-1,strata);without=(by.sum(1,keepdim=True)-by)/(by.size(1)-1)
        influence=(without-by.mean(1,keepdim=True)).abs().max()/(strata*8)
        match(485+p*4+i,fmt(dist,5),f'{100*influence:.5f}')
write('Statistical ledger: independently matched',len(verified),'worker result lines including all numerical claims and direct contrasts used by brief, index and follow-up.')
# Tie the numerical tokens to specific sections of that output, not arbitrary substring hits.
write('\nNumeric source map by document line -> eligible worker output lines')
receipts={2:[19],4:[1],6:[466],10:[19,20],12:[20,45,46,141,454,466],14:[20],16:[454],17:[457],18:[460],19:[463],21:[17,20,55,246,485,486],23:[20,37,41,44,69,70,73,169],25:[22,23,61,64,68,90,106,109,125],27:[12,13,15,20,26,49,50],33:[474,475]}
write('2026-12-27 verifier implementation note: first run of this ledger stopped on the frontmatter eim1 (KeyError: 2); mapped to EIM-1 design line. No change to statistics.')
write('2026-12-27 verifier implementation note: second pass read the hyphen of step-41 in followups.json as a negative sign. Parse hyphenated words separately from signed results.')
assert get('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert all('\n## '+s+'\n' in get('brief.md') for s in ['Verified','What it means','Open questions'])
assert len(get('index_line.txt').splitlines())==1
follow=json.loads(get('followups.json'));assert 0<len(follow)<=2 and all(set(f)=={'title','goal'} for f in follow)
for name,ledger in [('brief.md',receipts),('index_line.txt',{1:[1,20,45,246,466]}),('followups.json',{1:[1,474,475]})]:
    n=0
    for i,row in enumerate(get(name).splitlines(),1):
        xs=re.findall(r'(?:(?<![A-Za-z])[+-])?\d+(?:\.\d+)?',row)
        if not xs:continue
        ns=ledger[i];out=' '.join(lines[j] for j in ns)
        missing=[tok for tok in xs if not re.search(r'(?<![\d.])'+re.escape(tok)+r'(?!\d|\.\d)',out)]
        write(name,i,'->',ns,' '.join(xs),'missing',missing);assert not missing
        n+=len(xs)
    write(f'{name} {n}/{n} numeric references verified')
assert sha(weights)==meta['before'] and sha(own/'PREREG.md')=='22f2b8a58e969000b8115ce5d2f6a867bde8e49c1be046c41e1df55066f1113d'
write('Weights unchanged after verifier',sha(weights));write('D143-v numerical checks complete:',tag,'at +1.50 pp.')
log.close()
print('Verified model, statistics, block export, receipts:',tag,fmt(boot),'step 41 shared',fmt(gap(res['shared']['花.rel41'][:,0]),5))
