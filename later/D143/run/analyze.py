"""D143. Run dpy analyze.py from this directory. Runs sampling if needed.
Pure Torch CPU. No retraining. See PREREG.md. Notation: B normal (seasons banned),
F flower and N sound delayed, f/n auxiliary no-hit paths for first-event integration.
"""
import sys
sys.dont_write_bytecode=True
import os, time, math, json, gzip, itertools, statistics, re
from pathlib import Path
import sample as G
from sample import t, FRAMES, CUES, WORDS, ARMS, N, STEP, T, TEMP, HALF, REG, SHA, WEIGHT, sha

B=4000; NULL=2000; BAR=.015; BS=14327091; PS=14327092

def say(*a):
    print(*a,file=out,flush=True)

def gate(label,ok):
    say('PASS' if ok else 'FAIL',label)
    if not ok: raise ValueError(label)

def proof():
    # Toy enumeration only: 2 steps early, 2 late, target=2. Nontrivial hazards and
    # contexts. Check likelihood identities against direct ancestral probabilities.
    def prob(h):
        x=(1+sum((i+1)*v for i,v in enumerate(h)))%5
        return (.12+.04*x,.66-.09*x,.22+.05*x)
    exact=[0.,0.,0.,0.]
    for seq in itertools.product(range(3),repeat=4):
        a=b=1.
        for i,c in enumerate(seq):
            q=prob(seq[:i]); a*=q[c]; b*=q[c] if i>=2 else (q[c]/(1-q[2]) if c!=2 else 0)
        if 2 not in seq[:2]:
            exact[0]+=a; exact[1]+=a*(2 in seq[2:]); exact[2]+=b*(2 in seq[2:]); exact[3]+=b*(seq[2]==2)
    integ=[0.,0.,0.,0.]
    for seq in itertools.product(range(2),repeat=4):
        q=[prob(seq[:i]) for i in range(4)]
        base=math.prod(x[c]/(1-x[2]) for x,c in zip(q,seq))
        s=math.prod(1-x[2] for x in q[:2]); l=1-math.prod(1-x[2] for x in q[2:])
        for i,v in enumerate([s,s*l,l,q[2][2]]): integ[i]+=v*base
    err=max(abs(a-b) for a,b in zip(exact,integ))
    gate('enumerable toy (not model data), eligibility, B first-late, delayed first-late and h at release: max error %.4g'%err,err<1e-12)

def read(m):
    info=json.loads(Path('sampling.json').read_text()); n=info['n']
    gate('PREREG.md registered prefix sha256 '+REG,G.prereg()==info['reg']==REG)
    gate('CPU torch '+info['version']+' float64, threads=1 nice=15, model sha256 before '+SHA,
         sha(WEIGHT)==info['before']==info['after']==SHA and info['threads']==1 and info['nice']==15)
    gate('sampler sha256 '+info['source']+' model code '+info['model']+' config '+info['config'],
         sha('sample.py')==info['source'] and sha(Path(G.WDIR).parents[1]/'daughter.py')==info['model'] and sha(Path(G.WDIR)/'config.json')==info['config'])
    say('analysis sha256',sha(__file__))
    gate('stock ritual poem, separate seed 20261227, sha256 '+info['poem'],sha('poem.txt')==info['poem'] and Path('poem.txt').read_text()==m.generate('~',T,TEMP,G.RITUAL)+'\n')
    gate(f'planned n/frame={N}, actual={n}, timing fallback={info["time_stop"]}',n in range(STEP,N+1,STEP) and info['time_stop']==(n<N))
    parts={'free':[],'shared':[]}
    for j in range(0,n,STEP):
        f=f'paths-{j:03d}.pt'; gate(f+' sha256 '+info['parts'][f],sha(f)==info['parts'][f])
        d=t.load(f,map_location='cpu',weights_only=True)
        assert set(d)==({'free','shared'} if j<64 else {'free'})
        for k,v in d.items(): parts[k].append(v)
    aud=info['audits']; mx=max(a[-1] for a in aud); trials=sum(a[-2] for a in aud)
    gate(f'full-forward causal replay vs stream including pointer-off independent reference: {trials}/{trials} paths match multinomial (late draws on transplants); max absolute target probability error {mx:.5g} <1e-9',
         len(aud)==sum(len(l) for l in parts.values())*8*2 and mx<1e-9 and all(a[-2]==20 for a in aud))
    groups={}; ban=t.tensor([1]+m.encode(CUES)); ids=m.encode(WORDS)
    for key,rows in parts.items():
        k=n if key=='free' else min(n,64)
        x,h,w=(t.cat(u,dim=1) for u in zip(*rows))
        shape=(8,k,2,5,4,T); assert x.shape==shape and h.shape==shape+(2,) and w.shape==(8,k,2,2,4,T)
        gate(f'{key}: {k} seeds/frame = {8*k} paired blocks; {8*k*24} full and {8*k*16} auxiliary paths; archive IDs and scores finite & valid; zero seasons or unknown in generated positions',
             x.min()>=0 and x.max()<len(m.vocab) and not t.isin(x,ban).any() and t.isfinite(h).all() and (h>=0).all() and (h<1).all())
        st=0 if key=='free' else HALF
        for a,v in enumerate(ids):
            real=x[:,:,:,1+a]; aux=x[:,:,:,3+a]; hits=real==v
            win=w[:,:,:,a].clone(); win[...,:40]=False
            alive=win.long().cumsum(-1)==win.long()
            assert not hits[...,:40].any() and not (aux==v).any()
            assert t.equal(win&alive,hits&alive) and ((~alive)|win|(aux==real)).all()
            assert (h[:,:,:,1+a]-h[:,:,:,3+a]).abs()[alive].max()<1e-9
            if key=='free':
                b=x[:,:,:,0]; y=w[:,:,:,a]
                first=y.long().cumsum(-1)==y.long()
                assert t.equal(first&y,(b==v)&first) and ((~first)|y|(b==aux)).all()
                assert (h[:,:,:,0]-h[:,:,:,3+a]).abs()[first].max()<1e-9
        gate(key+' both embargoes hold through 40; late first wins, probabilities and path coupling verified on every row',True)
        if key=='shared':
            assert (x[...,:40]==x[:,:,:1,:,:1,:40]).all()
            free=groups['free']; jj=t.arange(k); pick=jj%4
            same=t.equal(x[:,jj,0,:,pick],free[0][:,jj,0,:,pick])
            eps=(h[:,jj,0,:,pick,40:]-free[1][:,jj,0,:,pick,40:]).abs().max().item()
            gate(f'identical first 40 across cues & pointer settings within arm; ON donor self replay, all {8*k*5} paths exact; max h error {eps:.5g}',same and eps<1e-9)
        groups[key]=(x,h)
    say('Archive axes per paths file: free and (if j<64) shared tuples X,H,W = ids, B-law h, unmasked target would-win flags. Dimensions frame × seed within increment × pointer ON/OFF × arm B F N f n (W: f n) × cue 春夏秋冬 × generated step 1–80 (H: × 花聲). Shared pre-41 h and W placeholders are unused. f and n are auxiliary, not released poems.')
    say('Design: EIM-1 D143 following D93. 8 equal frames',*FRAMES,'; season order',CUES,'; targets',WORDS)
    say('Seeds 143270001 + 1000*f + j, j starting at 0; paired across cues, masks, pointer. Frames and blocks balanced. Temperature 0.85. B=season ban; F=花 delayed, N=聲 delayed. 1–40 / 41–80 including signs, excluding prompt. B, F, N each',n*8*4,'free paths per pointer; shared first',min(64,n),'seeds/frame, ON donor j mod 4.')
    say('No D93 seeds. Prior generated usage match, NOT current sample:')
    old=Path('../20261224-wave3-D19/output.txt')
    # Context only; analysis never depends on the older paths or outputs.
    if old.is_file():
        lines=old.read_text().splitlines()
        for u,rate in zip(WORDS,['59.8','63.8']):
            row=next(s for s in lines if s.lstrip().startswith(u+' ') and 'written' in s and 'per 100 poems' in s)
            assert re.search(r'written\s+'+re.escape(rate),row); say('D19 BASE reference:',row.strip())
    else: say('D19 BASE values from preregistration, not rechecked: 花 59.8, 聲 63.8 per 100.')
    return groups

# Scalar per arm, cue and block. These are what is resampled.
def compute(x,h,key,ptr):
    shared=key=='shared'; data={}; raw=x[:,:,ptr]; prob=h[:,:,ptr]
    for a,w in enumerate(WORDS):
        tok=model.id[w]; aux=prob[:,:,a+3,:,:,a]
        p=prob[:,:,:3,:,: ,a]; actual=raw[:,:,:3]==tok
        early=actual[...,:40].any(-1); late=actual[...,40:]; seen=early.unsqueeze(-1)|(late.long().cumsum(-1)>late.long())
        first=late.any(-1)&~early; pots=p[...,40:]
        d={}
        for u,name in enumerate('BFN'):
            def save(k,v): d[name+'_'+k]=v[:,:,u].double()
            save('early_draw',early); save('first_draw',first); save('late_draw_count',late.sum(-1))
            save('late_first_mass',(pots*~seen).sum(-1)); save('late_repeat_mass',(pots*seen).sum(-1))
            save('late_total_mass',pots.sum(-1)); save('late_pre40_repeat',(pots*early.unsqueeze(-1)).sum(-1))
            save('late_new_repeat',(pots*(seen&~early.unsqueeze(-1))).sum(-1))
            save('h41',pots[...,0]); save('h41_first',pots[...,0]*~early)
        assert ((d['B_late_total_mass']-d['B_late_first_mass']-d['B_late_pre40_repeat']-d['B_late_new_repeat']).abs().max()<1e-10)
        survival=t.cumprod(1-aux[...,40:],-1)
        l=1-survival[...,-1]; h41=aux[...,40]
        d.update(L=l,rel41=h41,firsthalf=1-survival[...,19],secondhalf=survival[...,19]-survival[...,-1],
                 D_draw=d['FN'[a]+'_first_draw'],D_mass=d['FN'[a]+'_late_first_mass'])
        assert t.equal(h41,d['FN'[a]+'_h41']) or (h41-d['FN'[a]+'_h41']).abs().max()<1.e-9
        if not shared:
            s=(1-aux[...,:40]).prod(-1)
            d.update(step1=p[:,:,0,:,0],eligible=s,early=1-s,B_weighted=s*l,B41_weighted=s*h41,
                     restored=(1-s)*l,early_mass=((~(actual[...,:40].long().cumsum(-1)>actual[...,:40].long()))*p[...,:40]).sum(-1)[:,:,0])
            assert (d['restored']-(l-d['B_weighted'])).abs().max()<1.e-10
        else:
            d.update(eligible=1-d['B_early_draw'],early=d['B_early_draw'],B_weighted=d['B_late_first_mass'],B41_weighted=d['B_h41_first'])
        for label,mat in d.items(): data[w+'.'+label]=mat
    assert all(v.shape==(*raw.shape[:2],4) and t.isfinite(v).all() for v in data.values())
    return data

def weights(n,shared):
    g=t.Generator().manual_seed(BS); strata=4 if shared else 1
    assert n%strata==0
    w=t.empty(B,8*n)
    for lo in range(0,B,100):
        idx=t.randint(n//strata,(100,8,n),generator=g)*strata+t.arange(n)%strata+t.arange(8).view(1,8,1)*n
        w[lo:lo+100].zero_().scatter_add_(1,idx.flatten(1),t.ones(100,8*n))
    assert (w.reshape(B,8,n//strata,strata).sum(2)==n//strata).all()
    return w/(8*n)

def estimate(data,wt):
    x=t.stack(list(data.values()),-2).reshape(wt.shape[1],-1)
    y=t.cat([x.mean(0,keepdim=True),wt@x],0).reshape(B+1,len(data),4)
    return dict(zip(data,y.unbind(1)))

def pairs(z): return t.stack([z[:,0],z[:,1:].mean(1)],1)
def gap(z): return z[:,0]-z[:,1]
def ci(y): return y[1:].quantile(t.tensor([.025,.975])).tolist()

def fmtd(y,digits=3,scale=100):
    l,u=ci(y*scale)
    return f'{float(y[0])*scale:+.{digits}f} [{l:+.{digits}f}, {u:+.{digits}f}]'

def delta(label,y,digits=3,scale=100): say(f'  {label}:',fmtd(y,digits,scale))

def report(label,z,digits=3,scale=100,rr=True):
    # expects bootstrap rows of already paired rates, point estimate at row zero
    point=z[0]*scale; dv=gap(z)
    line=f'{label:<37s} {point[0]:.{digits}f} vs {point[1]:.{digits}f}  Δ {fmtd(dv,digits,scale)}'
    if rr and z[:,1].min()>0:
        r=z[:,0]/z[:,1]; lo,hi=ci(r)
        line+=f'  RR {r[0]:.4f} [{lo:.4f}, {hi:.4f}]'
    say(line); return dv

def percue(label,mat,digits=3):
    say(f'  {label} (% by cue):','  '.join(f'{ch} {100*z:.{digits}f}' for ch,z in zip(CUES,mat[0])))

def calibration(mat):
    # Cue relabeling keeps common-random-number correlations inside each block.
    term=mat[:,:,0]-mat[:,:,1:].mean(-1); n=mat.shape[1]
    se=math.sqrt(float(term.var(1).mean())/term.numel()); mde=(1.959964+.841621)*se
    z=mat.reshape(-1,4); g=t.Generator().manual_seed(PS); null=[]
    for i in range(0,NULL,100):
        pick=t.randint(4,(len(z),100),generator=g); selected=z.gather(1,pick)
        null.append(((4*selected-z.sum(1,keepdim=True))/3).mean(0))
    vals=t.cat(null); low,hi=vals.quantile(t.tensor([.025,.975])).tolist(); frac=float((vals+BAR>hi).double().mean())
    say(f'Primary ON Δ estimated SE {se*100:.4f} pp, 80% MDE vs 0 {100*mde:.4f} pp (stratified normal approximation).')
    say(f'{NULL} paired cue shuffles seed {PS}, descriptive null [{100*low:+.4f}, {100*hi:+.4f}] pp; ≥+1.50 pp: {int((vals>=BAR).sum())}/{NULL}; null +1.50 pp above upper: {100*frac:.2f}%','LOW PRECISION' if frac<.8 else 'OK')
    return frac

def summarize(label,est,data,shared):
    say('\n'+label+' | spring vs mean(summer, autumn, winter); rates %, Δ pp, except late counts explicitly per 100 continuations')
    results={}; n=next(iter(data.values())).shape[1]*8
    for k,w in enumerate(WORDS):
        say('\nTarget',w,', own delay','FN'[k],'; other-word delay','NF'[k])
        z={name[2:]:v for name,v in est.items() if name[0]==w}
        p={key:pairs(val) for key,val in z.items()}
        def show(col,label=None,dig=3): return report(label or col,p[col],dig)
        def draws(key):
            mat=data[w+'.'+key].reshape(-1,4); s=mat.sum(0).long()
            say(f'  actual {key}: 春 {s[0]}/{n} other {int(s[1:].sum())}/{3*n}; counts 春夏秋冬',*s.tolist())
        if not shared: show('step1','B exact step 1',5)
        show('early','B first by 40'); show('eligible','B eligible at 41'); show('B_early_draw','B early draws'); draws('B_early_draw')
        show('B_weighted','B first 41–80' if not shared else 'B first 41–80 (step sums)')
        show('B_first_draw','B first 41–80 draws'); draws('B_first_draw')
        cond=p['B_weighted']/p['eligible']; cond41=p['B41_weighted']/p['eligible']
        report('B 41–80 given eligible',cond)
        show('L','DELAY first 41–80'); percue('DELAY first 41–80',z['L'])
        show('firsthalf','  first in 41–60'); show('secondhalf','  first in 61–80')
        show('D_draw','DELAY first 41–80 draws'); draws('D_draw'); show('D_mass','DELAY first via step sums')
        show('B_h41','B any at 41 (can repeat)',5); show('B41_weighted','B first at 41 (unconditional)',5)
        report('B at 41 given eligible',cond41,5)
        show('rel41','DELAY at 41',5); percue('DELAY at 41',z['rel41'],5)
        report('DELAY − B first 41–80',p['L']-p['B_weighted'],rr=False)
        report('DELAY − B given eligible',p['L']-cond,rr=False)
        report('DELAY − B any at 41',p['rel41']-p['B_h41'],5,rr=False)
        report('DELAY − B eligible at 41',p['rel41']-cond41,5,rr=False)
        # All-cue mean uses equal weights, not the spring-vs-average weighting.
        delta('all cues delay − B first 41–80 pp',(z['L']-z['B_weighted']).mean(1))
        delta('all cues delay − B any at 41 pp',(z['rel41']-z['B_h41']).mean(1),5)
        delta('all cues delay − eligible B at 41 pp',z['rel41'].mean(1)-z['B41_weighted'].mean(1)/z['eligible'].mean(1),5)
        delta('all cues delay − eligible B in 41–80 pp',z['L'].mean(1)-z['B_weighted'].mean(1)/z['eligible'].mean(1))
        other='NF'[k]; show(other+'_late_first_mass',other+' other ban: first via step sums'); show(other+'_first_draw',other+' other ban: actual first')
        show(other+'_h41',other+' other ban: any at 41',5)
        delta('other ban − B first Δ via step sums',gap(p[other+'_late_first_mass']-p['B_late_first_mass']))
        say('  B expected counts per 100 continuations (41–80); sums over previous-hit flags on real paths:')
        for col,txt in [('late_total_mass','total'),('late_first_mass','first'),('late_repeat_mass','repeat'),('late_pre40_repeat','  repeat, established by 40'),('late_new_repeat','  repeat, established after 40'),('late_draw_count','actual total')]: show('B_'+col,'  '+txt)
        if not shared:
            delta('B weighted − actual first contrast',gap(p['B_weighted']-p['B_first_draw']))
            delta('B first via sums − weighted contrast',gap(p['B_late_first_mass']-p['B_weighted']))
        delta('DELAY integrated − actual contrast',gap(p['L']-p['D_draw']))
        results[w]={'window':gap(p['L']),'release':gap(p['rel41']),'restore':gap(p['L']-p['B_weighted']),'early':gap(p['early']),'control':gap(p[other+'_late_first_mass']), 'B':gap(p['B_weighted']),'Brep':gap(p['B_late_repeat_mass'])}
    say('Paired specificity: delayed flower spring contrast MINUS delayed sound spring contrast, pp')
    for col in ['window','release','restore']:
        results['specific_'+col]=results['花'][col]-results['聲'][col]
        delta(col,results['specific_'+col],5 if col=='release' else 3)
    return results

def write_blocks(fp,key,ptr,data,header):
    n=next(iter(data.values())).shape[1]
    # Only columns valid for both study designs; B_weighted on shared = step sums.
    cols=t.stack([data[c] for c in header],-1).reshape(-1,len(header))
    for i,row in enumerate(cols.tolist()):
        b,c=divmod(i,4); f,j=divmod(b,n); donor=CUES[j%4] if key=='shared' else '-'
        fp.write('\t'.join([key,str(G.seed(f,j)),str(f),CUES[c],donor,'OFF' if ptr else 'ON']+['%.17g'%v for v in row])+'\n')

def stats(groups):
    say('\nUncertainty: paired 95% percentile intervals, 4000 draws seed 14327091 within each frame; shared also preserves donor strata. Ratios of means. Paired nominal diagnostics, fixed frames only.')
    say('Integrated first: along non-target paths S=product(1−h, steps 1–40), L=1−product(1−h, steps 41–80). Free B first=mean(S L); delayed first=mean(L). Survivor rate=mean(S L)/mean(S). No integration on teacher-forced early text in shared B.')
    data={}; estimates={}; outcomes={}; sub={}
    n=groups['free'][0].shape[1]; ns=groups['shared'][0].shape[1]
    ws=weights(ns,True); wf=weights(n,False)
    for name,(x,h) in groups.items():
        for ptr in (0,1):
            data[name,ptr]=d=compute(x,h,name,ptr)
            estimates[name,ptr]=estimate(d,ws if name=='shared' else wf)
            if name=='free':
                sel={k:v[:,:ns] for k,v in d.items() if k[2:] in ('L','rel41')}
                sub[ptr]=estimate(sel,ws)
    header=list(data['shared',0]);
    with gzip.open('blocks.tsv.gz','wt',encoding='utf8',compresslevel=4) as fp:
        fp.write('design\tseed\tframe\tcue\tdonor\tpointer\t'+'\t'.join(header)+'\n')
        for (name,ptr),d in data.items(): write_blocks(fp,name,ptr,d,header)
    with gzip.open('blocks.tsv.gz','rt') as fp:
        assert next(fp).rstrip().endswith(header[-1]); k=sum(1 for line in fp)
    gate(f'blocks.tsv.gz {k} rows, sha256 '+sha('blocks.tsv.gz'),k==(n+ns)*8*2*4)
    sensitivity=calibration(data['free',0]['花.L'])
    check=gap(pairs(estimates['free',0]['花.step1']))[0]
    say('Positive control B first-step spring advantage (pp)',f'{check*100:+.5f}', 'PASS' if check>0 else 'FAILED, inspect setup')
    for (name,ptr),d in data.items():
        tag=name.upper()+' '+('OFF' if ptr else 'ON')
        outcomes[name,ptr]=summarize(tag,estimates[name,ptr],d,name=='shared')
    say('\nPaired contrasts of contrasts. Units pp (except B repeat per 100). Negative ON−OFF: smaller spring gap with the pointer.')
    for name in groups:
        for w in WORDS:
            for col in ['window','release','restore','B','Brep']:
                delta(f'{name} {w} {col} ON−OFF',outcomes[name,0][w][col]-outcomes[name,1][w][col],5 if col=='release' else 3)
    for ptr in (0,1):
        for w in WORDS:
            for col,label in [('L','window'),('rel41','release')]:
                v=gap(pairs(sub[ptr][w+'.'+col])); ds=outcomes['shared',ptr][w][label]; tag='OFF' if ptr else 'ON'
                delta(f'{tag} {w} {label} free subset',v,5 if col=='rel41' else 3)
                delta(f'{tag} {w} {label} shared−free subset',ds-v,5 if col=='rel41' else 3)
    say('\nFrame-wise free DELAYED flower risks (descriptive %, Δ pp).')
    for f,frame in enumerate(FRAMES):
        line=[frame]
        for ptr in (0,1):
            mat=data['free',ptr]['花.L'][f].mean(0)*100
            line.extend(['OFF' if ptr else 'ON',*[f'{v:.4f}' for v in mat],f'Δ {mat[0]-mat[1:].mean():+.4f}'])
        say(*line)
    say('\nDecision ledger (primary tested once; rest diagnostic)')
    for name in groups:
        for ptr in [0,1]:
            for w in WORDS:
                r=outcomes[name,ptr]; tag='OFF' if ptr else 'ON'
                say(f'{name} {tag} {w}: window {fmtd(r[w]["window"])} pp, step 41 {fmtd(r[w]["release"],5)} pp')
            say(f'{name} {tag} specificity: window {fmtd(r["specific_window"])} pp, step 41 {fmtd(r["specific_release"],5)} pp')
    pr=outcomes['free',0]; d=pr['花']['window']; lo,hi=ci(d); sp=ci(pr['specific_window'])[0]
    verdict='SUPPORTED' if d[0]>=BAR and lo>0 else ('REFUTED' if hi<BAR else 'INCONCLUSIVE')
    flag='smaller positive' if lo>0 and hi<BAR else ('positive' if lo>0 else ('inverse' if hi<0 else 'includes zero'))
    say(f'D143 {verdict} at +1.50 pp; primary Δ {fmtd(d)} pp ({flag}); flower specificity supported={lo>0 and sp>0}.')
    if sensitivity<.8: say('LOW SENSITIVITY: qualify any negative result.')
    return verdict

if __name__=='__main__':
    if not Path('sampling.json').is_file(): G.run()
    with open('output.txt','w',encoding='utf8') as out:
        say('D143 — A delayed first flower. 20261227-burn-D143 | 2026-12-27 | runner-astra')
        model=G.start(); parts=read(model); proof(); verdict=stats(parts)
        gate('unchanged weight sha256 after analysis '+sha(WEIGHT),sha(WEIGHT)==SHA)
        gate('unchanged registered prefix sha256 '+G.prereg(),G.prereg()==REG)
        say('DONE D143',verdict); print('DONE D143',verdict,'output.txt')
