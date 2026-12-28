"""D129. From this run dir: dispatcher/dpy analyze.py
Default: regenerate missing stages, else verify hashes and use saved sufficient statistics.
To regenerate measurements on the same sample use dpy measure.py then dpy analyze.py.
For complete reproduction start an empty sibling run with these scripts and PREREG.md.
Stock generator source: D81 prepare.py; no import-time writes. Uses only Python and torch.
"""
import sys
sys.dont_write_bytecode=True
import json, math, time
from pathlib import Path
from statistics import NormalDist
import measure
import sample as s
from experiment import WAY, ROWS, ARM, SPLIT, TRIO, TYPE, READ
from sample import torch, check, digest

B=3000
R=1.01
Q=torch.tensor([.025,.975,.005,.995],dtype=TYPE)
poem_rng=torch.Generator().manual_seed(12903)
match_rng=torch.Generator().manual_seed(12905)
cal_rng=torch.Generator().manual_seed(12906)
sens_rng=torch.Generator().manual_seed(12907)

def means(x,g):
    """First row = estimate; then bootstrap rows using multinomial frequencies of whole units."""
    n=len(x); z=x.reshape(n,-1).contiguous(); assert n>0 and z.isfinite().all()
    out=[z.mean(0,keepdim=True)]
    for i in range(0,B,100):
        draws=torch.randint(n,(min(100,B-i),n),generator=g)
        cnt=torch.zeros(draws.shape,dtype=TYPE)
        cnt.scatter_add_(1,draws,torch.ones_like(cnt))
        out.append(cnt@z/n)
    return torch.cat(out).view(B+1,*x.shape[1:])

def sig(z):
    assert z.ndim==1 and len(z)==B+1 and z.isfinite().all()
    return torch.cat((z[:1],torch.quantile(z[1:],Q))).exp().tolist()

def fmt(z,wide=False):
    m,lo,hi,L,H=sig(z)
    return f'{m:.7f} [{lo:.7f}, {hi:.7f}]'+(f' 99% [{L:.7f}, {H:.7f}]' if wide else '')

def odds(a):
    assert (a>0).all()
    return a[...,0].log()-a[...,1].log()

def eligible(a): return (a>0).flatten(1).all(-1)

def effects(a):
    # columns 0..2: opposite vs each comparator, then the two comparators vs stock.
    st,cr,sa,un=odds(a).unbind(-1)
    return torch.stack([cr-st,cr-sa,cr-un,sa-st,un-st],-1)

def show_effect(name,z,extra=True):
    print(f'{name} cross/stock={fmt(z[:,0],True)} cross/same={fmt(z[:,1])} cross/unrelated={fmt(z[:,2])}')
    if extra: print(f'{name} same/stock={fmt(z[:,3])} unrelated/stock={fmt(z[:,4])}')

def pass3(z): return all(sig(z[:,k])[1]>1 for k in range(3))

def calibrate(name,x):
    z=[]; step=100
    for _ in range(1000//step):
        mult=(2*torch.randint(2,(step,len(x)),generator=cal_rng)-1).to(TYPE)
        y=x[None,:]*mult
        z.append(y.mean(1)-1.96*y.std(1)/math.sqrt(len(x)))
    null=torch.cat(z)
    noise=float(x.std()); err=noise/math.sqrt(len(x))
    mde=math.exp((NormalDist().inv_cdf(.995)+NormalDist().inv_cdf(.80))*err)
    print(f'CAL {name} n={len(x)} sd_log={noise:.7f} se_log={err:.7f} approx_80pct_99ci={mde:.7f} null_above_1.96SE={int((null>0).sum())}/1000 power_plant_1.01={int((null+math.log(R)>0).sum())}/1000')

def rates(raw,cnt,way):
    # Pooled probability ratios include zero-mass pages. Means use all n; do not weight log effects by these masses.
    print('\nMass check: raw mean probabilities use all pages including one-sided and neither. D=donor, O=original. ratio-of-sums != geometric page gain.')
    for w,title in enumerate(WAY):
        for j,group in enumerate(SPLIT):
            a=raw[way==w,j]; mask=cnt[way==w,j]>0; use=mask.all(-1)
            avail=mask.sum(0).tolist()
            print(f'{title} {group} D_present={avail[0]}/{len(a)} O_present={avail[1]}/{len(a)} both={int(use.sum())} either={int(mask.any(1).sum())}')
            vals=means(a,sens_rng); alt=effects(vals)[:,0]
            print(f'{title} {group} pooled cross/stock={fmt(alt)}')
            for k,arm in enumerate(ARM):
                d,o=vals[0,k]; dd,do=vals[0,k]-vals[0,0]
                print(f'  {arm} D={d:.9f} O={o:.9f} deltaD={dd:+.9f} deltaO={do:+.9f}')
            print('  pooled cross D/stock D='+fmt(vals[:,1,0].log()-vals[:,0,0].log())+' cross O/stock O='+fmt(vals[:,1,1].log()-vals[:,0,1].log()))

def primary(data,cnt,way,tv):
    result={}; flags={}
    print('\nPRIMARY: gains = exp[mean within-page change in log(D/O)]; raw with pointer. Order fixed: donor over original, whichever row is donor. Two-sided 95% unless marked 99%.')
    print('Independent pages; bootstrap 3000, RNG 12903 main, 12905 matched, 12906 calibration, 12907 diagnostics. Pooled log estimates equally weight directions.')
    print('Exclude cue, opposite donor and same-row donor in all arms. Unrelated donors outside both rows. No realized target or suffix is input.')
    for k,arm in enumerate(ARM): print(f'Final TV {arm} vs stock mean={tv[:,k].mean():.8f} nonzero={int((tv[:,k]>0).sum())}/{len(tv)}')
    for j,group in enumerate(SPLIT):
        for w,title in enumerate(WAY):
            a=data[way==w,0,j]; use=eligible(a); a=a[use]
            name=f'END {title} {group} n={len(a)}'
            assert len(a)>1
            y=effects(a); draws=means(y,poem_rng); result[w,j]=draws
            flags[w,j]=pass3(draws)
            show_effect(name,draws)
            absolutes=means((a[:,1].log()-a[:,0].log()),sens_rng)
            print(f'{name} geometric cross/stock D={fmt(absolutes[:,0])} O={fmt(absolutes[:,1])} positive={int((y[:,0]>0).sum())}/{len(a)} median_gain={float(y[:,0].median().exp()):.7f} ALL3={flags[w,j]}')
            if j<2: calibrate(name,y[:,0])
        result[2,j]=(result[0,j]+result[1,j])/2
        show_effect('END balanced '+group,result[2,j])
    intervals=[sig(result[w,j][:,0]) for w in (0,1) for j in (0,1)]
    supported=all(flags[w,j] for w in (0,1) for j in (0,1))
    partial=all(flags[w,0] for w in (0,1)) or any(flags[w,0] and flags[w,1] for w in (0,1))
    refuted=any(x[4]<1 for x in intervals)
    verdict='SUPPORTED' if supported else 'PARTIAL' if partial else 'REFUTED' if refuted else 'UNRESOLVED'
    ceiling=max(x[4] for x in intervals); floor=min(x[3] for x in intervals)
    print('PRIMARY decision (direction,split) passed all three controls:',flags)
    print(f'D129 reciprocal verdict={verdict} max_99_upper={ceiling:.7f} min_99_lower={floor:.7f}; 1.01x excluded on all four={ceiling<R}; all four in [{1/R:.7f}, {R:.2f}]={ceiling<R and floor>1/R}')
    rates(data[:,0],cnt,way)
    return verdict

def sensitivity(data,way,words):
    print('\nDIAGNOSTICS: paired geometric cross vs stock; vocabulary-only = remove final copy scatter, renormalize; sample085 = apply sampler mask + temperature after mixing; dropTwo = exclude only cue and cross donor.')
    for g,name in enumerate(READ[1:],1):
        for j,sub in enumerate(SPLIT):
            for w,title in enumerate(WAY):
                a=data[way==w,g,j]; a=a[eligible(a)]
                z=means(effects(a)[:,0],sens_rng)
                print(f'CHECK {name} {sub} {title} n={len(a)} {fmt(z)}')
    print('Cue detail: raw gains without new hypothesis tests. Small groups particularly noisy.')
    for w,title in enumerate(WAY):
        chars=[words[i] for i in (way==w).nonzero().flatten().tolist()]
        samples=data[way==w,0]
        masks=[(c,torch.tensor([k==c for k in chars])) for c in sorted(set(chars),key=lambda c:(-chars.count(c),c))]
        if w==0:
            tri=torch.tensor([x in TRIO for x in chars]); masks+=[('音君心',tri),('other108',~tri)]
        for c,mask in masks:
            print(f'CUE {title} {c} n={int(mask.sum())}',end=' ')
            for j in (0,1):
                a=samples[mask,j]; a=a[eligible(a)]
                z=effects(a)[:,0]
                est=fmt(means(z,sens_rng)) if len(c)>1 else f'{z.mean().exp():.7f}'
                print(f'{SPLIT[j]}={est}',end=' ')
            print()

def matched(raw,way,pairs,primary_label):
    print('\nMATCHED: exp(mean[log gain at end minus log gain inside]); resample disjoint two-poem matches together. Strict subset also matches previous token.')
    end,inside,strict=torch.tensor(pairs).T; strict=strict.bool(); assert torch.equal(way[end],way[inside])
    print(f'pairs={len(pairs)} distinct_poems={len(pairs)*2} previous_exact={int(strict.sum())}/{len(strict)}')
    rec={}; sizes={}
    for z,tag in enumerate(('matched','prevExact')):
        for j,name in enumerate(SPLIT):
            by=[]
            for w,title in enumerate(WAY):
                ok=(way[end]==w)&eligible(raw[end,j])&eligible(raw[inside,j]); ok&=strict if z else True
                e=raw[end[ok],j]; i=raw[inside[ok],j]
                if z==0: sizes[w,j]=len(e)
                if not len(e): print(f'{tag} {title} {name} no support'); continue
                dy=means(torch.stack([effects(e),effects(i)],1),match_rng); by.append(dy)
                c=dy[:,0]-dy[:,1]; rec[z,w,j]=c
                prefix=f'{tag} {title} {name} n={len(e)}'
                print(f'{prefix} end={fmt(dy[:,0,0])} inside={fmt(dy[:,1,0])}')
                show_effect(prefix+' premium',c,False)
            if len(by)==2:
                both=sum(by)/2; c=both[:,0]-both[:,1]; rec[z,2,j]=c
                print(f'{tag} balanced {name} end={fmt(both[:,0,0])} inside={fmt(both[:,1,0])}')
                show_effect(f'{tag} balanced {name} premium',c,False)
    for j,name in enumerate(SPLIT[:2]):
        x=sig(rec[0,2,j][:,0]); print(f'matched {name} pooled raw upper95={x[2]:.7f} excludes 1.01={x[2]<R} negative95={x[2]<1} negative99={x[4]<1}')
    ample=min(sizes[w,j] for w in (0,1) for j in (0,1))>=300
    goodsign=all(float(rec[0,w,j][0,0])>0 for w in (0,1) for j in (0,1))
    controls=all(pass3(rec[0,2,j]) for j in (0,1))
    passed=primary_label=='SUPPORTED' and ample and goodsign and controls
    label='SUPPORTED' if passed else 'NOT ESTABLISHED'
    print(f'D129 ending enhancement={label} primary={primary_label} matched_n>=300={ample} positive_signs={goodsign} both_pooled_vs_all_controls={controls}')
    return label

def axes(raw,way):
    print('\nCOHERENT PLACEBOS. Absolute log gain rank against 39 fixed unrelated projected shifts, reversed with direction. Not a randomization p-value.')
    panel=raw['panel']; order=raw['picks']; axes=raw['axis_chars']
    for j in (0,1):
        x=panel[:,j]; ok=eligible(x); vals=[]; ns=[]
        for w in (0,1):
            z=odds(x[(way[order]==w)&ok]); ns.append(len(z)); vals.append((z[:,1:]-z[:,0:1]).mean(0))
        score=sum(vals)/2; tie=int((score[1:].abs()>=score[0].abs()).sum())
        print(f'{SPLIT[j]} n={ns} actual={score[0].exp():.7f} actual_log={score[0]:+.7f} absolute_rank={tie+1}/40 matched_or_beaten={tie}/39 max_abs_unrelated_log={score[1:].abs().max():.7f}')
        print(SPLIT[j], 'pooled unrelated gains (base->tip for 108->110)', ' '.join(f'{key}:{v.exp():.7f}' for key,v in zip(axes,score[1:])))

def run():
    if not Path('measure.lock').exists(): measure.collect()
    sys.stdout=tee=s.Tee('output.txt')
    try:
        print('D129 | EIM-1, can one ending hand down a different final?')
        print(Path('sample.log').read_text(),end=''); print(Path('measure.log').read_text(),end='')
        print(Path('DEVIATIONS.md').read_text())
        s.gate('before statistics'); raw=measure.reload()
        print('Statistics SHA256 analyze.py',digest('analyze.py'))
        n=raw['n']; slots=raw['slots']; way=torch.tensor([x.way for x in slots]); data=raw['data']; cnt=raw['counts']; tv=raw['tv']
        assert n+len(raw['matches'])==len(slots)==len(data)==len(cnt)==len(tv)
        ts=measure.ex.corpus(); words=[ts[x.poem][x.cue] for x in slots[:n]]
        result=primary(data[:n],cnt[:n],way[:n],tv[:n]); sensitivity(data[:n],way[:n],words)
        mod=matched(data[:,0],way,raw['matches'],result); axes(raw,way)
        print('DECISIONS reciprocal gain:',result,'| line-end enhancement:',mod)
        print('Design deviations: none. Execution note: D81 class-only import after initial guard assertion. No missing panels. Raw slots and group probabilities in measures.json.gz; no saved model edits.')
        from display import supplement
        supplement(raw,ts)
        print('Display and post hoc checks SHA256 display.py',digest('display.py'))
        s.gate('final'); print('D129 COMPLETE',time.strftime('%F %T %Z'))
    finally:
        sys.stdout=tee.out; tee.file.close()

if __name__=='__main__': run()
