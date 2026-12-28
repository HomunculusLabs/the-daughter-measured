"""Paired whole-recipient inference for D173. All rates are equal per eligible query."""
import gzip,csv,math
import torch
from sample import N,say

def bootstrap():
    g=torch.Generator().manual_seed(17303)
    w=torch.empty((4096,N),dtype=torch.float64)
    for r in range(len(w)): w[r]=torch.bincount(torch.randint(N,(N,),generator=g),minlength=N)
    say('Paired 99% percentile intervals, 4096 resamples of whole recipient poems, torch 17303. Conditional on each donor bank, B reused recipients. Approximate 80% detectable marginal effect = 3.418 bootstrap SE.')
    return w

def summaries(name,m,d,w):
    a=name=='A'; n=len(d['r']); r=d['r']; h=d['han']; H=d['H']; S=d['S']; R=d['R']
    pair=d['covered']>0; allq=torch.ones_like(pair); many=d['followers']>=2
    assert torch.equal(H|S,pair) and not (R&~H).any() and not (R&~many).any()
    assert ((d['hist']+d['self'].long())==d['match']).all()
    masks={'all':allq,'H':H,'S':S,'R':R,'Han':h,'sign':~h,'uncovered':~pair,
           'H-one':H&~many,'H-multi':H&many,'H-noSigns':H&~d['anySign'],'H-withSigns':H&d['anySign'],
           'H-multi-noSigns':H&many&~d['anySign'],'S-one':S&~many,'S-multi':S&many,
           'S-noSigns':S&~d['anySign'],'S-withSigns':S&d['anySign']}
    def avg(x,q): return float(x[q].double().mean())
    def sz(q): return int(q.sum())
    def pages(q): return int(torch.bincount(r[q],minlength=N).gt(0).sum())
    def ratio(x,y): return x/y if y else float('nan')
    say('---',name,'coverage. all=all repeated queries, H/S=Han/sign cue with >=1 paired historical match; R=H with >=2 distinct paired Han followers.')
    say('one/multi counts distinct historical follower ids. withSigns = any historical sign follower. Every query includes all visible slots. full=all historical matches paired, excludes empty.')
    say('Every coverage row: queries, pages, no historical, no paired, partial, full, any paired and fraction, historical match exposures, any_same, any_diff, both and fraction, stock hit (separately on uncovered and covered).')
    def coverage(label,q):
        if not q.any(): return
        anyp=pair&q; tot=sz(q); nh=int(d['hist'][q].sum()); nb=int(d['covered'][q].sum())
        full=(d['hist']==d['covered'])&anyp
        say('COV',name,label,tot,pages(q),sz(q&(d['hist']==0)),sz(q&~pair),sz(anyp&~full),sz(full),sz(anyp),'%.6f'%(sz(anyp)/tot),nh,
            int(d['anySame'][q].sum()),int(d['anyDiff'][q].sum()),nb,'%.6f'%ratio(nb,nh),
            '%.6f %.6f %.6f'%(avg(d['on.base.hit'],q),avg(d['on.base.hit'],q&~pair),avg(d['on.base.hit'],anyp)))
    for lab,q in list(masks.items())[:7]+[('Han-multi',h&many),('sign-multi',~h&many),('Han-signedFollower',h&d['anySign']),('sign-signedFollower',~h&d['anySign'])]: coverage(lab,q)
    for c in sorted(d['cue'][~h].unique().tolist()):
        lab='cue='+{'\n':'⏎',' ':'␠'}.get(m.vocab[c],m.vocab[c]); q=d['cue']==c; coverage(lab,q)
        if (q&pair).any(): masks[lab]=q&pair
    res={'n':n,'Hpages':pages(H),'Rpages':pages(R),'stock':avg(d['on.base.hit'],allq),'off':avg(d['off.base.hit'],allq),'uniform':avg(d['uniform'],allq)}
    say(name,'repeat',n,'of',N*60,'fraction %.6f'%(n/(N*60)),'uniform %.7f on %.7f off %.7f'%(res['uniform'],res['stock'],res['off']),
        'stock-minus-uniform %.7f stock-minus-off %.7f'%(res['stock']-res['uniform'],res['stock']-res['off']),
        'immediate repetitions',sz(d['self']))
    say('Rates as fractions; losses nats. Units mass=copy conditioned on copying to any historical follower id; jmass=joint. next/jnext analogous for observed next id. KL=stock sampler to edited. winHit=pooled winner is historical follower. slotVsPool=best slot id != pooled winner.')
    say('LEVEL',name,'stratum n arm patch donor hit winHit gate mass jmass next jnext raw loss KL winSign slotVsPool')
    def level(label,q,arm,path,cond):
        pre=arm+'.'+('base.' if path=='base' else path+'.'+cond+'.')
        fields='hit winHit gate mass jmass next jnext raw loss kl winSign slotVsPool'.split()
        say('LEV',name,label,sz(q),arm,path,cond,*['%.7f'%avg(d[pre+k],q) for k in fields])
    for label in ['all','H','S','R']+(['H-one','H-multi','H-noSigns','H-withSigns','H-multi-noSigns','S-one','S-multi'] if a else []):
        q=masks[label]
        if not q.any(): continue
        for arm in ['on','off']:
            level(label,q,arm,'base','-')
            for path in (['joint','all','L0','L1'] if a and label=='H' else ['joint']):
                for kind in ['same','diff']: level(label,q,arm,path,kind)
    say('FLIP',name,'stratum queries pages arm patch | same,diff and same-vs-diff pooled flips (counts then fractions); same,diff top slot flips; same,diff slot-id flips; same,diff,same-vs-diff full winner flips; mean same,diff,same-vs-diff conditional copy TV; pooled switches within paired Han followers (same,diff,same-vs-diff; base=same witness count).')
    for label,q in masks.items():
        if not q.any() or (not a and label not in ['all','H','S','R']): continue
        for arm in ['on','off']:
            for path in (['joint','all','L0','L1'] if a and label in ('H','S','R') else ['joint']):
                p=arm+'.'+path+'.'
                def both(f): return ['same.'+f,'diff.'+f]
                keys=both('flip')+['sdFlip']; frac=keys+both('slotFlip')+both('idFlip')+both('finalFlip')+['sdFinal']+both('tv')+['sdTV']
                say('FLIP',name,label,sz(q),pages(q),arm,path,*[sz(d[p+k]&q) for k in keys],
                    *['%.7f'%avg(d[p+k],q) for k in frac],*[sz(d[p+k]&q) for k in both('raceFlip')+['sdRace','witness']])
    # Oriented differences. No comparisons of unpaired condition means across samples.
    say('Contrasts on same queries: hit,winHit,mass,jmass,gate,next,jnext SAME minus DIFF. flip,raceFlip,finalFlip,tv,loss,raw,kl DIFF minus SAME. Interaction OFF minus ON. Positive interaction for hit/loss = compensation on that scale.')
    say('CI',name,'stratum path measure: ON [99%], OFF [99%], OFF-ON [99%], approximate MDE ON/OFF/interaction.')
    def fmt(tr): return '%.7f [%.7f, %.7f]'%tuple(tr[:3])
    with gzip.open(name+'-clusters.tsv.gz','wt',compresslevel=2) as f:
        cw=csv.writer(f,delimiter='\t',lineterminator='\n')
        cw.writerow(['group','path','measure','arm']+['recipient_'+str(i) for i in range(N)])
        for label,q in masks.items():
            if not q.any() or (not a and label not in ('H','S','R','all')): continue
            for path in (['joint','all','L0','L1'] if a and label in ('H','R','S') else ['joint']):
                dense=label in ('H','S','R','all') and path=='joint'
                withci=dense or (a and label in ('H','R') and path!='joint')
                fields='flip hit mass loss raw jmass kl finalFlip'.split()
                if dense: fields+=' gate winHit next jnext tv'.split()
                if label in ['H','R']: fields.append('raceFlip')
                mat=[]
                for k in fields:
                    effects=[]
                    for arm in ['on','off']:
                        p=arm+'.'+path+'.'; diff=d[p+'diff.'+k].double()-d[p+'same.'+k].double()
                        effects.append(-diff if k in ('hit','winHit','mass','jmass','gate','next','jnext') else diff)
                    mat.extend([*effects,effects[1]-effects[0]])
                means=torch.stack(mat,1)[q].mean(0).reshape(-1,3)
                if withci:
                    block=torch.stack([q.double()]+mat,1)[q]
                    sums=torch.zeros(N,block.shape[1],dtype=torch.float64).index_add_(0,r[q],block)
                    bt=w@sums; assert bt[:,0].min()>0
                    draws=bt[:,1:]/bt[:,:1]
                    pct=torch.quantile(draws,torch.tensor([.005,.995],dtype=torch.float64),dim=0)
                    stats=torch.stack([means.flatten(),*pct,draws.std(0)*3.418],1).reshape(-1,3,4)
                    cw.writerow([label,path,'count','all']+sums[:,0].long().tolist())
                    for i,k in enumerate(fields):
                        iv=stats[i].tolist(); res[label,path,k]=iv
                        for j,arm in enumerate(['on','off','interaction']):
                            cw.writerow([label,path,k,arm]+sums[:,1+3*i+j].tolist())
                        say('CI',name,label,path,k,*(fmt(x) for x in iv),'MDE',*['%.7f'%x[3] for x in iv])
                else:
                    say('POINT',name,label,path,'n',sz(q),*(k+':'+','.join('%.7f'%x for x in v) for k,v in zip(fields,means.tolist())))
    return res

def verdict(results):
    a,b=results['A'],results['B']
    def read(label,key): return a[label,'joint',key],b[label,'joint',key]
    stock=a['stock']>.70 and a['stock']-a['uniform']>.40 and a['stock']-a['off']>.25
    enough=all(x['Hpages']>=1000 and x['Rpages']>=400 for x in (a,b))
    f,bf=read('H','flip'); r,br=read('R','flip'); h,bh=read('H','hit'); l,bl=read('H','loss')
    P1=f[0][1]>.005 and r[0][1]>0 and bf[0][0]>0 and br[0][0]>0
    P2=all(x[1]>0 and y[0]>0 for x,y in zip(h,bh))
    P3=l[0][1]>0 and bl[0][0]>0
    if not stock: verdict='BLOCKED'
    elif not enough: verdict='UNDERPOWERED'
    elif P1: verdict='SUPPORTED' if P2 and P3 else 'PARTIALLY SUPPORTED'
    else: verdict='REFUTED at size bar' if f[0][2]<.005 else 'INCONCLUSIVE'
    say('Positive control (stock >0.70, over uniform by >0.40, off by >0.25)',stock,'H>=1000 and R>=400 poems',enough)
    say('P1 excess pooled flips ON lower H >0.005 R >0 and direction B:',P1)
    say('P2 hit compensation ON and OFF advantages positive, OFF-ON positive H with B direction:',P2)
    say('P3 loss cost ON positive in H with B direction:',P3)
    say('D173 registered verdict:',verdict,'passed',sum((P1,P2,P3)),'of 3')
