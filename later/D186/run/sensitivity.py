"""Exploratory checks only. Run after analyze.py via the same dpy. See POSTHOC.md."""
import sys
sys.dont_write_bytecode=True
import io, contextlib, json, random
from collections import Counter, defaultdict
from pathlib import Path
import analyze as a
from analyze import t, sha, fmt, row, mc, masks, names, ANCH, L, F, T

NREP=2000
TARGET=41

def ranks(discovery,held,lists):
    rng=t.Generator().manual_seed(18628)
    print('Discovery-only resampling: 2000 draws, test pages not resampled. L0n41 inclusion; live/fixed cross distributions. Size check >=0.10 nat only, NOT a new test.')
    for j,b in enumerate(discovery):
        v=b.evaluate([[i] for i in a.ALL])[:,:,j,L]
        original=lists['AB'[j]]
        assert a.order(v.mean(0))[:8]==original
        ix=t.randint(a.D,(NREP,a.D),generator=rng)
        w=t.zeros(NREP,a.D).scatter_add_(1,ix,t.ones(NREP,a.D))/a.D
        picks=(w@v).argsort(dim=1,descending=True,stable=True)[:,:8].sort(dim=1).values
        uniq,index,counts=t.unique(picks,dim=0,return_inverse=True,return_counts=True)
        src=ANCH[j]; dest=ANCH[1-j]; recipient=held[1-j]
        byset=recipient.evaluate(uniq.tolist())[:,:,1-j,:2].mean(0)
        rescues=byset[index]; includes=(picks==TARGET).any(-1)
        exact=(picks==t.tensor(sorted(original))).all(-1)
        print(src,'to',dest,'distinct lists',len(uniq),'exact membership',f'{int(exact.sum())}/{NREP}','includes L0n41',f'{int(includes.sum())}/{NREP}')
        print('inclusions of originals',*[f'{a.unit(i)}:{int((picks==i).sum())}' for i in original])
        for key,select in [('all',t.ones_like(includes)),('with41',includes),('without41',~includes)]:
            if not select.any():continue
            for h,k in [(L,'live'),(F,'fixed')]:
                x=rescues[select,h]
                print(src,'to',dest,key,k,'mean',fmt(x.mean()),'p2.5 median p97.5',row(x.quantile(t.tensor([.025,.5,.975]))),'clear size',f'{int((x>=.10).sum())}/{len(x)}')
        for n in counts.argsort(descending=True)[:8].tolist():
            print('resampled',src,'x',int(counts[n]),'cross live fixed',row(byset[n]),names(uniq[n].tolist()))

def control(discovery,held,lists):
    rng=random.Random(18629)
    print('Additional cross controls: layer x movement bin plus total discovery write within 5%, or layer x bin plus forced L0n41. q95 of signed means.')
    for j,b in enumerate(held):
        ids=lists['BA'[j]]; size=discovery[j].size.tolist(); group=a.strata(discovery[j].size)
        def total(ids): return sum(size[i] for i in ids)
        goal=total(ids); labs=Counter(group[i] for i in ids)
        pool=defaultdict(list)
        for i,g in enumerate(group): pool[g].append(i)
        actual=b.evaluate([ids])[:,0,j].mean(0)
        assert fmt(actual[L])==['+0.1712','+0.1947'][j]
        for kind in ['size','force41']:
            draws=[]; tries=0
            while len(draws)<a.Q and tries<200000:
                tries+=1
                g=sorted(i for h,n in sorted(labs.items()) for i in rng.sample(pool[h],n))
                if kind=='size' and abs(total(g)/goal-1)>.05:continue
                if kind=='force41' and TARGET not in g:continue
                assert len(set(g))==8 and Counter(group[i] for i in g)==labs
                draws.append(g)
            print(ANCH[1-j],'to',ANCH[j],kind,'accepted',len(draws),'of',tries,'unique',len(set(map(tuple,draws))),'includes L0n41',f'{sum(TARGET in g for g in draws)}/{len(draws)}')
            if not draws:continue
            zv=b.evaluate(draws)[:,:,j].mean(0); totals=t.tensor([total(g) for g in draws])
            print('sizes original and random min mean max',row([goal,totals.min(),totals.mean(),totals.max()]))
            for h,k in [(L,'live'),(F,'fixed')]:
                z=zv[:,h]; count=int((z<actual[h]).sum())
                print(ANCH[1-j],'to',ANCH[j],kind,k,'actual',fmt(actual[h]),'random mean q95',row([z.mean(),z.quantile(.95)]),'beaten',f'{count}/{len(z)}')

def trace(held):
    print('L0n41 only: lower activation = clean below CUT; Tfixed immediate write + self value + MLP1. Last two: counterfactual odds rescue if later modules held at CUT.')
    for j,b in enumerate(held):
        patch=b.replay(masks([[TARGET]])); diff=patch.m-b.cut.m
        assert t.equal(patch.m[:,0,TARGET],b.m[0][:,0,TARGET])
        error=diff[:,0,TARGET]-b.delta[:,TARGET]
        print(ANCH[j],'exact donor cache equality PASS, max difference from local replay',f'{float(error.abs().max()):.3e}')
        a.check('donor_replay',error)
        base=b.cut.f; first=a.write(diff[...,:128],0); later=patch.v-b.cut.v; m1=a.write(diff[...,128:],1)
        full=(b.read(patch.f)-b.origin)[:,0,j]; direct=(b.read(base+first)-b.origin)[:,0,j]
        terms=[((v@a.DU[j])/b.s.squeeze(-1))[:,0] for v in (first,later,m1)]
        a.check('trace',sum(terms)-full[:,T]); a.check('direct',terms[0]-direct[:,T])
        assert fmt(full[:,L].mean())==['+0.0477','+0.1815'][j]
        print(ANCH[j],'L0n41 lower',f'{int((b.delta[:,TARGET]<0).sum())}/{a.N}','mean change',fmt(b.delta[:,TARGET].mean()),'full live',mc(full[:,L]),'fixed',mc(full[:,F]))
        print(ANCH[j],'L0n41 centered target',mc(full[:,T]),'write',mc(terms[0]),'self',mc(terms[1]),'MLP1',mc(terms[2]))
        print(ANCH[j],'L0n41 odds direct live fixed',mc(direct[:,L]),mc(direct[:,F]))
    print('trace identity error',f"{a.MAXERR['trace']:.3e}",'isolated write error',f"{a.MAXERR['direct']:.3e}")

def main(primary):
    print('\n=== D186 exploratory sensitivity 2026-12-27; primary and gates unchanged ===')
    print('primary sha256',sha(primary),'POSTHOC.md',sha('POSTHOC.md'),'sensitivity.py',sha('sensitivity.py'))
    print('stock sha256 pre',sha(a.WFILE))
    with contextlib.redirect_stdout(io.StringIO()): a.setup()
    rows=list(map(json.loads,Path('pages.jsonl').read_text(encoding='utf8').splitlines()))
    lists=json.loads(Path('sets.json').read_text())
    def stems(key): return a.text([r['prefix'] for r in rows if r['split']==key])
    d=[a.Tape(stems(name),j) for j,name in enumerate(ANCH)]
    h=[a.Tape(stems('test'),j) for j in range(2)]
    ranks(d,h,lists); control(d,h,lists); trace(h)
    assert sha(a.WFILE)==a.SHA
    print('stock sha256 post',sha(a.WFILE))
    print('D186 sensitivity complete; no re-vote')

if __name__=='__main__':
    primary=Path('output.txt'); before=sha(primary); log=primary.read_text()
    assert 'D186 DONE' in log and 'D186 exploratory sensitivity' not in log
    assert all(sha(k) in log for k in ('analyze.py','PREREG.md','sets.json','pages.jsonl'))
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): main(primary)
    assert before==sha(primary)
    with primary.open('a',encoding='utf8') as f: f.write(buf.getvalue())
    print(buf.getvalue())
