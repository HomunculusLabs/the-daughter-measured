"""D74 stage 1; analyze.py runs this automatically if a receipt is absent."""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from core import *

def preflight():
    print('D74 | 20261225-burn-D74 | 2026-12-25 | L1H0 | D06 D34 D44 | EIM-1')
    print('start sha256',sha(WEIGHT),'PREREG.md',sha('PREREG.md'))
    print('CPU threads',th.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype,'width',D,'vocab',V,'temperature',TEMP,'steps',T)
    assert th.get_num_threads()==1 and os.nice(0)>=15
    baseline=sample(1,20); page=Page(baseline[:,:T]); p,copy,_,_=page.read(); cut=page.read(page.end(0))[0]
    for off,pr in enumerate((p,cut)):
        ref=load(threads=1)
        if off: ref.W[A+'.o']=th.zeros_like(ref.W[A+'.o'])
        cache={}; ref_lp=ref.forward(page.ids,cache)
        gate('stock.forward '+('zero' if off else 'intact'),float((ref_lp-pr.log()).abs().max()))
        if not off:
            gate('attention cache',float((cache[A]-page.a).abs().max()))
            gate('copy cache',float((cache['copy']-copy).abs().max()))
        fp,fv=forced(page,off); worst=0.
        for j in (0,1,16,38,78):
            ids=F.pad(page.ids[:4,:j+1],(0,1),value=AI)
            worst=max(worst,float((ref.forward(ids)[:,-1]-fp[:4,j].log()).abs().max()))
        gate('forced 愛 branch vs independent prefix forward cut='+str(off),worst)
        seeds=[FIRST,FIRST+N//2,FIRST+N-1,1]; z=write(seeds,off)
        assert all(m.decode(row)==ref.generate('~',T,TEMP,k) for row,k in zip(z.tolist(),seeds))
        print('GATE stock.generate matches exact at cut',off,'4/4 seeds',seeds)
    uniq=th.tensor([len(set(zip(row,row[1:])))/T for row in baseline.tolist()]).mean()
    anchor=f'{uniq:.3f} {entropy(p).mean():.3f} {kl(p,cut).mean():.3f} {100*page.a[:,20:,:].diagonal(offset=19,dim1=1,dim2=2).mean():.1f}%'
    print('D06 seeds 1..20 distinct, raw bits, KL bits, t>=20 lag1',anchor)
    assert anchor=='0.693 4.295 0.081 40.8%'
    print('GATE anchors PASS')
    for tag,start,n,off in [('calibration',PILOT,N0,False),('stock',FIRST,N,False),('cut',FIRST,N,True)]:
        z=sample(start,n,off)
        path=Path(tag+'.txt'); path.write_text(''.join(show(m.decode(row))+'\n' for row in z.tolist()))
        assert th.equal(get(tag),z)
        assert th.equal(z[[0,n//2,-1]],write([start,start+n//2,start+n-1],off))
        print('corpus',tag,n,f'{start}..{start+n-1}',sha(path),flush=True)
    poem=m.generate('~',T,TEMP,20261225); Path('poem.txt').write_text(poem+'\n')
    print('ritual stock seed 20261225 (⏎ is line break)',show(poem))
    print('preflight sha256 end',sha(WEIGHT),'core.py',sha('core.py'),'prepare.py',sha('prepare.py'))
    assert sha(WEIGHT)==SHA
    print('PREPARED')

def prepare():
    with open('preflight.txt','w',buffering=1) as f,redirect_stdout(f): preflight()

if __name__=='__main__': prepare()
