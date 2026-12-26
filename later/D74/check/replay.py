import sys
sys.dont_write_bytecode=True
from basis import *
import re
from contextlib import redirect_stdout

def digest_check():
    out=(orig/'output.txt').read_text()
    print('source sha256',sha(orig/'output.txt'),sha(orig/'brief.md'),sha(orig/'index_line.txt'))
    for src in 'PREREG.md EXPLORATION.md analyze.py core.py est.py prepare.py behavior.py atlas.py explore.py paths.py stock.txt cut.txt calibration.txt poem.txt preflight.txt atlas.tsv contexts.tsv endings.tsv writes.tsv'.split():
        h=sha(orig/src); assert h in out
        print('matches output',src,h)
    assert (orig/'preflight.txt').read_text() in out and (orig/'stage.txt').read_text() in out
    assert out.count(whash)>=4
    assert (orig/'PREREG.md').stat().st_mtime_ns<min((orig/f).stat().st_mtime_ns for f in ('preflight.txt','analyze.py','stock.txt','stage.txt','paths.py','output.txt','prepare.py','core.py'))
    print('local mtime ordering plausible; not an external timestamp. Staged receipts present byte-for-byte.')
    for f in ['brief.md','index_line.txt']:
        print('Literal map: D74',f,'line -> tokens @ original output lines (exclude alphanumeric tags in decimal parsing)')
        data=(orig/f).read_text(); outrows=out.splitlines(); total=0
        for i,line in enumerate(data.splitlines(),1):
            tok=re.findall(r'L\dH\d|[HD]\d+|[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',line)
            if not tok: continue
            refs=[]
            for z in tok:
                assert z in out,(f,i,z)
                pat=re.compile(r'(?<![\d.\-+])'+re.escape(z)+r'(?![\d.])')
                ix=[str(j) for j,l in enumerate(outrows,1) if pat.search(l)]
                if not ix: ix=[str(j) for j,l in enumerate(outrows,1) if z in l]
                refs.append(z+'@'+','.join(ix[:3]))
            print(i,' '.join(refs)); total+=len(tok)
        print(f,'tokens incl labels',total,'missing 0')
    print('Static audit passed',clock())

def distinct(s): return len(set(zip(s,s[1:])))/T

def raw(seq,net,seed):
    data=ids(seq); allmetrics=[]
    for i,b in enumerate(data.split(32)):
        cache={}; lp=net.forward(b[:,:-1],cache); p=lp.exp()
        allmetrics.append(t.stack((-(p*lp).sum((1,2))/T/math.log(2),cache['copy'].sum((1,2))/T),dim=1))
        # A causal full-page forward supplies precisely each prefix's next law.
        # Replay each RNG stream using one multinomial call per conditional.
        dist=draw(lp)
        for j,row in enumerate(dist):
            g=t.Generator().manual_seed(seed+i*32+j)
            replay=t.cat([t.multinomial(law,1,generator=g) for law in row])
            assert t.equal(replay,b[j,1:]),(seed,i,j)
    return t.cat(allmetrics)

def h5():
    zero=load(threads=1); zero.W[H10+'.o']=t.zeros_like(W[H10+'.o'])
    for model,name in ((m,'stock'),(zero,'cut')):
        ref=texts(name)
        chk=[0,317,1024,N-1]
        assert all(model.generate('~',T,temperature=.85,seed=7400001+i)==ref[i] for i in chk)
        print('D74-v stock generate',name,'4/4 indices',chk)
    assert m.generate('~',T,temperature=.85,seed=20261225)+'\n'==(orig/'poem.txt').read_text()
    ref=[m.generate('~',T,temperature=.85,seed=seed) for seed in range(1,21)]
    ic=ids(ref)[:,:T]; cache={}; lp=m.forward(ic,cache); lp0=zero.forward(ic)
    d=t.tensor([distinct(s) for s in ref]).mean(); ent=-(lp.exp()*lp).sum(-1).mean()/math.log(2); kl=(lp.exp()*(lp-lp0)).sum(-1).mean()/math.log(2)
    lag=cache[H10][:,t.arange(20,T),t.arange(19,T-1)].mean()
    anchor=f'{d:.3f} {ent:.3f} {kl:.3f} {100*lag:.1f}%'
    print('D06 seed 1..20 distinct raw entropy KL lag one at t>=20',anchor,'ritual poem verified',clock())
    assert anchor=='0.693 4.295 0.081 40.8%'
    arms=[]; per=[]
    for model,name,seed in ((m,'calibration',7403001),(m,'stock',7400001),(zero,'cut',7400001)):
        poems=texts(name); stats=raw(poems,model,seed)
        print('Full teacher-forced RNG replay PASS',name,len(poems),'pages',T,'draws',len(poems)*T,'tokens',clock())
        if name=='calibration': continue
        obs=t.tensor([[distinct(s),s.count('愛你'),s.count('愛你。~'),s[:-1].count('愛你。'),s.count('。~')-s.count('愛你。~'),s[:-1].count('。')-s[:-1].count('愛你。')] for s in poems])
        per.append(obs); a=avg(t.cat((obs,stats),dim=1))
        arms.append(t.stack((a[:,0],a[:,1],a[:,2]/a[:,3],a[:,4]/a[:,5],a[:,6],a[:,7])))
    on,off=arms; diff=off-on
    for label,a,b,z in zip(['distinct','愛你','~|愛你。','~|other。','raw bits','raw copy budget'],on,off,diff):
        print(label,f'{a[0]:.5f}',f'{b[0]:.5f}',ci(z))
    passed=inter(diff[0])[0]>-.030 and inter(diff[0])[1]<.030 and diff[1,0]>=.15 and inter(diff[1])[0]>0
    print('H5 distinct within ±0.030 AND rise >=0.15, lower bound positive:',bool(passed))
    # Is the borderline call sensitive to finite bootstrap noise? Does not change the rule.
    g=t.Generator().manual_seed(747495); ds=(per[1]-per[0])[:,0]; batches=[]
    for _ in range(20):
        idx=t.randint(N,(2000,N),generator=g)
        batches.append(ds[idx].mean(1))
    lows=t.tensor([t.quantile(a,.005) for a in batches]); longer=t.quantile(t.cat(batches),t.tensor([.005,.995]))
    print('Verifier diagnostic only seed 747495, extended bootstrap',sum(len(x) for x in batches),'distinct interval',*[f'{v:.6f}' for v in longer], 'replicate lower bounds above -0.030',int((lows>-.03).sum()),'of',len(batches),'range',float(lows.min()),float(lows.max()))
    print('observed SD paired distinct/phrase and standard error',ds.std().item(),(per[1]-per[0])[:,1].std().item(),ds.std().item()/math.sqrt(N),(per[1]-per[0])[:,1].std().item()/math.sqrt(N))

with open('replay.log','w',buffering=1) as f,redirect_stdout(f):
    report_start(); digest_check(); h5(); report_end(); print('REPLAY COMPLETE')
print('REPLAY COMPLETE',clock())
