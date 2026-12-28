"""Phase 1 driver plus the common reporting function used on new seeds."""
import sys
sys.dont_write_bytecode=True
import time,json
from pathlib import Path
import torch
import replay as rp
import registers as reg
from signs import contrast

# Transcribed from D47 output.txt (lines 21-59, 102-109). Whole-poem totals,
# order counts, bar point estimates, L1, plus the published 95% endpoints.
TARGET={
 'D47':dict(on=[46061,172049,164945,15927],off=[50307,166176,158882,16621],
            pairs=[8145,4229,1493,4235],offpairs=[10365,4785,1480,5835],
            headline='20.3 9.5 2.15 1.12 1.92 1.56 65.8 26.1 1.22 1.01 1.16 0.98',
            ci='19.9 20.8 9.2 9.7 2.08 2.22 1.10 1.14 1.87 1.98 1.53 1.60 65.2 66.5 25.0 27.2 1.17 1.27 0.95 1.07 1.11 1.22 0.96 1.00'),
 'D42':dict(on=[92559,344912,330800,31881],off=[100845,332953,318186,33477],
            pairs=[16604,8390,3019,8522],offpairs=[20934,9636,3087,11657],
            headline='20.4 9.5 2.15 1.11 1.94 1.58 66.4 26.2 1.18 1.06 1.12 0.97',
            ci='20.1 20.7 9.3 9.7 2.11 2.20 1.09 1.12 1.90 1.98 1.56 1.61 66.0 66.9 25.4 27.0 1.15 1.21 1.02 1.11 1.09 1.16 0.96 0.98')}

def hashinfo():
    return {p:rp.digest(p) for p in ('anchor.py','registers.py','signs.py','replayed.json')}

def info(name,data,stats,log):
    total=lambda key:[int(v) for v in data[key].sum(0).tolist()]
    log(name+' | stanzas, clauses, complete, >=4, resets: '+' '.join(map(str,total('totals'))))
    log('order counts inside I:P, across I:P: '+' '.join(map(str,total('pairs'))))
    log('>=2 closed poems: '+str(total('arcN')[0]))
    for k in ['first','later','raw','null','adjusted','open_size','P1','P2','P3','P4','rise1','rise2','rise3','drift','drift_size','I1','I2','I3','I4','inside','across','order_size','image_first','image_final','image_change','image_reset','person_first','person_final','person_change','person_reset']:
        reg.report(k,stats[k],1,5,log)
    if 'exactRR' in stats:
        log('Non-initial stanzas only, exact positions with both clause types; recompute common support in every draw')
        for k in ('exactN','exactF','exactL','exactRR'): reg.report(k,stats[k],1,5,log)
    for u in ('L1','laterL1'):
        n,p,a,e,m,mn,x,y,wt,b,c=data[u].sum(0).tolist()
        log(f'{u} n>=2 stanzas={n:.0f} poems={p:.0f} both={a:.0f} expected={e:.5f} mixed poems={m:.0f} mixed stanzas={mn:.0f} weight={wt:.5f} concordant={b:.5f} discordant={c:.5f}')
        for k in (u,u+'_exposed',u+'_other',u+'_rr',u+'_or',u+'_diff'):
            reg.report(k,stats[k],1,5,log)
    return total('totals')[:4],total('pairs')


def study(model,label,poems,log):
    fresh=(label=='NEW')
    n=len(poems['on']); assert len(poems['off'])==n
    draws,seed=(2000,374712501) if fresh else (1000,20261224)
    log(f'\n{label}: {n} pairs; paired percentile 95% bootstrap over poems B={draws} seed={seed}')
    w=reg.bootstrap(n,draws,seed)
    tabs={}; counts={}; hits={}
    for arm in rp.ARMS:
        data,options=reg.collect(poems[arm],fresh)
        if arm=='on':sites=options; layout=data['exposure']
        tabs[arm]=reg.results(data,w)
        counts[arm],hits[arm]=info(label+' '+arm,data,tabs[arm],log)
        del data,options
    on,off=tabs['on'],tabs['off']
    passed,ret=reg.bars(on,off)
    for k,x in ret.items():reg.report(k,x,1,5,log)
    log(f'{label} bars 1/2/3/4 = {passed} | {sum(passed)}/4')
    keys=['first','later','raw','null','adjusted','drift','inside','across','open_kept','drift_kept','order_kept','L1']
    est={**on,**ret}; pts=[]; bounds=[]
    for k in keys:
        pct=k in ('first','later','inside','across')
        a,b,c=reg.interval(est[k],100. if pct else 1.)
        fmt='.1f' if pct else '.2f'
        pts.append(format(a,fmt));bounds.extend([format(b,fmt),format(c,fmt)])
    point=' '.join(pts); ci=' '.join(bounds)
    log('order: first% later% raw null adjusted drift inside% across% opening_ret drift_ret order_ret L1')
    log(label+' point '+point); log(label+' endpoints '+ci)
    if not fresh:
        t=TARGET[label]
        assert counts['on']==t['on'] and counts['off']==t['off'],counts
        assert hits['on']==t['pairs'] and hits['off']==t['offpairs'],hits
        assert point==t['headline'],(point,t['headline'])
        assert all(passed)
        agree=sum(a==b for a,b in zip(ci.split(),t['ci'].split()))
        log(f'{label} exact counts + published point anchors PASS; bootstrap endpoints {agree}/{len(bounds)} match at printed precision')
    sw=None
    if label!='D42':
        sw=contrast(model,poems['on'],sites,374712551 if fresh else 20261274,w,fresh,log)
    return passed,tabs,sw,layout

@torch.inference_mode()
def main():
    start=time.monotonic()
    receipt=Path('replayed.json')
    if not receipt.exists(): rp.main()
    replay=json.loads(receipt.read_text());assert rp.manifest()==replay['reg']
    frozen=hashinfo(); model=rp.load(threads=1)
    lines=[]
    def log(s):
        lines.append(s);print(s,flush=True)
        with open('anchor.log','a',encoding='utf8') as f:f.write(s+'\n')
    Path('anchor.log').write_text('')
    for line in replay['lines']:log(line)
    log('Replay manifest '+json.dumps(replay['reg'],sort_keys=True))
    reg.parsecheck()
    assert all(c in model.id for c in reg.IMAGES+reg.PERSONS)
    log(f'Hand tests PASS | images ({len(reg.IMAGES)}): {reg.IMAGES} | persons ({len(reg.PERSONS)}): {reg.PERSONS}')
    log('Bars: both openings >=1.8; successive rises >0, 4/1 >=1.4; inside >=60%, across <50%; OFF/ON retention >=2/3 in each. Whole 95% intervals.')
    log('D42 REUSED seeds 4200001..4220000 (both archived halves, spot regeneration only); D47 both arms replayed in full.')
    for label in ('D42','D47'):
        data={}
        for arm,(a,b,c) in rp.sources().items():
            data[arm]=rp.readpoems(a) if label=='D47' else rp.readpoems(b)+rp.readpoems(c)
            assert len(data[arm])==(10000 if label=='D47' else 20000)
        study(model,label,data,log)
    log('Phase 1 ANCHOR PASS | weights '+rp.gate()['weights']+' | elapsed %.2f s'%(time.monotonic()-start))
    assert frozen==hashinfo() and rp.manifest()==replay['reg']
    Path('anchored.json').write_text(json.dumps(dict(lines=lines,code=frozen),ensure_ascii=False,indent=2)+'\n')
    Path('output.txt').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
