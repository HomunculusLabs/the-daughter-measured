"""D47-repl, independent analysis. In this run directory:
dispatcher/dpy analyze.py
Use --regenerate for a full replay from source weights, replacing local caches.
Without --regenerate the original replay/anchor/generation checkpoints are used
only with matching script, input, registration and data hashes. Missing stages
are run serially. All reports and corpora stay in the current run directory.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,time
import torch
import replay as rp
import anchor
import generate
import registers as reg
import sensitivity


def inputs(model,new,log):
    assert new['code']==generate.chk()
    corpus={}
    for arm in rp.ARMS:
        path=Path(f'fresh-{arm}.jsonl.gz')
        assert rp.digest(path)==new['hashes'][arm]
        corpus[arm]=rp.readpoems(path)
        assert len(corpus[arm])==generate.N
        ref=model if arm=='on' else rp.pointer_off(model)
        offsets=[0,1251,5320,9499,generate.N-1]
        count=sum(ref.generate('~',80,temperature=.85,seed=generate.FIRST+i)==corpus[arm][i] for i in offsets)
        log(f'{arm} saved fresh batch vs stock sampler: {count}/{len(offsets)} exact, offsets {offsets}')
        assert count==len(offsets)
    return corpus


def identity(a,on,log):
    # D47 L1 uses all eligible poems with at least two eligible stanzas.
    n,m,k,b=a[a[:,0]>=2].T
    E=(m*k/n).sum().item(); X=(b*(n-m)/n).sum().item(); Y=((k-b)*m/n).sum().item()
    residue=abs((on['L1'][0].item()-1)-(on['L1_rr'][0].item()-1)*Y/E)
    assert residue<1e-12 and abs(X/Y-on['L1_rr'][0].item())<1e-12
    log(f'L1 identity | X={X:.5f}, Y={Y:.5f}, E={E:.5f}. lift - 1 = (RR - 1) Y/E. Compression Y/E={Y/E:.5f} ({Y/E*100:.2f}%); residue {residue:.3g} PASS')


def compact(tabs,sw,log):
    log('\nNEW reader table: percentile 95% CI over 2000 paired whole-poem resamples, no pooling with anchors')
    on=tabs['on'];off=tabs['off']
    def tab(label,x,scale=1,d=3):
        v,l,h=reg.interval(x,scale)
        log(f'{label}: {v:.{d}f} [{l:.{d}f}, {h:.{d}f}]')
    for k in ('first','later','P1','P2','P3','P4','inside','across','image_first','image_final','person_first','person_final','exactF','exactL','L1_exposed','L1_other'):
        tab(k+' %',on[k],100,2)
    for k in ('rise1','rise2','rise3','L1_diff','image_change','person_change'):
        tab(k+' pp',on[k],100,2)
    for k in ('raw','null','adjusted','drift','image_reset','person_reset','exactRR','L1','L1_rr','L1_or','laterL1_rr'):
        tab(k,on[k])
    for k in ('open','drift','order'):
        tab(k+' kept',off[k+'_size']/on[k+'_size'])
    for k in ('raw','adjusted','drift','L1','L1_rr','exactRR'):
        tab('OFF '+k,off[k])
    for k in ('base','insert','secondPeriod','intact','current','global'):
        tab(k+' image %',sw[k+'_image'],100,2)
    for k in ('insert_gain','global_drop'):tab(k+' pp',sw[k],100,2)
    tab('current drop as % of global',(sw['intact_image']-sw['current_image'])/sw['global_drop'],100,2)


def decide(bars,tabs,sw,log):
    on=tabs['on']
    def equiv(vec):
        _,l,h=reg.interval(vec)
        return .9<=l and h<=1.1
    lift=equiv(on['L1']); rr=equiv(on['L1_rr'])
    sign=all(reg.interval(sw[k])[1]>.07 for k in ('insert_gain','global_drop'))
    log(f'New controls: matched-position lower bound >1: {reg.interval(on["exactRR"])[1]>1}; RR within [0.90,1.10]: {rr}.')
    log(f'D47 lift within [0.90,1.10]: {lift}; both image changes lower bound >7 pp: {sign}.')
    if all(bars) and lift and sign:verdict='REPLICATED'
    elif min(on['adjusted'][0].item(),on['drift'][0].item())<=1 or sum(bars)<2:verdict='FAILED'
    else:verdict='PARTIALLY'
    return verdict

@torch.inference_mode()
def main():
    before=rp.gate()
    if '--regenerate' in sys.argv:
        rp.main();anchor.main();generate.main()
    past,_=generate.ensure_anchor()
    if not Path('generated.json').exists():generate.main()
    new=json.loads(Path('generated.json').read_text())
    t=time.monotonic()
    model=rp.load(threads=1)
    reg.parsecheck()
    with open('output.txt','w',encoding='utf-8') as f:
        def log(s):
            print(s,flush=True); print(s,file=f,flush=True)
        for line in past+['']+new['lines']:log(line)
        log('Fresh analysis before: '+str(before))
        log('Code sha256 '+json.dumps({p.name:rp.digest(p) for p in sorted(Path('.').glob('*.py'))},sort_keys=True))
        log('Conditions: 51 images; 4 person characters. Starts use unfinished final clauses; drift, order, L1 and reset require complete clauses. No weight updates.')
        log('Place bins of 10, later reweighted to first; sensitivity drops initial stanzas and uses exact position. Signs: ~ vs 。; site selection inside then between, original absolute place bins.')
        pages=inputs(model,new,log)
        bars,tabs,sw,layout=anchor.study(model,'NEW',pages,log)
        compact(tabs,sw,log)
        identity(layout,tabs['on'],log)
        sensitivity.cal(layout,log)
        verdict=decide(bars,tabs,sw,log)
        poem=model.generate('~',80,temperature=.85,seed=20261225)
        Path('poem.txt').write_text(poem+'\n',encoding='utf-8')
        log('Ritual poem (stock seed 20261225) sha256 '+rp.digest('poem.txt'))
        after=rp.gate();assert after==before
        log('POST weights sha256 '+after['weights']+' unchanged PASS')
        log('POST PREREG.md sha256 '+after['prereg']+' unchanged PASS')
        log('Deviations: none to design, samples or decision rules. Hand-expectation corrections, extra stock spot check and arithmetic identity: RUNLOG.md.')
        log('Fresh analysis elapsed %.2f s'%(time.monotonic()-t))
        log(f'D47-repl verdict {verdict}; anchor PASS; new bars {sum(bars)}/4.')

if __name__=='__main__':main()
