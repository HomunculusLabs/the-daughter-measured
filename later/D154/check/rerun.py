"""Compute the D154-v measurements independently using stock forward for every grid cell.
Run dpy rerun.py, then dpy verify.py from the verification directory.
"""
import sys, os, gzip, json, hashlib, ast, time, contextlib
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode=True
here=Path.cwd()
assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D154-v'
os.environ['TMPDIR']=str(here)
sys.path.insert(0,str(here.parents[1]))
import torch as th
from tools.common import load, WDIR
from daughter import rms_norm
src=here.with_name('20261227-burn-D154')
cut=here.with_name('20261225-burn-D26-repl.cut1')
stock=Path(WDIR)/'model.safetensors'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
pins={stock:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      src/'PREREG.md':'9428d7bbdbe39ab7e69b28bfdb3581e903ca32886035cc87baa51c98731c121f',
      here/'PREREG.md':'6ced9e2c318b74b4aa1f817bfad7f3aea1546828aca88c68148f0d1b7d03c7f3',
      src/'analyze.py':'6be940450d7178210bc0bf8ddc08452adc97d81a94e66b10b8ca563e7ef340d5',
      src/'output.txt':'de1d6633acf58e46f6a4782581e456f5fd152a5f8ed81599403d174cb81bd113',
      cut/'donors.tsv':'19297cd0bd693bdcfe4ab22a594ab25046981bb9a7bd165a804f32dbbbe1049f',
      cut/'fresh.jsonl.gz':'264c750041f4932abaeb0031cf40c02da61f1ccf26e8b13f70395baa29e4a123'}
people='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
signs='~。，？！\n '
closings=signs+'了嗎呢啊呀嘛吧啦麼'
verbs='給喚叫教讓'
targets='愛'+verbs
cards='疼'+targets
fmt=th.float64
labels=['full','N','mass','inClose','inContent','K']


def guard(stage):
    for p,expected in pins.items():
        s=sha(p)
        print(stage,p.parent.name+'/'+p.name,s,flush=True)
        assert s==expected


def bank(m,name,first):
    # Regenerate all seeds up through the final recorded eligible seed, including rejects.
    rec=[json.loads(x) for x in (src/(name+'-prefixes.jsonl')).read_text().splitlines()]
    last=rec[-1]['seed']
    assert len(rec)==512 and first<=last<first+1200
    all_text=[]
    for start in range(first,last+1,96):
        gen=[th.Generator().manual_seed(i) for i in range(start,min(last+1,start+96))]
        ids=th.full((len(gen),1),m.id['~'],dtype=th.long)
        for _ in range(15):
            score=m.forward(ids)[:,-1]/.85
            score[:,m.id['＊']]=-th.inf
            probs=score.softmax(1)
            step=th.stack([th.multinomial(probs[i],1,generator=g) for i,g in enumerate(gen)])
            ids=th.cat((ids,step),1)
        all_text.extend(m.decode(row) for row in ids.tolist())
    for i in range(8):
        assert m.generate('~',15,temperature=.85,seed=first+i)==all_text[i]
    if name=='anchor':
        with gzip.open(cut/'fresh.jsonl.gz','rt') as fd:
            assert all(json.loads(next(fd))[:16]==s for s in all_text)
    good=[dict(seed=first+i,prefix=s,strict=not set(s)&set(verbs)) for i,s in enumerate(all_text) if '疼' not in s and '愛' not in s]
    assert good==rec and good[-1]['seed']==last
    h=th.tensor([m.encode(x['prefix']) for x in good]); strict=th.tensor([x['strict'] for x in good])
    assert h.shape==(512,16) and not (h==1).any()
    print(name,'stock.generate 8/8, batch replay T=0.85, ~ plus 15; final test position 16;',first,last,len(all_text),'seeds; eligible 512/512 JSONL exact; unique',len(set(x['prefix'] for x in rec)),'strict',int(strict.sum()),flush=True)
    return h,strict


def author_gate_only(m,h,which):
    # This one reported value is the author's implementation-specific round-off error.
    # Whitelist only its reviewed pure scorer + gate functions, never its entry point or any file I/O.
    tree=ast.parse((src/'analyze.py').read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in {'build','append_vocab','gate_vocab','label','known_answers','term','partition'}]
    captures=[]
    scope=dict(torch=th, PER=people, CLOSE=closings, SIGNS=signs, ORD=verbs, TARGETS=targets, CARDS=cards, SimpleNamespace=SimpleNamespace,rms_norm=rms_norm,TOL=1e-10,F64=fmt,say=lambda *a:captures.append(' '.join(map(str,a))))
    exec(compile(tree,'reviewed-gate','exec'),scope)
    plan=scope['build'](m,which)
    scope['known_answers']()
    scope['gate_vocab'](m,h[:8],plan,scope['append_vocab'](m,h[:12],plan.x)[:8])
    print('source-only implementation check:',captures[-1],flush=True)
    assert captures[-1] in (src/'output.txt').read_text()


def full_vocab(m,h,token=None,vec=None):
    # No attention reimplementation or last-key shortcuts: use stock on the entire page.
    # ＊ cannot occur in history. Change only its input for the transplant, restore on exit.
    raw=m.embed[1].clone()
    try:
        if vec is not None:
            m.embed[1].copy_(vec)
            token='＊'
        ids=th.cat([h,th.full_like(h[:,0:1],m.id[token])],1)
        mats=[]
        for batch in ids.split(64):
            cache={}
            mixed=m.forward(batch,cache)[:,-1,:].exp()
            copied=(th.nn.functional.one_hot(batch,num_classes=len(m.vocab)).to(fmt)*cache['copy'][:,-1,:,None]).sum(1)
            v=mixed-copied
            assert (v>0).all()
            mats.append(v/v.sum(1,keepdim=True))
        return th.cat(mats)
    finally:
        m.embed[1].copy_(raw)


def norm(mat):
    return mat / mat.sum(-1,keepdim=True)


def info(x):
    return x*x.log2()


def js(p,q):
    # Jensen gap, not ratio-of-mixture KL. Returns one contribution per symbol.
    return (info(p)+info(q))*.5-info((p+q)*.5)


def measure(m,h,name,strict):
    w=m.W
    mask=lambda s: th.tensor([ch not in s for ch in m.vocab])
    n=mask(people); k=mask(people+closings); close=~mask(closings)
    aux=[mask(people+closings+'＊'),mask(people+signs)]
    symbols=''.join(ch for ch,b in zip(m.vocab,k.tolist()) if b)
    assert int(n.sum())==366 and len(symbols)==350 and int(close.sum())==16 and m.vocab[1]=='＊'
    assert (n==(k|close)).all()
    def prep(p):
        pk=norm(p[...,k]); pc=p[...,close]; pn=p[...,n].sum(-1); cm=pc.sum(-1)/pn
        qclose=pc/pn[...,None]; qother=p[...,k]/pn[...,None]
        qs=th.stack([cm,1-cm],dim=-1)
        summary=th.stack((pn,cm,p[...,k].sum(-1),pk[...,symbols.index('＊')]),dim=-1)
        return p,qclose,qother,qs,pk,summary
    target_p=th.stack([full_vocab(m,h,token=t) for t in targets],1)
    ref=prep(target_p)
    ref_aux=[norm(target_p[...,g]) for g in aux]
    pool=''.join(ch for ch in m.vocab if ch!='愛' and float(w['descriptors'][79,m.id[ch]])>.30)
    assert len(pool)==47 and set(verbs+'疼')<=set(pool)
    assert all((float(w['descriptors'][tag,m.id[ch]])>.3)==(ch in '疼愛') for tag in (10,11) for ch in cards)
    print('descriptor row 79 >0.30 excluding 愛:',len(pool),pool,'shared tags 10 and 11 for 疼愛 only among cards',flush=True)
    print('PERSON',len(people),people,'CLOSE',len(closings),repr(closings),'K',len(symbols),flush=True)
    word={ch:w['input.word'][:,m.id[ch]] for ch in pool}
    scale={ch:float(word['疼'].norm()/v.norm()) for ch,v in word.items()}
    normerr=max(float(abs((scale[ch]*v).norm()-word['疼'].norm())) for ch,v in word.items()); assert normerr<1e-12
    print('norm matched',float(word['疼'].norm()),'max residual',normerr,flush=True)
    keys=['intact','疼'] if name=='anchor' else ['intact']+list(cards)
    scores={}; summaries={}; probs={}; terms={}; sens={}
    original=m.embed.clone(); output=m.unembed.clone()
    for c in keys:
        start=time.monotonic()
        if c!='intact':
            # Subtract off the learned component, recovering the fixed card from the intact embedding.
            base=original[m.id[c]]-w['input.word'][:,m.id[c]]
            assert (base-w['input.meaning'].mv(w['descriptors'][:,m.id[c]])).abs().max()<1e-12
        for d in (pool+('愛' if c=='intact' else '0')):
            if c=='intact':
                pr=target_p[:,targets.index(d)] if d in targets else full_vocab(m,h,token=d)
            else:
                vec=base if d=='0' else base+scale[d]*word[d]
                pr=full_vocab(m,h,vec=vec)
            a=prep(pr[:,None,:]); ix=(c,d)
            ff=js(a[0],ref[0]).sum(-1)
            cj=js(a[1],ref[1]).sum(-1)
            kj=js(a[2],ref[2]).sum(-1)
            # Mass component by class; subtract it from that class's joint terms.
            # Posterior class weights enter via the joint probabilities themselves.
            cm,km=js(a[3],ref[3]).unbind(-1)
            tok=js(a[4],ref[4])
            scores[ix]=th.stack((ff,cj+kj,cm+km,cj-cm,kj-km,tok.sum(-1)),-1)
            summaries[ix]=a[5].mean((0,1))
            if c in ('intact','疼'):
                probs[ix]=a[4].mean((0,1)); terms[ix]=tok.mean(0)
                if name=='fresh':
                    sens[ix]=th.stack([js(norm(pr[:,None,g]),b).sum(-1).mean(0) for g,b in zip(aux,ref_aux)],1)
        print(name,'finished',c,'arms',len(scores),'elapsed for block %.1fs'%(time.monotonic()-start),flush=True)
    assert th.equal(m.embed,original) and th.equal(m.unembed,output)
    restore=float((scores['疼','疼']-scores['intact','疼']).abs().max())
    selferr=max(float(scores['intact',ch][:,i].abs().max()) for i,ch in enumerate(targets))
    stack=th.stack(list(scores.values()))
    residual=float((stack[...,1]-stack[...,2:5].sum(-1)).abs().max())
    assert stack.min()>-1e-10 and stack.max()<1+1e-10 and max(residual,selferr,restore)<1e-10
    print(name,'identity errors restore self partition',restore,selferr,residual,flush=True)
    return dict(scores=scores,summaries=summaries,probs=probs,terms=terms,sens=sens,pool=pool,scale=scale,strict=strict,symbols=symbols)


@th.inference_mode()
def main():
    print('D154-v | independent stock-forward replay | old cut1 then fresh | units bits; copy removed, T=1, unmasked. 2026-12-27')
    guard('before')
    try:
        m=load(threads=1)
    except Exception as exc:
        print('blocked:',repr(exc));raise
    print('torch',th.__version__,m.embed.dtype,m.embed.device,'threads',th.get_num_threads(),'nice',os.nice(0))
    assert m.embed.dtype==fmt and m.embed.device.type=='cpu' and th.get_num_threads()==1 and os.nice(0)>=15
    for name,start in [('anchor',626260001),('fresh',154270001)]:
        h,strict=bank(m,name,start)
        result=measure(m,h,name,strict)
        # Only the scorer's last-bit error is replayed with the original functions. Results above do not depend on this.
        author_gate_only(m,h,'疼' if name=='anchor' else cards)
        th.save(result,here/('tmp-'+name+'.pt')) # derived statistics only, deleted after comparison
        del result
    poem=m.generate('~',80,temperature=.85,seed=20261227)
    assert poem==(src/'poem.txt').read_text()
    print('ritual poem seed 20261227, 80 new tokens, exact source match',sha(src/'poem.txt'))
    guard('after')
    print('Measurement replay finished')

if __name__=='__main__':
    with open('measurement.txt','w',encoding='utf8',buffering=1) as log,contextlib.redirect_stdout(log): main()
    print('D154-v measurements done')
