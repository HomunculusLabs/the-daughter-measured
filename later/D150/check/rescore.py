"""Use the stock CPU model, independent ordering and implementation of the crossed design."""
import sys
sys.dont_write_bytecode=True
import os,math,torch
from itertools import product
from collections import defaultdict
from pathlib import Path
from screen_audit import index, keys, subjects, cues, owner, vs, old, build, read, sha, weights, expected, output, anchor
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR

@torch.inference_mode()
def run(good):
    assert Path(WDIR).resolve()==weights.parent
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and len(m.vocab)==384
    print('Re-scoring stock Daughter:',torch.__version__,m.embed.dtype,m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
    which=[m.id['呢'],m.id['嗎']]
    assert min(which)>1
    perr=serr=nerr=cerr=0.; table={}; nmatched=0
    def evaluate(group):
        nonlocal perr,serr,nerr,cerr
        ids=torch.tensor([[m.id[t] for t in p] for p in group])
        assert all(p.startswith('~') and not {'呢','嗎','＊'}.intersection(p) for p in group)
        assert all(m.decode(z.tolist())==p for z,p in zip(ids,group))
        assert not torch.isin(ids,torch.tensor([1]+which)).any()
        cache={}; lp=m.forward(ids,cache)
        assert torch.isfinite(lp).all()
        nerr=max(nerr,(lp.exp().sum(-1)-1).abs().max().item())
        # Reconstruct raw readout from input, attention probabilities and MLP outputs.
        # No pointer operation at all in this calculation.
        norm=lambda z:z*torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+1e-6)
        state=m.embed[ids]; w=m.W
        for layer in range(m.c['layers']):
            h=norm(state); z=state
            for head in range(m.c['heads']):
                prefix=f'layers.{layer}.heads.{head}'
                z=z+cache[prefix]@(h@w[prefix+'.v'].T)@w[prefix+'.o'].T
            state=z+cache[f'layers.{layer}.mlp']@w[f'layers.{layer}.second'].T
        out=norm(state)[:,-1]@m.unembed[which].T+w['bias'][ids.shape[1]-1,which]
        raw=lp[:,-1,which]; logratio=raw[:,0]-raw[:,1]
        cerr=max(cerr,((out[:,0]-out[:,1])-logratio).abs().max().item())
        # Also evaluate reported rounding diagnostic by inversion, in the source's precision.
        p=lp[:,-1].exp(); mass=torch.zeros_like(p); mass.scatter_add_(1,ids,cache['copy'][:,-1])
        assert mass[:,which].count_nonzero()==0
        q=p-mass; q=q/q.sum(-1,keepdim=True)
        discrepancy=(q[:,which[0]].log()-q[:,which[1]].log()-logratio).abs().max().item()
        perr=max(perr,discrepancy)
        for i,text in enumerate(group):
            single=m.forward(ids[i].unsqueeze(0))[0]
            serr=max(serr,(single-lp[i]).abs().max().item())
            assert text not in table
            table[text]=single[-1,which].exp().clone()
    def L(p): return torch.log(p[...,0]/p[...,1])
    prior=['~'+s+'在'+v for v in old for s in '你妳他她誰']
    evaluate(prior)
    cal=L(torch.stack([table[p] for p in prior]).reshape(len(old),5,2))
    comp=torch.stack([cal[:,4]-cal[:,:4].mean(1),cal[:,2:4].mean(1)-cal[:,:2].mean(1),cal[:,4]-cal[:,2:4].mean(1)])
    a=(anchor/'output.txt').read_text()
    for idx,t in enumerate(comp):
        u=f'{t.mean():+.4f}'; assert u in output and (idx==2 or u in a)
        if idx==0:
            for v,x in zip(old,t): assert f'{v}={x:+.4f}' in a
    print('D99 (誰−pronoun avg, third−second, 誰−third):',*(f'{m:+.4f}' for m in comp.mean(1)),'person positive',f'{sum(comp[1]>0)}/{len(old)}')
    archive=index('scores.tsv','V frame subject cue')
    assert set(archive)==set(product(vs,cues,subjects,keys))
    bank=sum(good.values(),[]); probs={}; worst=0.; sameprefix=0
    for v,f in product(vs,cues):
        batch=[build(v,f,s,k) for k,s in product(keys,subjects)]
        end={p[-3:] for p in batch}
        assert len(end)==1 and len(set(batch))==len(batch)
        evaluate(batch)
        reset='~'+end.pop()
        if reset not in table: evaluate([reset])
        z=torch.empty((len(subjects),len(keys),2),dtype=torch.float64)
        for i,s in enumerate(subjects):
            for j,k in enumerate(keys):
                text=build(v,f,s,k); r=archive[v,f,s,k]
                assert r['bank']==owner[v] and r['prefix']==text and r['time']==cues[f][j] and int(r['selected'])==(v in bank)
                assert sum(x!=y for x,y in zip(text,build(v,f,s,'B'),strict=True))==(k!='B')
                nmatched+=int(v in bank); sameprefix+=1
                z[i,j]=table[text]; ne,ma=z[i,j]
                data=[ne,ma,math.log(ne),math.log(ma),L(z[i,j]),L(table[reset])]
                ref=[float(r[x]) for x in ['P_ne','P_ma','log_ne','log_ma','L','reset3']]
                worst=max(worst,max(abs(x-float(y)) for x,y in zip(ref,data)))
        probs[v,f]=z
    print('Primary',nmatched,'of',sameprefix,'new prefix scores including rejects,',len(table),'total with D99 and reset3. Archive largest difference',worst)
    print('All dry checks: 0 unknowns, reset3 ties by identity; max normalization error',nerr,'batch vs singleton',serr,'direct no-copy',cerr,'inverse pointer_cancel',f'{perr:.3e}')
    assert max(worst,nerr,serr,cerr,perr)<1e-9
    assert 'pointer_cancel='+f'{perr:.3e}' in output
    assert 'unique model prefixes incl D99 and reset3 '+str(len(table)) in output
    sample=m.generate('~',80,temperature=.85,seed=20261227)+'\n'
    assert sample==read('poem.txt') and sha(weights)==expected
    print('Ritual poem replay identical at seed 20261227. All scores, text and no-copy controls verified.')
    return probs
