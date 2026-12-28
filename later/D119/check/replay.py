"""D119-v. Fresh bilinear-kernel implementation, no import or execution of D119 code.
Run locally via the assigned dpy. Writes only aggregated replay.json and output.txt.
"""
import sys
sys.dont_write_bytecode=True
import math, json, time, copy, hashlib, gzip, itertools, traceback
from pathlib import Path
from collections import defaultdict
from contextlib import redirect_stdout
import torch as t
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261227-burn-D119-v'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR
src=here.parent/'20261227-burn-D119'
archive=here.parent/'20261224-wave5-D42'
weight=Path(WDIR)/'model.safetensors'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
t.set_num_threads(1); t.set_grad_enabled(False); t.set_default_dtype(t.float64)
start=time.monotonic()
checks=defaultdict(float)
def near(name,x,y):
    d=(x-y).abs().max().item()
    assert d < 1.e-9,(name,d)
    checks[name]=max(checks[name],d)

def setup():
    global m,off,W,d,period,lf,tilde,marks,tg,QK,OV,pre,post,heads
    m=load(threads=1); W=m.W
    off=copy.copy(m); off.W=dict(W); off.W['layers.0.heads.0.o']=t.zeros_like(W['layers.0.heads.0.o'])
    assert m.embed.device.type=='cpu' and t.get_num_threads()==1 and m.embed.dtype==t.float64
    d=m.c['width']; assert d==128
    period,lf,tilde=m.encode('。\n~'); tg=[lf,tilde]
    marks=t.tensor([ch in '~＊。\n， ？！' for ch in m.vocab]); assert marks.sum()==8
    print('L0H0, L1H0, L1H1. CPU float64 threads=1. D72 signs',repr(m.decode(t.where(marks)[0].tolist())))
    # Let x_i be an unprojected normalized row. Compute x_i M x_j^T separately
    # for each half; roll contributions to the next SCORE, never the state or id.
    heads=[[f'layers.{l}.heads.{i}' for i in range(2)] for l in range(2)]
    QK={}; OV={}; pre=[]; post=[]
    for name in sum(heads,[])+['pointer']:
        QK[name]=tuple(u.T@v/math.sqrt(d) for u,v in zip(W[name+'.q'].chunk(2),W[name+'.k'].chunk(2)))
        if name!='pointer': OV[name]=(W[name+'.o']@W[name+'.v']).T.contiguous()
    for l in range(2):
        pre.append(W[f'layers.{l}.first'].T.contiguous()); post.append(W[f'layers.{l}.second'].T.contiguous())

def norm(x): return x*t.rsqrt(t.mean(t.square(x),dim=-1,keepdim=True)+1e-6)
def mlp(x,i): return x+t.clamp_min(norm(x)@pre[i],0)@post[i]

def att(n,i,now,hist):
    lag,same=QK[n]; T=now.shape[1]
    raw=(now@same)@hist.mT
    # diagonal with own current key; history contributes delayed part, incl. t-1 -> t
    raw.diagonal(dim1=-2,dim2=-1).copy_(((now@same)*now).sum(-1))
    raw[:,:,1:]+=(now@lag)@hist[:,:-1].mT
    return (raw+W[f'position.{i}'][:T,:T]).masked_fill(t.ones((T,T),dtype=t.bool).triu(1),-t.inf).softmax(-1)

# Blocks K=ab, V=cd, P=e. Build all block-respecting paths through the lattice.
paths=[]
for order in itertools.permutations(('ab','cd','e')):
    for parts in itertools.product(*(list(itertools.permutations(g)) for g in order)):
        paths.append(''.join(''.join(p) for p in parts))
key=lambda x:''.join(sorted(x))
coalitions=sorted({key(order[:i]).replace('e','') for order in paths for i in range(6)})
mainkeys={'K':'ab','V':'cd','P':'e','KV':'abcd','KP':'abe','VP':'cde','KVP':'abcde'}
assert len(paths)==24 and len(coalitions)==12

def allocate(values):
    out={}; acc=defaultdict(list)
    for path in paths:
        s=''
        for atom in path:
            more=key(s+atom); acc[atom].append(values[more]-values[s]); s=more
    for letter,name in zip('abcde',['K0','K1','V0','V1','P']):out[name]=t.stack(acc[letter]).mean(0)
    for name in ['K','V']:out[name]=out[name+'0']+out[name+'1']
    near('allocation vs full',out['K']+out['V']+out['P'],values['abcde']-values[''])
    # Independently, pointer marginal with combinatorial coalition weights
    p=sum((values[k+'e']-values[k])*w for k,w in [('',2),('ab',1),('cd',1),('abcd',2)])/6
    near('pointer marginal formula',p,out['P'])
    return out


def block(ids):
    b,z=t.where(ids==period); N=len(b); T=ids.shape[1]; site=t.arange(N)
    signs=marks[ids]; word=~signs; ix=t.arange(T); j=ix[None,:]; i=ix[:,None]
    prior=j<z[:,None]; local=ids[b]
    hasLF=((local==lf)&prior).any(-1)
    targ=t.stack([local==k for k in tg],-1).double()
    x=m.embed[ids]; h=norm(x)
    a=att(heads[0][0],0,h,h); val=h@OV[heads[0][0]]
    c=x+att(heads[0][1],1,h,h)@(h@OV[heads[0][1]])
    def layer0(drop): return mlp(c+a.masked_fill(drop,0)@val,0)
    X={'N':mlp(c+a@val,0),'SW':mlp(c,0),'S':layer0(signs[:,:,None]),'W':layer0(word[:,:,None])}
    H={k:norm(v) for k,v in X.items()}
    # Full causal earlier passes. History used by the pointer includes both later heads and MLP.
    final={}
    for k,hist in H.items():
        r=X[k]
        for hi,n in enumerate(heads[1]):r=r+att(n,hi,hist,hist)@(hist@OV[n])
        final[k]=norm(mlp(r,1))
    # Supplemental relays: mask the specified EDGES of the post-softmax matrix, without renormalization.
    row=word[:,:,None]; col=signs[:,None,:]; one=(j==i-1); edge=one&col
    first=edge.any(-1,keepdim=True)
    prevtype={n:edge&(ids[:,None,:]==tok) for n,tok in [('viaLF',lf),('viaTilde',tilde),('viaPeriod',period)]}
    masks=dict(all=row,first=row&first,otherWordRows=row&~first,fromSign=row&col,fromWord=row&~col,
               oneBackSign=row&edge,otherWrites=row&~edge,oneBackWord=row&one&~col,
               viaOther=row&edge&~(prevtype['viaLF']|prevtype['viaTilde']|prevtype['viaPeriod']))
    masks.update({k:row&v for k,v in prevtype.items()})
    relay={name:norm(layer0(mask)) for name,mask in masks.items()}
    near('relay all past word rows',relay['all'],H['W'])
    for hist in relay.values():near('relay leaves signs alone',hist[signs],H['N'][signs])
    # Scoring many counterfactuals together for each stop. Last dimension of returned
    # table is actual vocabulary mass plus copied mass, using the single raw softmax.
    lag,same=QK['pointer']; pos=W['position.2'][z,:T].unsqueeze(1); bias=W['bias'][z,None,:]
    beyond=(j>z[:,None])[:,None,:]
    stock=final['N'][b].mT.contiguous()
    def read(raw,donors):
        u=norm(mlp(t.stack(raw,1),1))
        qs=u@same; ql=u@lag; logits=u@m.unembed.T+bias
        selfscores=(qs*u).sum(-1)
        for hist in donors:
            histT=stock if hist=='N' else final[hist][b].mT.contiguous()
            scores=t.bmm(qs,histT); scores[site,:,z]=selfscores
            scores[:,:,1:]+=t.bmm(ql,histT[:,:,:-1])
            scores=(scores+pos).masked_fill_(beyond,-t.inf)
            allprob=t.cat([logits,scores],-1).softmax(-1)
            vm=allprob[:,:,tg]; cp=allprob[:,:,len(m.vocab):]; cm=t.bmm(cp,targ)
            if (~hasLF).any():near('no LF copy in any arm',cm[~hasLF,:,0],0.)
            yield hist,u,vm+cm,vm,cm,cp,logits
    def decomp(vm,cm,cp,logits,j):
        g=cp[:,j].sum(-1,keepdim=True).expand(-1,2)
        return {'vMass':vm[:,j],'cMass':cm[:,j],'floor':logits[:,j].softmax(-1)[:,tg],
                'budget':g,'condCopy':cm[:,j]/g}
    out={}
    for q,now in enumerate(('N','SW')):
        qname=str(q); current=H[now]; startx=X[now][b,z]
        # All L1 writes: swap strict-past attention inputs independently of value inputs.
        # Compute mixed values in normalized-state space, THEN apply OV.
        writes={}; lat=[]
        for hi,n in enumerate(heads[1]):
            ov=OV[n]
            for k,hist in H.items():
                at=att(n,hi,current,hist); diag=at.diagonal(dim1=-2,dim2=-1).clone().unsqueeze(-1)
                at=at.tril(-1)
                for v in H if k=='N' else ('N',k):
                    writes[hi,k,v]=((at@H[v]+diag*current)[b,z])@ov
                if hi==0 and k=='N':
                    for v in relay.values():lat.append(((at@v+diag*current)[b,z])@ov)
        prefix='q'+qname+'.'; source_results={}
        for srcname in ('SW','S','W'):
            arr=[]
            for mask in coalitions:
                donor=lambda a:srcname if a in mask else 'N'
                arr.append(startx+writes[0,donor('a'),donor('c')]+writes[1,donor('b'),donor('d')])
            grid={}
            for hist,u,pr,vm,cm,cp,logits in read(arr,['N',srcname]):
                for r,mask in enumerate(coalitions):grid[mask+('' if hist=='N' else 'e')]=pr[:,r]
                if srcname=='SW':
                    r=coalitions.index('' if hist=='N' else 'abcd')
                    p=int(hist!='N'); out[f'Y{p}{q}']=pr[:,r]
                    if not p: low=decomp(vm,cm,cp,logits,r)
                    else: high=decomp(vm,cm,cp,logits,r)
                    if p==q:
                        near('self vs causal state '+now,u[:,r],final[now][b,z])
                        ref={}; gold=(m if q==0 else off).forward(ids,ref).exp()[b,z]
                        near('forward LF ~ '+now,pr[:,r],gold[:,tg]); near('copy slots '+now,cp[:,r],ref['copy'][b,z])
            near('same sham across donors',grid[''],out[f'Y0{q}'])
            source_results[srcname]=allocate(grid)
            source_results[srcname]['total']=grid['abcde']-grid['']
            if srcname=='SW':
                for label,mask in mainkeys.items():out[prefix+'iso.'+label]=grid[mask]-grid['']
                for k in low: out[prefix+k]=high[k]-low[k]
                mid=lambda s:(low[s]+high[s])/2
                out[prefix+'viaFloor']=(1-mid('budget'))*out[prefix+'floor']
                out[prefix+'viaAim']=mid('budget')*out[prefix+'condCopy']
                out[prefix+'viaBudget']=(mid('condCopy')-mid('floor'))*out[prefix+'budget']
                near('symmetric decomposition',sum(out[prefix+k] for k in ['viaFloor','viaAim','viaBudget']),grid['abcde']-grid[''])
            if srcname=='W': v0ref=grid['c']
        for metric in source_results['SW']:
            full,s,w=[source_results[k][metric] for k in ('SW','S','W')]
            cross=full-s-w
            for key0,v in [('SW',full),('S',s),('W',w),('Scredit',s+cross/2),('Wcredit',w+cross/2)]:
                out[prefix+key0+('.'+metric if metric!='total' else '')]=v
            if metric=='total':out[prefix+'SxW']=cross
        # Supplemental values only through L1H0. Self and every other history path remain as specified.
        arr=[startx+w+writes[1,'N','N'] for w in lat]
        _,_,rprobs,*_=next(read(arr,['N']))
        near('relay vs W V0 only',rprobs[:,0],v0ref)
        ex=prefix+'relay.'
        for name,prob in zip(relay,rprobs.unbind(1)):out[ex+name]=prob-out[f'Y0{q}']
        for pair in [('first','otherWordRows'),('fromSign','fromWord'),('oneBackSign','otherWrites')]:
            for x1,x2 in itertools.permutations(pair):out[ex+'share_'+x1]=(out[ex+x1]+out[ex+'all']-out[ex+x2])/2
        out[ex+'singleMinusHalf']=out[ex+'oneBackSign']-out[ex+'all']/2
    out['past']=out['Y10']-out['Y00'];out['query']=out['Y01']-out['Y00'];out['both']=out['Y11']-out['Y00']
    out['extra']=out['Y11']-out['Y01'];out['queryAfterPast']=out['Y11']-out['Y10']
    out['I']=out['queryAfterPast']-out['query']
    for key0 in ('K','V','P','K0','K1','V0','V1'):out['I.'+key0]=out['q1.SW.'+key0]-out['q0.SW.'+key0]
    out['H3']=out['q1.S']-out['q1.W'];out['H4']=2*out['q1.SW.P']-out['extra']
    return t.stack(list(out.values()),1)*100,list(out)


def intervals(arr):
    # First entry = sample estimate, next = bootstrap draws. Linear interpolation on sorted draws.
    both=t.cat([arr,arr[...,:1]-arr[...,1:]],-1)
    v=both[1:].sort(0).values; parts=[both[0]]
    for p in [.025,.975]:
        a=(len(v)-1)*p; u=math.floor(a); parts.append(v[u]+(v[u+1]-v[u])*(a-u))
    return t.stack(parts,-1)

def study(label,n,filename,first,seed):
    srcfile=archive/filename
    h=sha(srcfile); assert h in (here.parent/'20261225-burn-D72/output.txt').read_text()
    with gzip.open(srcfile,'rt',encoding='utf-8') as f: pages=[json.loads(next(f)) for _ in range(n)]
    assert all(len(x)==81 and x.startswith('~') and all(c in m.id and c!='＊' for c in x) for x in pages)
    for k in (0,n//2,n-1):assert m.generate('~',80,temperature=.85,seed=first+k)==pages[k]
    print(label,'D42',filename,h,'stock endpoints + midpoint OK; seeds',first,'to',first+n-1,n,'poems, bare ~, 80 draws 0.85. t=0..79')
    ids=t.tensor([m.encode(x[:-1]) for x in pages]); pg,z=t.where(ids==period)
    # Independently define all strata using literal text slices, excluding the stop itself.
    texts=[pages[b][:idx] for b,idx in zip(pg.tolist(),z.tolist())]
    nl=t.tensor([x.count('\n') for x in texts]); dl=t.tensor(['。\n' in x for x in texts]);dt=t.tensor(['。~' in x for x in texts])
    groups=dict(all=pg>=0,noLF=nl==0,hasLF=nl>0,oneLF=nl==1,multiLF=nl>1,noDotLF=~dl,hasDotLF=dl,bothPairs=dl&dt)
    pieces=[]; keys=None
    for i,batch in enumerate(ids.split(16)):
        x,order=block(batch)
        if keys is None:keys=order
        assert order==keys
        pieces.append(x)
        if (i+1)%16==0 or not i:print(label,'poems',16*(i+1),'elapsed seconds %.2f'%(time.monotonic()-start),flush=True)
    raw=t.cat(pieces); assert len(raw)==len(pg) and raw.isfinite().all()
    print(label,n,'poems,',len(pg),'full stops. 1000 poem bootstrap draws; seed',seed,'paired 95% intervals. LF ~ LF-minus-~')
    rng=t.Generator().manual_seed(seed); draws=t.randint(n,(1000,n),generator=rng)
    freq=t.bincount((draws+n*t.arange(1000)[:,None]).flatten(),minlength=1000*n).reshape(-1,n).double()
    freq=t.cat([t.ones(1,n),freq]);assert (freq.sum(-1)==n).all()
    estimates={}; extra={}; tot=raw[:,keys.index('extra')].sum(0)
    for g,sel in groups.items():
        counts=t.bincount(pg[sel],minlength=n)
        data=raw[sel]; contrib=data[:,keys.index('extra')].sum(0)
        # Reduce to whole-poem sums with segment boundaries at exact lengths, including empty poems.
        num=t.segment_reduce(data,'sum',lengths=counts).flatten(1)
        vals=((freq@num)/(freq@counts.double())[:,None]).reshape(len(freq),len(keys),2)
        assert vals.isfinite().all(); extra[g]=vals[:,keys.index('extra')]
        result=dict(zip(keys,intervals(vals).tolist()))
        result.update(sites=int(sel.sum()),poems=int((counts>0).sum()),weight=len(data)/len(raw),contrib=(contrib/len(raw)).tolist(),share=(100*contrib/tot).tolist())
        estimates[g]=result
        print(label,g,'sites',len(data),'poems',result['poems'],'LF share of extra %% %.3f'%result['share'][0])
        report=['past','query','both','extra','I']
        if g=='all':report=['Y00','Y10','Y01','Y11']+report+['H3','H4','q1.S','q1.W','q1.SxW','q1.Scredit','q1.Wcredit','q1.SW.V0','q1.Wcredit.V0','q1.SW.V1','q1.vMass','q1.cMass']
        if g in ('all','noLF','hasLF','bothPairs'):
            report+=[f'q{q}.SW.{k}' for q in (0,1) for k in ('K','V','P')]+['q1.iso.P','q1.iso.KV','q1.relay.oneBackSign']
        if g=='all':report+=['q1.relay.'+k for k in ['all','first','otherWordRows','oneBackWord']]+['q0.relay.oneBackSign']
        for name in report:print(label,g,name,fmt(result[name]))
    for diff,yes,no in [('H2','hasLF','noLF'),('dotDiff','hasDotLF','noDotLF')]:
        estimates['all'][diff]=intervals(extra[yes]-extra[no]).tolist();print(label,diff,fmt(estimates['all'][diff]))
    if label=='A':
        assert len(pg)==28580
        ref=[.361,2.451,4.946,8.259]; vals=[estimates['all'][x][i][0] for i in (0,1) for x in ('query','both')]
        err=max(abs(y-r) for y,r in zip(vals,ref));print('D72 local/global anchor',' '.join('%+.3f'%v for v in vals),'max abs err',err);assert err<.001
    return estimates,set(x[:-1] for x in pages)

def fmt(x):return ' | '.join('%+.4f [%+.4f, %+.4f]'%tuple(v) for v in x)
def main():
    init=sha(weight);print('D119-v start',init,'verifier prereg',sha(here/'PREREG.md'),'replay.py',sha(here/'replay.py'))
    assert init=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    setup()
    ritual=m.generate('~',80,temperature=.85,seed=20261227)
    assert ritual+'\n'==(src/'poem.txt').read_text()
    print('D119 poem.txt stock seed=20261227 exact',repr(ritual))
    A,a=study('A',2048,'poems-on.jsonl.gz',4200001,11901)
    B,b=study('B',1024,'poems-fresh-on.jsonl.gz',4210001,11902)
    print('common full pages',len(a&b));assert not a&b
    for k,v in checks.items():print('independent gate',k,'max',v)
    print('H2 minimum poems/stratum',min(bank[g]['poems'] for bank in (A,B) for g in ('noLF','hasLF')))
    passes=[]
    for j,k in enumerate(['past','H2','H3','H4'],1):
        (pt,lo,hi),check=A['all'][k][0],B['all'][k][0][0]
        ok=lo>0 and check>0 and (pt>=1.0 if j<=2 else pt>0)
        if j==2: assert min(bank[g]['poems'] for bank in (A,B) for g in ('noLF','hasLF'))>=100
        if j>=3:ok &= min(bank['all']['extra'][0][0] for bank in (A,B))>0
        passes.append(ok);print(f'H{j}',k,'A %+.4f [%+.4f,%+.4f] half-width %.4f B %+.4f'%(pt,lo,hi,(hi-lo)/2,check),'PASS' if ok else 'MISS')
    print('D119',('SUPPORTED' if all(passes) else 'PARTIALLY SUPPORTED' if any(passes) else 'REFUTED'),f'{sum(passes)}/{len(passes)}')
    print('D119-v end',sha(weight),'prereg',sha(here/'PREREG.md'));assert init==sha(weight)
    Path('replay.json').write_text(json.dumps({'A':A,'B':B},allow_nan=False))
    print('REPLAY COMPLETE',time.monotonic()-start)
if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as f,redirect_stdout(f):
        try: main()
        except Exception: traceback.print_exc(file=f); raise
