"""D146-v. Independent matched panel. Run only with the campaign dpy from here."""
import sys
sys.dont_write_bytecode=True
import os, hashlib, csv, math, gzip, time, re
from pathlib import Path
from datetime import datetime
import torch as t
here=Path.cwd()
assert here==Path(__file__).resolve().parent and here.name=='20261227-burn-D146-v'
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import load, Daughter, WDIR
src=here.with_name('20261227-burn-D146')
weights=Path(WDIR)/'model.safetensors'
start=time.monotonic()
log=open('replay.log','w',buffering=1)
def say(*msg): print(*msg,file=log,flush=True)
def status(*msg): print(round(time.monotonic()-start,2),*msg,flush=True)
def digest(x): return hashlib.sha256(x if isinstance(x,bytes) else x.read_bytes()).hexdigest()
def snap():
    files=[*src.iterdir(),here/'PREREG.md',here/'replay.py',weights]
    return {('source.PREREG.md' if p==src/'PREREG.md' else p.name):digest(p) for p in files if p.is_file()}
def peak(a): return a.abs().max().item()
def bit(a,b): return t.equal(a.contiguous().view(t.int64),b.contiguous().view(t.int64))
def display(s): return s.translate(str.maketrans({'\n':'⏎',' ':'␣'}))
N=1536; L=80; B=64; first=146827001; dtype=t.float64; bars=1.e-9
signs='~。\n？！'; seven=signs+'， '
before=snap(); rec=(src/'output.txt').read_text()
assert before['model.safetensors']=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert before['source.PREREG.md']=='f3758107ab2d2f563b2a28d52f5a1905ef05f7e36438e94052d88c8f44af5138'
for f in ['model.safetensors','source.PREREG.md','analyze.py']: assert rec.count(before[f])==2
assert before['poem_stats.tsv'] in rec
say('D146-v fresh code start',datetime.now().astimezone().isoformat())
for k,v in before.items(): say(k,v)
# Always store as character x hidden, never edit m or m.W.
@t.inference_mode()
def run():
    m=load(threads=1); w=m.W; card=w['descriptors'].T; V,H=card.shape
    assert (V,H)==(384,128) and m.embed.dtype==dtype and m.embed.device.type=='cpu' and t.get_num_threads()==1
    say('torch',t.__version__,'CPU',t.get_num_threads(),'nice',os.nice(0),'params tables',len(w))
    def model(lookups):
        reader=object.__new__(Daughter)
        reader.__dict__.update(m.__dict__); reader.embed,reader.unembed=[a.T.contiguous().T for a in lookups]
        return reader
    idx=m.encode(signs); rows=t.tensor(idx); words=m.encode('愛你')
    assert m.decode(idx)==signs and m.vocab[1]=='＊'
    for g in [signs,'， ']:
        ids=m.encode(g); same=t.where((card==card[ids[0]]).all(1))[0].tolist()
        assert sorted(ids)==same
        say('exact card group',display(g),same)
    u,s,vt=t.linalg.svd(card,full_matrices=False)
    assert t.linalg.matrix_rank(card)==H
    # P from the left singular vectors; a second solve after row mixing ensures span invariance.
    scale=t.linspace(0.5,2.,H,dtype=dtype)
    remix=card*scale + .125*card.roll(3,1)
    assert t.linalg.matrix_rank(remix)==H
    # N from minimum-norm exact fit of the stacked word+map design, not the dual normal equation.
    design=t.cat((t.eye(V,dtype=dtype),card),dim=1)
    stock=(m.embed,m.unembed); coords={r+z:[] for r in 'RNP' for z in 'KS'}
    sums={r:[] for r in 'RNP'}; legacy={r:[] for r in 'NP'}; legacy_center={r:[] for r in 'RNP'}
    # The exact order of operations in these secondary checks targets the source float64 bounds only.
    proj=t.linalg.qr(card,mode='reduced').Q; proj=proj@proj.T
    U,d,Vt=t.linalg.svd(card.T,full_matrices=False)
    energies=t.zeros(2,dtype=dtype)
    def exact_sum(T,K):
        # recover both high term and rounding remainder using Python fsum, not TwoSum
        a=T.flatten().tolist(); b=K.flatten().tolist(); z=[]; residual=[]
        for c,y in zip(a,b):
            h=c-y; l=math.fsum((c,-y,-h)); residual.append(abs(l)); z.append(math.fsum((h,y,l)))
        return t.tensor(z,dtype=dtype).reshape_as(T),max(residual)
    for side,T in zip(('input','output'),stock):
        own=w[side+'.word'].T; tr=w[side+'.meaning'].T
        other_order=own+card@tr
        say(side,'transpose-first GEMM diagnostic: different entries',int((other_order!=T).sum()),'max abs',peak(T-other_order))
        rk=(tr.T@card.T).T
        assert bit(T,own+rk)
        fit=t.linalg.lstsq(design,T,driver='gels').solution
        ns,nm=fit.split([V,H]); nk=card@nm
        pk=u@(u.T@T); ps=T-pk
        check=t.linalg.lstsq(remix,T,driver='gels').solution
        err=max(peak(ns+nk-T),peak(card.T@ns-nm),peak(card.T@ps),peak(ps.T@pk),peak(remix@check-pk))
        assert err<1e-10
        old=own.square().sum()+tr.square().sum(); new=fit.square().sum(); energies.add_(t.stack([old,new]))
        say(side,'N (augmented minimum norm) and P (SVD) max error',err,'savings %.6f%%'%(100*(1-new/old)))
        # Compute separately the worker's ordinary N/P and centering targets, including roundoff.
        orig_d=card.T; gram=t.eye(H,dtype=dtype)+orig_d@card
        b=t.linalg.solve(gram,(tr.T-own.T@card).T).T.contiguous()
        legacy['N'].append(((own.T+b@orig_d)+(tr.T-b)@orig_d).T)
        legacy['P'].append((T.T@(t.eye(V,dtype=dtype)-proj)+((T.T@Vt.T/d)@U.T)@orig_d).T)
        orig_ks={'R':tr.T@orig_d,'N':t.linalg.solve(gram,orig_d@T).T.contiguous()@orig_d,'P':T.T@proj}
        for r,k in orig_ks.items():
            l=own.T if r=='R' else T.T-k
            ctr=T.T.clone(); ctr[:,idx]=l[:,idx].mean(1,keepdim=True)+k[:,idx]; legacy_center[r].append(ctr.T)
        for r,K,S in [('R',rk,own),('N',nk,T-nk),('P',pk,ps)]:
            coords[r+'K'].append(K); coords[r+'S'].append(S)
            combined,lo=exact_sum(T,K) if r!='R' else (S+K,0.)
            assert bit(combined,T) and peak(orig_ks[r].T-K)<1e-10
            sums[r].append(combined)
            def gaps(tab): return tab[rows,None,:]-tab[None,rows,:]
            discrepancy=max(peak(gaps(S)-gaps(T)),peak(gaps(K)))
            assert discrepancy<1e-10 and K.norm()>S.norm()
            say(side,r,'norm K %.8f S %.8f'% (K.norm(),S.norm()),'compensated bitwise OK, max remainder',lo,'sign pair max',discrepancy)
    say('D rank',H,'sigma_min %.10f'%s[-1], 'combined saving %.6f%%'%(100*(1-energies[1]/energies[0])))
    raw=gzip.decompress((src/'poems.txt.gz').read_bytes()); assert digest(raw) in rec
    lines=[line.replace('⏎','\n').replace('␣',' ') for line in raw.decode().splitlines()]
    assert len(lines)==N and all(len(line)==L+1 and line.startswith('~') and 1 not in m.encode(line) for line in lines)
    pages=t.tensor([m.encode(line) for line in lines]); say('decompressed sha256',digest(raw))
    for i in [0,1,427,768,1391,N-2,N-1]: assert lines[i]==m.generate('~',80,.85,first+i)
    poem=m.generate('~',80,.85,20261227); assert (src/'poem.txt').read_text()==poem+'\n' and display(poem) in rec
    say('stock generate on endpoints and interior: 7/7; ritual 20261227 matches',display(poem))
    assert bit(sums['N'][0],sums['P'][0]) and bit(sums['N'][1],sums['P'][1])
    refs={r:model(pair) for r,pair in sums.items()}; alt={r:model(pair) for r,pair in legacy.items()}; worst=dict.fromkeys('NP',0.)
    generated=0; num=0; status('stock gates')
    for st in range(0,N,B):
        X=pages[st:st+B,:-1]; R=m.forward(X); num+=R.numel(); assert t.isfinite(R).all()
        for r,reader in refs.items(): assert bit(reader.forward(X),R)
        for r,reader in alt.items():
            pred=reader.forward(X); worst[r]=max(worst[r],peak(pred-R)); assert t.equal(pred.argmax(-1),R.argmax(-1))
        # Replay every draw from stock's teacher-forced probabilities. Induction since prompt and all prior draws agree.
        R[:,:,1]=-t.inf; probs=(R/.85).softmax(-1)
        for j,prob in enumerate(probs):
            rng=t.Generator().manual_seed(first+st+j)
            drawn=t.cat([t.multinomial(step,1,generator=rng) for step in prob])
            assert t.equal(drawn,pages[st+j,1:]); generated+=drawn.numel()
    assert max(worst.values())<bars
    say('stock parity R N P before cuts %d/%d each'% (num,N*L*V),'ordinary max errors',worst,'top changes 0')
    say('fresh seeds %d..%d: %d poems x %d, teacher-forced stock replay T=0.85 mask ＊ %d/%d; scoring raw T=1'%(first,first+N-1,N,L,generated,N*L))
    # Counterfactual stock no-census using native zero table on a separate in-memory instance only.
    config={'config':m.c,'vocab':m.vocab}
    def zeroed(*keys): return Daughter(w | {k:t.zeros_like(w[k]) for k in keys},config)
    census=zeroed('bias')
    # Full R uses native zero-descriptor/zero-word. Others: use the minimum-norm solution directly or SVD.
    modes=['full','global','column']; cuts={}; controls=[]; ctr=[]; residuals=[]
    nums=list(coords); sides=[t.stack([coords[k][i] for k in nums]) for i in range(2)]
    for dose in modes:
        bySide=[]
        for T,perturb in zip(stock,sides):
            if dose=='full': bySide.append(t.stack([coords[k[0]+('K' if k[1]=='S' else 'S')][len(bySide)] for k in nums]));continue
            dims=(1,2) if dose=='global' else (2,)
            norm=t.linalg.vector_norm(perturb,dim=dims,keepdim=True); target=norm.min(0).values
            assert (target>0).all(); edited=T-(perturb/norm)*target
            residuals.append(peak(t.linalg.vector_norm(T-edited,dim=dims,keepdim=True)-target))
            bySide.append(edited)
        for key,tables in zip(nums,zip(*bySide)): cuts[dose+'.'+key]=model(tables)
    for k,ab in [('full.RK',zeroed('descriptors')),('full.RS',zeroed('input.word','output.word'))]:
        assert bit(cuts[k].embed,ab.embed) and bit(cuts[k].unembed,ab.unembed)
        cuts[k]=ab
    for T in stock:
        avg=T.clone(); avg[rows]=T[rows].mean(dim=0); ctr.append(avg)
    center={'in':model([ctr[0],stock[1]]),'out':model([stock[0],ctr[1]]),'both':model(ctr)}
    compare={r:model(pair) for r,pair in legacy_center.items()}
    rng=t.Generator().manual_seed(146009)
    for j in range(19):
        sham=[]
        for T,A in zip(stock,ctr):
            e=T[rows]-A[rows]; order=t.randperm(H,generator=rng); neg=t.randint(0,2,(H,),generator=rng)
            ctrl=T.clone(); ctrl[rows]=T[rows]+e[:,order]*(1-2*neg)
            f=ctrl[rows]-T[rows]; residuals.extend([peak(f@f.T-e@e.T),peak(f.sum(dim=0))]); sham.append(ctrl)
        controls.append(model(sham))
    assert max(residuals)<1e-10
    assert all(bit(q.W['bias'],w['bias']) for q in [*cuts.values(),*controls,*center.values(),*compare.values()])
    say('Full R native zeros agree, bias intact throughout K/S & center arms. Equal size / sham Gram and sum max error',max(residuals))
    status('all R/N/P full, global and column interventions, individual sign centering, 19 direction shams')
    with open(src/'poem_stats.tsv',encoding='utf8') as f:
        rd=csv.reader(f,delimiter='\t'); header=next(rd); mat=t.tensor([[float(a) for a in line] for line in rd],dtype=dtype)
    assert header[0]=='seed' and mat.shape==(N,len(header)) and len(header)==len(set(header))==720 and t.equal(mat[:,0],t.arange(first,first+N))
    largest=0.; integer_checks=0; numeric_checks=0; n_top=0; ctr_error=dict.fromkeys('RNP',0.); flows={}; summary={}; meanprobs={}
    for st in range(0,N,B):
        X=pages[st:st+B,:-1]; y=pages[st:st+B,1:]; base=m.forward(X); noC=census.forward(X)
        eligible=base.clone(); eligible[:,:,1]=-t.inf; top=eligible.argmax(-1); n_top+=(top==y).sum().item(); del eligible
        other=t.cat([y[-1:],y[:-1]]); targets=t.stack([y,top,other],-1)
        # no K: score self only, no S: score K only. Winner is SMALLEST edited target logp.
        def pick(a): return a.gather(-1,targets)
        ref=pick(base); c=pick(noC); del noC
        def masks(ids):
            simple={display(s):ids==m.id[s] for s in seven}
            five=sum(simple[display(s)] for s in signs)>0; broad=five|simple['，']|simple['␣']
            pair=(ids==words[0])|(ids==words[1]); late=t.zeros_like(ids,dtype=t.bool)
            late[:,4:]=(X.unfold(1,5,1)!=m.id['~']).all(2)
            return dict(all=t.ones_like(five),five=five,rest=~five,seven=broad,words=~broad,open=X==m.id['~'],late=late,love=pair,nonlove=~pair,**simple)
        groups=masks(y); rotated=masks(other); sign=groups['five']
        data={'n.'+k:v for k,v in groups.items()}; classes={}; losses={}
        for mode in modes:
            for r in 'RNP':
                prefix=mode+'.'+r
                def scored(z):
                    lp=cuts[prefix+z].forward(X); assert t.isfinite(lp).all()
                    if z=='K':
                        # Secondary semantics check, not a verdict criterion: mean probabilities vs log on sign draws.
                        actual=(base-lp).gather(2,y[:,:,None])[:,:,0]
                        changes=[actual[sign].sum().item(),(lp.exp()-base.exp()).gather(2,y[:,:,None])[:,:,0][sign].sum().item(),(lp[:,:,rows].exp()-base[:,:,rows].exp()).sum(2)[sign].sum().item()]
                        meanprobs[prefix]=[x+y for x,y in zip(meanprobs.get(prefix,[0,0,0]),changes)]
                    return pick(lp)
                a=scored('K'); b=scored('S')
                for kind,j in [('draw',0),('two',0),('top',1),('mismatch',2)]:
                    if j and mode!='full': continue
                    pred=t.stack([a[:,:,j],c[:,:,j],b[:,:,j]],-1)
                    losses[prefix+'.'+kind]=ref[:,:,j,None]-pred
                    if kind=='two': pred[...,1]=t.inf
                    values,ids=pred.sort(-1)
                    win=ids[:,:,0].clone(); win[values[:,:,1]-values[:,:,0]<=1e-9]=4; win[values[:,:,0]>=ref[:,:,j]]=3
                    classes[prefix+'.'+kind]=win
        for mode in modes:
            for left,right in [('R','N'),('R','P'),('N','P')]:
                one=classes[mode+'.'+left+'.draw']; two=classes[mode+'.'+right+'.draw']
                key=mode+' '+left+'→'+right
                flows[key]=flows.get(key,0)+t.bincount((5*one+two).flatten(),minlength=25).view(5,5)
        denom=base[:,:,rows].exp().sum(-1).log()
        for name,reader in center.items():
            lp=reader.forward(X)
            if name=='both':
                for r,ab in compare.items(): ctr_error[r]=max(ctr_error[r],peak(lp-ab.forward(X)))
            actual=pick(lp)[:,:,0]; event=lp[:,:,rows].exp().sum(-1).log()
            data['center.'+name+'.total']=ref[:,:,0]-actual
            data['center.'+name+'.any']=denom-event
            data['center.'+name+'.which']=(ref[:,:,0]-denom)-(actual-event)
        for i,reader in enumerate(controls): data['sham.%02d'%i]=sign*(ref[:,:,0]-pick(reader.forward(X))[:,:,0])
        def decode_col(key):
            f=key.split('.')
            if f[0] in ('sham','n'): return data[key]
            if f[0]=='center': return data['.'.join([*f[:2],f[3]])]*groups[f[2]]
            if f[0].startswith('flip'):
                x1=classes['.'.join(f[1:3])+'.draw']; x2=classes['.'.join(f[3:])+'.draw']
                return (x1!=x2)&(sign if f[0]=='flip5' else groups['all'])
            k='.'.join(f[:3]); g=(rotated if f[2]=='mismatch' else groups)[f[4] if len(f)>4 else 'all']
            z='KCSOT'.index(f[3][-1]); val=losses[k][:,:,z] if f[3].startswith('cost') else classes[k]==z
            return g*val
        for i,key in enumerate(header[1:],1):
            prediction=decode_col(key).sum(1); truth=mat[st:st+B,i]; err=peak(prediction-truth)
            if prediction.is_floating_point():
                numeric_checks+=B; largest=max(largest,err); assert err<1e-9,(st,key,err)
            else:
                integer_checks+=B; assert err==0,(st,key,err)
            summary[key]=summary.get(key,0.)+prediction.sum().item()
        if (st+B)%(4*B)==0: status(st+B,'poems; all per-poem ledger columns agree')
    say('all per-poem columns verified',len(header)-1,'x',N,'exact integer cells',integer_checks,'floating cells',numeric_checks,'max abs floating discrepancy',largest)
    say('center independent source-order roundoff max',ctr_error,'eligible top emitted',n_top)
    assert max(ctr_error.values())<bars
    for key,arr in flows.items():
        say(key,'flows KCSOT',arr.tolist()); assert key+' label flow KCSOT rows to KCSOT cols '+str(arr.tolist()) in rec
    for key in meanprobs:
        say('diagnostic sign draws',key,'log hurt %.6f arithmetic target P gain %.6f pooled-event P gain %.6f'%tuple(x/summary['n.five'] for x in meanprobs[key]))
    for key in ['full.R','full.N','full.P','global.R','global.N','global.P','column.R','column.N','column.P']:
        say('independent',key,'K C S O T',*(int(summary[key+'.draw.'+c]) for c in 'KCSOT'))
    say('independent centering five n',int(summary['n.five']),'total/any/which',*('%.6f'%(summary['center.both.five.'+z]/summary['n.five']) for z in ['total','any','which']))
    say('independent 19/19 controls',*('%.6f'%(summary['sham.%02d'%i]/summary['n.five']) for i in range(19)))
    m2=load(threads=1); assert all(bit(v,m2.W[k]) for k,v in w.items()) and bit(m2.embed,m.embed) and bit(m2.unembed,m.unembed)
    assert snap()==before
    say('unchanged source & verification prereg hashes, tensors %d/%d and weights'%(len(w),len(m2.W)),digest(weights)); say('REPLAY COMPLETE',datetime.now().astimezone().isoformat())
    status('REPLAY COMPLETE')
if __name__=='__main__': run()
